"""DeepSeek Lightning Module."""

import torch
import pytorch_lightning as pl
from transformers import AutoTokenizer

from config import MODEL_CONFIG, TOKENIZER_NAME
from deepseek_model import DeepSeekForCausalLM


class SmolLM2Lightning(pl.LightningModule):
    """PyTorch Lightning module for DeepSeek training."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        lr: float,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 0.0,
        pretrained_path: str = None
    ):
        super().__init__()
        self.save_hyperparameters()

        # Build model config
        config_dict = MODEL_CONFIG.copy()
        config_dict["vocab_size"] = vocab_size

        # Initialize DeepSeek model
        self.model = DeepSeekForCausalLM(config_dict)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Note: pretrained_path not supported for custom DeepSeek architecture
        if pretrained_path:
            print(f"⚠️  Warning: Pretrained weights loading not supported for DeepSeek architecture")
            print(f"   Training from scratch with random initialization")

        # Store reference to train sampler for state management
        self.train_sampler = None

        # Log parameter count
        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"DeepSeek Model parameter count: {param_count:,}")
        print(f"  - MLHA enabled with compression ratio 8 (kv_lora_rank={config_dict['kv_lora_rank']})")
        print(f"  - MoE enabled: {config_dict['num_experts']} experts, top-k={config_dict['moe_top_k']}")
        print(f"  - Shared experts: {config_dict['num_shared_experts']}")

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def training_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss

        # Log metrics
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=False, logger=True)
        """
        perplexity = torch.exp(loss)
        self.log('train_perplexity', perplexity, prog_bar=False, on_step=True, on_epoch=False, logger=True)
        """
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update sampler position after each batch."""
        if self.train_sampler is not None:
            # Infer batch size from the actual batch
            actual_batch_size = batch['input_ids'].size(0)
            new_position = min(
                self.train_sampler.position + actual_batch_size,
                self.train_sampler.num_samples
            )
            self.train_sampler.set_position(new_position)

    def validation_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True, logger=True)
        """
        perplexity = torch.exp(loss)
        self.log('val_perplexity', perplexity, prog_bar=True, on_step=False, on_epoch=True, logger=True)
        """
        # Generate sample text (first batch only)
        if batch_idx == 0:
            self._generate_sample(batch)

        return loss

    def _generate_sample(self, batch):
        """Generate sample text during validation."""
        with torch.no_grad():
            input_ids = batch["input_ids"]
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

            gen_outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.pad_token_id
            )
            gen_text = self.tokenizer.decode(gen_outputs[0], skip_special_tokens=True)
            print(f"\n[Step {self.global_step}] Generated: {gen_text}\n")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01
        )

        def lr_lambda(current_step):
            if current_step < self.hparams.warmup_steps:
                return float(current_step) / self.hparams.warmup_steps
            elif current_step >= self.hparams.max_steps:
                return self.hparams.min_lr / self.hparams.lr if self.hparams.lr > 0 else 0.0
            elif current_step < 1600000:
                return 1.0
            else:
                decay_start = 1600000
                decay_steps = 400000
                progress = (current_step - decay_start) / decay_steps
                return 1.0 - progress

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def on_save_checkpoint(self, checkpoint):
        """Save sampler state with model checkpoint (backup mechanism)."""
        # Note: StatefulDataLoader also saves sampler state via state_dict()
        # This provides a backup in case DataLoader state isn't saved
        if self.train_sampler is not None:
            checkpoint['sampler_state'] = self.train_sampler.state_dict()
            print(f"💾 Model checkpoint: Saved sampler state (epoch={self.train_sampler.epoch}, position={self.train_sampler.position})")

    def on_load_checkpoint(self, checkpoint):
        """Restore sampler state from checkpoint (backup mechanism)."""
        # Note: PyTorch Lightning's DataLoader resumption will handle this primarily
        # This serves as a backup for manual checkpoint loading
        if 'sampler_state' in checkpoint and self.train_sampler is not None:
            # Only restore if DataLoader hasn't already done so
            if self.train_sampler.position == 0:
                self.train_sampler.load_state_dict(checkpoint['sampler_state'])
                print(f"📂 Model checkpoint: Restored sampler state")

    def set_train_sampler(self, sampler):
        """Set the train sampler reference for state management."""
        self.train_sampler = sampler

    def generate_text(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7):
        """Generate text from a prompt."""
        self.model.eval()
        device = next(self.model.parameters()).device

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            gen_outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=self.tokenizer.pad_token_id
            )

        return self.tokenizer.decode(gen_outputs[0], skip_special_tokens=True)