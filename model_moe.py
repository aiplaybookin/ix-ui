"""MoE SmolLM2 Lightning Module."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from typing import Optional

from config import MODEL_CONFIG, TOKENIZER_NAME
from config_moe import MOE_CONFIG
from moe import SparseMoELayer


class MoESmolLM2Lightning(pl.LightningModule):
    """
    PyTorch Lightning module for MoE SmolLM2 training.

    Replaces each LlamaMLP with a SparseMoELayer for Mixture of Experts.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        lr: float,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 0.0,
        num_experts: int = None,
        num_experts_per_tok: int = None,
        router_aux_loss_coef: float = None,
        router_init_std: float = None,
        pretrained_path: str = None
    ):
        super().__init__()
        self.save_hyperparameters()

        # MoE config with defaults from MOE_CONFIG
        self.num_experts = num_experts or MOE_CONFIG["num_experts"]
        self.num_experts_per_tok = num_experts_per_tok or MOE_CONFIG["num_experts_per_tok"]
        self.router_aux_loss_coef = router_aux_loss_coef or MOE_CONFIG["router_aux_loss_coef"]
        self.router_init_std = router_init_std or MOE_CONFIG["router_init_std"]

        # Build base model config
        config_dict = MODEL_CONFIG.copy()
        config_dict["vocab_size"] = vocab_size
        self.config = LlamaConfig(**config_dict)

        # Initialize base model
        self.model = LlamaForCausalLM(self.config)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load pretrained weights if specified (before MoE conversion)
        if pretrained_path:
            self._load_pretrained(pretrained_path)

        # Convert to MoE
        self._convert_to_moe()

        # Store reference to train sampler for state management
        self.train_sampler = None

        # Track auxiliary loss for logging
        self.aux_loss_weight = self.router_aux_loss_coef

        # Log parameter count
        param_count = sum(p.numel() for p in self.model.parameters())
        moe_param_count = sum(p.numel() for p in self.parameters())
        print(f"Base model parameters: {param_count:,}")
        print(f"MoE model parameters: {moe_param_count:,}")
        print(f"MoE expansion factor: {moe_param_count / param_count:.2f}x")

    def _load_pretrained(self, pretrained_path: str):
        """Load pretrained weights."""
        pretrained_model = LlamaForCausalLM.from_pretrained(
            pretrained_path,
            torch_dtype=torch.bfloat16,
        )
        self.model.load_state_dict(pretrained_model.state_dict(), strict=True)
        print(f"Pretrained weights loaded from: {pretrained_path}")

    def _convert_to_moe(self):
        """Convert all MLP layers to SparseMoE layers."""
        print(f"\nConverting to MoE with {self.num_experts} experts, top-{self.num_experts_per_tok}")

        # Store MoE layers
        self.moe_layers = nn.ModuleList()

        # Convert each decoder layer
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Get the original MLP
            original_mlp = layer.mlp

            # Create MoE layer
            moe_layer = SparseMoELayer(
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.intermediate_size,
                num_experts=self.num_experts,
                num_experts_per_tok=self.num_experts_per_tok,
                hidden_act=self.config.hidden_act,
                router_init_std=self.router_init_std,
                router_aux_loss_coef=self.router_aux_loss_coef
            )

            # Copy weights from original MLP to ALL experts
            moe_layer.load_from_llama_mlp(original_mlp)

            # Store the MoE layer
            self.moe_layers.append(moe_layer)

        print(f"Converted {len(self.moe_layers)} layers to MoE")

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Forward pass with MoE layers.

        We need to intercept the forward pass to use our MoE layers
        instead of the original MLP layers.
        """
        # Get embeddings
        inputs_embeds = self.model.model.embed_tokens(input_ids)

        # Create position ids
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        position_ids = torch.arange(seq_length, device=device).unsqueeze(0).expand(batch_size, -1)

        # Create causal attention mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # Get position embeddings from rotary embedding
        # This is needed for newer transformers versions
        position_embeddings = self.model.model.rotary_emb(inputs_embeds, position_ids)

        # Process through decoder layers
        hidden_states = inputs_embeds
        total_aux_loss = 0.0

        for layer_idx, decoder_layer in enumerate(self.model.model.layers):
            # Self-attention with residual
            residual = hidden_states

            hidden_states = decoder_layer.input_layernorm(hidden_states)

            # Self-attention with position embeddings
            attn_result = decoder_layer.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,  # Causal mask is handled internally
            )
            # Handle both tuple and single tensor returns
            attn_output = attn_result[0] if isinstance(attn_result, tuple) else attn_result

            hidden_states = residual + attn_output

            # MoE FFN with residual
            residual = hidden_states
            hidden_states = decoder_layer.post_attention_layernorm(hidden_states)

            # Use our MoE layer instead of original MLP
            moe_output, aux_loss = self.moe_layers[layer_idx](hidden_states)
            total_aux_loss += aux_loss

            hidden_states = residual + moe_output

        # Final layer norm
        hidden_states = self.model.model.norm(hidden_states)

        # LM head
        logits = self.model.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            # Add auxiliary loss
            loss = loss + total_aux_loss

        # Return in format compatible with HuggingFace
        return type('Output', (), {
            'loss': loss,
            'logits': logits,
            'aux_loss': total_aux_loss
        })()

    def training_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch.get('attention_mask'),
            labels=batch['labels']
        )

        loss = outputs.loss
        aux_loss = outputs.aux_loss

        # Log metrics
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=False, logger=True)
        self.log('aux_loss', aux_loss, prog_bar=False, on_step=True, on_epoch=False, logger=True)

        # Log LM loss (without aux loss)
        lm_loss = loss - aux_loss
        self.log('lm_loss', lm_loss, prog_bar=True, on_step=True, on_epoch=False, logger=True)

        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update sampler position after each batch."""
        if self.train_sampler is not None:
            actual_batch_size = batch['input_ids'].size(0)
            new_position = min(
                self.train_sampler.position + actual_batch_size,
                self.train_sampler.num_samples
            )
            self.train_sampler.set_position(new_position)

    def validation_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch.get('attention_mask'),
            labels=batch['labels']
        )

        loss = outputs.loss
        aux_loss = outputs.aux_loss

        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True, logger=True)
        self.log('val_aux_loss', aux_loss, prog_bar=False, on_step=False, on_epoch=True, logger=True)

        # Generate sample text (first batch only)
        if batch_idx == 0:
            self._generate_sample(batch)

        return loss

    def _generate_sample(self, batch):
        """Generate sample text during validation."""
        with torch.no_grad():
            # Simple greedy generation for validation
            input_ids = batch["input_ids"][:1, :20]  # First sample, first 20 tokens
            generated = self._generate_greedy(input_ids, max_new_tokens=30)
            gen_text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
            print(f"\n[Step {self.global_step}] Generated: {gen_text[:100]}...\n")

    def _generate_greedy(self, input_ids, max_new_tokens=50):
        """Simple greedy generation for validation."""
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            outputs = self(input_ids=generated)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return generated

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
                return float(current_step) / max(1, self.hparams.warmup_steps)
            else:
                # Cosine decay after warmup
                progress = (current_step - self.hparams.warmup_steps) / max(
                    1, self.hparams.max_steps - self.hparams.warmup_steps
                )
                return max(
                    self.hparams.min_lr / self.hparams.lr,
                    0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item())
                )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def on_save_checkpoint(self, checkpoint):
        """Save sampler state with model checkpoint."""
        if self.train_sampler is not None:
            checkpoint['sampler_state'] = self.train_sampler.state_dict()
            print(f"Model checkpoint: Saved sampler state (epoch={self.train_sampler.epoch}, position={self.train_sampler.position})")

    def on_load_checkpoint(self, checkpoint):
        """Restore sampler state from checkpoint."""
        if 'sampler_state' in checkpoint and self.train_sampler is not None:
            if self.train_sampler.position == 0:
                self.train_sampler.load_state_dict(checkpoint['sampler_state'])
                print(f"Model checkpoint: Restored sampler state")

    def set_train_sampler(self, sampler):
        """Set the train sampler reference for state management."""
        self.train_sampler = sampler

    def get_expert_utilization(self):
        """Get statistics on expert utilization across layers."""
        # This would require tracking during forward pass
        # Placeholder for future implementation
        pass

    def generate_text(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7):
        """Generate text from a prompt."""
        self.eval()
        device = next(self.parameters()).device

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            generated = input_ids.clone()

            for _ in range(max_new_tokens):
                outputs = self(input_ids=generated)
                next_token_logits = outputs.logits[:, -1, :] / temperature

                # Sample from distribution
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_token], dim=-1)

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        return self.tokenizer.decode(generated[0], skip_special_tokens=True)
