"""MoE Training Script for SmolLM2."""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import torch
from torch.utils.data import DataLoader, Subset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoTokenizer
from pytorch_lightning import seed_everything

from config import DATA_CONFIG, VOCAB_SIZE, TOKENIZER_NAME, SEED
from config_moe import (
    MOE_CONFIG, MOE_TRAIN_CONFIG, MOE_CONFIG_SCALED,
    MOE_CHECKPOINT_DIR, MOE_LOG_DIR, MOE_EXPERIMENT_NAME
)
from dataset import TextDataset
from model_moe import MoESmolLM2Lightning
from conversion import convert_dense_to_moe, verify_conversion, scale_moe_experts
from stateful_sampler import StatefulRandomSampler
from stateful_dataloader import StatefulDataLoader


def create_dataloaders(tokenizer, sample_offset: int = 0, seed: int = SEED):
    """Create train and validation dataloaders with stateful sampler."""
    train_dataset = TextDataset(
        DATA_CONFIG["train_file"],
        tokenizer,
        MOE_TRAIN_CONFIG["block_size"],
        token_offset=sample_offset
    )

    if len(train_dataset) == 0:
        raise ValueError(f"No samples remaining after offset {sample_offset}!")

    train_sampler = StatefulRandomSampler(train_dataset, seed=seed)

    train_loader = StatefulDataLoader(
        train_dataset,
        batch_size=MOE_TRAIN_CONFIG["batch_size"],
        sampler=train_sampler,
        num_workers=DATA_CONFIG["num_workers"],
        pin_memory=True
    )

    val_dataset = TextDataset(
        DATA_CONFIG["train_file"],
        tokenizer,
        block_size=DATA_CONFIG["val_block_size"],
        token_offset=0
    )
    val_subset_size = min(DATA_CONFIG["val_subset_size"], len(val_dataset))

    if val_subset_size > 0:
        val_dataset = Subset(val_dataset, list(range(val_subset_size)))

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=DATA_CONFIG["val_num_workers"],
        pin_memory=True
    )

    return train_loader, val_loader, train_sampler


def create_callbacks(checkpoint_dir: str, prefix: str = "moe"):
    """Create training callbacks."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    callbacks = [
        LearningRateMonitor(logging_interval='step'),
        TQDMProgressBar(refresh_rate=1),
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=f"{prefix}-{{step:05d}}",
            save_top_k=-1,
            every_n_train_steps=MOE_TRAIN_CONFIG["save_every_n_steps"],
            save_last=True,
        ),
    ]
    return callbacks


def get_dataset_info(tokenizer):
    """Get dataset statistics."""
    with open(DATA_CONFIG["train_file"], 'r') as f:
        text = f.read()
    total_tokens = len(tokenizer.encode(text))
    total_samples = total_tokens - MOE_TRAIN_CONFIG["block_size"]
    steps_per_epoch = total_samples // MOE_TRAIN_CONFIG["batch_size"]

    return {
        "total_tokens": total_tokens,
        "total_samples": total_samples,
        "steps_per_epoch": steps_per_epoch,
    }


def train_phase1(
    dense_model_path: str,
    tokenizer,
    logger,
    dataset_info,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    max_steps: int = None
):
    """
    Phase 1: Convert dense to MoE and train.

    This phase:
    1. Loads dense SmolLM2 model
    2. Converts to MoE with specified number of experts
    3. Trains for specified steps to stabilize

    Args:
        dense_model_path: Path to dense model
        tokenizer: HuggingFace tokenizer
        logger: TensorBoard logger
        dataset_info: Dataset statistics
        num_experts: Number of experts
        num_experts_per_tok: Experts per token
        max_steps: Training steps (default from config)

    Returns:
        Tuple of (checkpoint_path, model)
    """
    max_steps = max_steps or MOE_TRAIN_CONFIG["phase1_steps"]

    print("\n" + "=" * 60)
    print(f"PHASE 1: Convert to {num_experts}-expert MoE + Train {max_steps} steps")
    print("=" * 60 + "\n")

    # Convert dense to MoE
    model = convert_dense_to_moe(
        dense_model_path=dense_model_path,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        lr=MOE_TRAIN_CONFIG["max_lr"],
        warmup_steps=MOE_TRAIN_CONFIG["warmup_steps"],
        max_steps=max_steps
    )

    # Verify conversion
    print("\nVerifying conversion...")
    verify_conversion(model, dense_model_path)

    # Create dataloaders
    train_loader, val_loader, train_sampler = create_dataloaders(tokenizer)

    # Link sampler to model
    model.set_train_sampler(train_sampler)

    # Print training info
    print(f"\nDataset info:")
    print(f"  Total tokens:      {dataset_info['total_tokens']:,}")
    print(f"  Total samples:     {dataset_info['total_samples']:,}")
    print(f"  Steps per epoch:   {dataset_info['steps_per_epoch']:,}")
    print(f"\nTraining plan:")
    print(f"  Steps:             {max_steps:,}")
    print(f"  Learning rate:     {MOE_TRAIN_CONFIG['max_lr']}")
    print(f"  Warmup steps:      {MOE_TRAIN_CONFIG['warmup_steps']}")
    print()

    # Create trainer
    trainer = pl.Trainer(
        max_steps=max_steps,
        accelerator="gpu",
        devices=1,
        callbacks=create_callbacks(MOE_CHECKPOINT_DIR, prefix="moe-phase1"),
        precision='bf16-mixed',
        log_every_n_steps=1,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=logger,
        val_check_interval=MOE_TRAIN_CONFIG["val_check_interval"],
    )

    # Train
    trainer.fit(model, train_loader, val_loader)

    # Save checkpoint
    checkpoint_path = f"{MOE_CHECKPOINT_DIR}/moe-phase1-final.ckpt"
    trainer.save_checkpoint(checkpoint_path)

    print(f"\nPhase 1 complete!")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Steps: {max_steps:,}")

    return checkpoint_path, model


def train_phase2(
    phase1_checkpoint: str,
    phase1_model: MoESmolLM2Lightning,
    tokenizer,
    logger,
    dataset_info,
    scale_to_experts: int = 8,
    max_steps: int = None
):
    """
    Phase 2: Scale MoE and continue training.

    This phase:
    1. Optionally scales to more experts
    2. Continues training for specified steps

    Args:
        phase1_checkpoint: Path to phase 1 checkpoint
        phase1_model: Phase 1 model (for weight copying)
        tokenizer: HuggingFace tokenizer
        logger: TensorBoard logger
        dataset_info: Dataset statistics
        scale_to_experts: New number of experts (None to keep same)
        max_steps: Training steps (default from config)

    Returns:
        Checkpoint path
    """
    max_steps = max_steps or MOE_TRAIN_CONFIG["phase2_steps"]
    total_steps = MOE_TRAIN_CONFIG["phase1_steps"] + max_steps

    print("\n" + "=" * 60)
    if scale_to_experts and scale_to_experts != phase1_model.num_experts:
        print(f"PHASE 2: Scale to {scale_to_experts} experts + Train {max_steps} steps")
    else:
        print(f"PHASE 2: Continue training for {max_steps} more steps")
    print("=" * 60 + "\n")

    # Scale experts if requested
    if scale_to_experts and scale_to_experts != phase1_model.num_experts:
        model = scale_moe_experts(phase1_model, scale_to_experts)
        # Update max_steps for optimizer
        model.hparams.max_steps = total_steps
    else:
        model = phase1_model
        model.hparams.max_steps = total_steps

    # Create dataloaders
    train_loader, val_loader, train_sampler = create_dataloaders(tokenizer)
    model.set_train_sampler(train_sampler)

    print(f"\nTraining plan:")
    print(f"  Additional steps:  {max_steps:,}")
    print(f"  Total steps:       {total_steps:,}")
    print()

    # Create trainer
    trainer = pl.Trainer(
        max_steps=total_steps,
        accelerator="gpu",
        devices=1,
        callbacks=create_callbacks(MOE_CHECKPOINT_DIR, prefix="moe-phase2"),
        precision='bf16-mixed',
        log_every_n_steps=1,
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=logger,
        val_check_interval=MOE_TRAIN_CONFIG["val_check_interval"],
    )

    # Resume from phase 1 if not scaling, otherwise start fresh
    if scale_to_experts and scale_to_experts != phase1_model.num_experts:
        # Start fresh with scaled model
        trainer.fit(model, train_loader, val_loader)
    else:
        # Resume from checkpoint
        trainer.fit(model, train_loader, val_loader, ckpt_path=phase1_checkpoint)

    # Save checkpoint
    checkpoint_path = f"{MOE_CHECKPOINT_DIR}/moe-phase2-final.ckpt"
    trainer.save_checkpoint(checkpoint_path)

    print(f"\nPhase 2 complete!")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Total steps: {total_steps:,}")

    return checkpoint_path


def train_phase3_experiments(
    model: MoESmolLM2Lightning,
    tokenizer,
    logger,
    dataset_info,
    experiments: list = None
):
    """
    Phase 3: Run MoE experiments.

    Experiments might include:
    - Different top-k values
    - Different aux loss coefficients
    - Expert utilization analysis

    Args:
        model: Trained MoE model
        tokenizer: HuggingFace tokenizer
        logger: TensorBoard logger
        dataset_info: Dataset statistics
        experiments: List of experiment configs
    """
    print("\n" + "=" * 60)
    print("PHASE 3: MoE Experiments")
    print("=" * 60 + "\n")

    if experiments is None:
        experiments = [
            {"name": "top1_routing", "num_experts_per_tok": 1, "steps": 500},
            {"name": "higher_aux_loss", "router_aux_loss_coef": 0.1, "steps": 500},
        ]

    for exp in experiments:
        print(f"\nRunning experiment: {exp['name']}")
        # Experiments would be implemented here
        # For now, just log the config
        print(f"  Config: {exp}")

    print("\nPhase 3 experiments complete!")


def main():
    parser = argparse.ArgumentParser(description="MoE Training for SmolLM2")
    parser.add_argument(
        "--dense-model",
        type=str,
        default="HuggingFaceTB/SmolLM2-135M",
        help="Path to dense model (HuggingFace or local path)"
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Training phase to run (1=convert+train, 2=scale+train, 3=experiments)"
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=MOE_CONFIG["num_experts"],
        help="Number of experts for Phase 1"
    )
    parser.add_argument(
        "--scale-to-experts",
        type=int,
        default=None,
        help="Number of experts to scale to in Phase 2"
    )
    parser.add_argument(
        "--phase1-steps",
        type=int,
        default=MOE_TRAIN_CONFIG["phase1_steps"],
        help="Training steps for Phase 1"
    )
    parser.add_argument(
        "--phase2-steps",
        type=int,
        default=MOE_TRAIN_CONFIG["phase2_steps"],
        help="Training steps for Phase 2"
    )
    parser.add_argument(
        "--phase1-checkpoint",
        type=str,
        default=None,
        help="Phase 1 checkpoint for Phase 2 (auto-detected if not specified)"
    )

    args = parser.parse_args()

    # Set seed
    seed_everything(SEED, workers=True)

    # Set precision
    torch.set_float32_matmul_precision('high')

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # Get dataset info
    dataset_info = get_dataset_info(tokenizer)

    print("\n" + "=" * 60)
    print("MOE TRAINING FOR SMOLLM2")
    print("=" * 60)
    print(f"Dense model:      {args.dense_model}")
    print(f"Phase:            {args.phase}")
    print(f"Num experts:      {args.num_experts}")
    print(f"Dataset tokens:   {dataset_info['total_tokens']:,}")
    print("=" * 60 + "\n")

    # Create directories
    os.makedirs(MOE_CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(MOE_LOG_DIR, exist_ok=True)

    # Create logger
    logger = TensorBoardLogger(MOE_LOG_DIR, name=MOE_EXPERIMENT_NAME)

    if args.phase == 1:
        # Phase 1: Convert and train
        checkpoint, model = train_phase1(
            dense_model_path=args.dense_model,
            tokenizer=tokenizer,
            logger=logger,
            dataset_info=dataset_info,
            num_experts=args.num_experts,
            max_steps=args.phase1_steps
        )

        print("\n" + "=" * 60)
        print("PHASE 1 COMPLETE")
        print("=" * 60)
        print(f"Checkpoint: {checkpoint}")
        print("\nTo continue with Phase 2, run:")
        print(f"  python train_moe.py --phase 2 --phase1-checkpoint {checkpoint}")
        if args.scale_to_experts:
            print(f"  --scale-to-experts {args.scale_to_experts}")
        print("=" * 60 + "\n")

    elif args.phase == 2:
        # Phase 2: Scale and continue
        phase1_checkpoint = args.phase1_checkpoint or f"{MOE_CHECKPOINT_DIR}/moe-phase1-final.ckpt"

        if not os.path.exists(phase1_checkpoint):
            print(f"Error: Phase 1 checkpoint not found: {phase1_checkpoint}")
            print("Run Phase 1 first or specify --phase1-checkpoint")
            return

        # Load Phase 1 model
        print(f"Loading Phase 1 checkpoint: {phase1_checkpoint}")
        phase1_model = MoESmolLM2Lightning.load_from_checkpoint(phase1_checkpoint)

        # Create new logger for Phase 2
        logger = TensorBoardLogger(MOE_LOG_DIR, name=f"{MOE_EXPERIMENT_NAME}_phase2")

        checkpoint = train_phase2(
            phase1_checkpoint=phase1_checkpoint,
            phase1_model=phase1_model,
            tokenizer=tokenizer,
            logger=logger,
            dataset_info=dataset_info,
            scale_to_experts=args.scale_to_experts,
            max_steps=args.phase2_steps
        )

        print("\n" + "=" * 60)
        print("PHASE 2 COMPLETE")
        print("=" * 60)
        print(f"Final checkpoint: {checkpoint}")
        print("=" * 60 + "\n")

    elif args.phase == 3:
        # Phase 3: Experiments
        phase2_checkpoint = f"{MOE_CHECKPOINT_DIR}/moe-phase2-final.ckpt"

        if not os.path.exists(phase2_checkpoint):
            print(f"Error: Phase 2 checkpoint not found: {phase2_checkpoint}")
            return

        model = MoESmolLM2Lightning.load_from_checkpoint(phase2_checkpoint)

        logger = TensorBoardLogger(MOE_LOG_DIR, name=f"{MOE_EXPERIMENT_NAME}_phase3")

        train_phase3_experiments(
            model=model,
            tokenizer=tokenizer,
            logger=logger,
            dataset_info=dataset_info
        )

    print("\n" + "=" * 60)
    print("ALL REQUESTED PHASES COMPLETE!")
    print("=" * 60)
    print("View TensorBoard logs:")
    print(f"  tensorboard --logdir {MOE_LOG_DIR}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
