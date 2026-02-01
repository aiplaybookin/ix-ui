"""MoE Configuration for SmolLM2."""

# MoE architecture settings
MOE_CONFIG = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "router_aux_loss_coef": 0.01,
    "router_init_std": 0.01,
}

# MoE training hyperparameters
MOE_TRAIN_CONFIG = {
    "block_size": 1024,
    "batch_size": 8,
    "max_lr": 0.0003,  # Lower LR for MoE training
    "min_lr": 0.0,
    "warmup_steps": 100,
    "phase1_steps": 1000,  # Initial MoE training
    "phase2_steps": 1000,  # Scaled MoE training
    "val_check_interval": 100,
    "save_every_n_steps": 500,
}

# Scaled MoE configuration (for Phase 2)
MOE_CONFIG_SCALED = {
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "router_aux_loss_coef": 0.01,
    "router_init_std": 0.01,
}

# Paths
MOE_CHECKPOINT_DIR = "checkpoints_moe/"
MOE_LOG_DIR = "logs_moe/"
MOE_EXPERIMENT_NAME = "smollm2_moe"
