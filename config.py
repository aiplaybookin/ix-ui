"""Configuration and hyperparameters."""

# Model architecture - DeepSeek with MLHA and MoE
MODEL_CONFIG = {
    "bos_token_id": 0,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 768,  # Updated from 576
    "initializer_range": 0.041666666666666664,
    "intermediate_size": 1536,
    "max_position_embeddings": 2048,
    "num_attention_heads": 9,
    "num_hidden_layers": 30,
    "num_key_value_heads": 9,  # Full MHA for MLHA (compression happens in latent space)
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
    "use_cache": True,
    # DeepSeek-specific: MLHA configuration
    "kv_lora_rank": 96,  # Compression dimension: hidden_size / 8 = 768 / 8
    "qk_rope_head_dim": 64,  # RoPE dimension
    "qk_nope_head_dim": 64,  # Non-RoPE dimension (total head_dim = 128)
    "q_lora_rank": None,  # Optional Q compression (None = no compression)
    "v_head_dim": 128,  # Value head dimension
    # MoE configuration
    "num_experts": 8,
    "num_shared_experts": 1,
    "moe_top_k": 2,  # Top-k experts per token
    "use_moe": True,  # Enable MoE
    "use_mlha": True,  # Enable MLHA
}

# Training hyperparameters
TRAIN_CONFIG = {
    "block_size": 1024,
    "batch_size": 8,
    "max_lr": 0.003,
    "min_lr": 0.0,
    "warmup_steps": 10,
    "max_steps": 10000,  # Updated from 5000
    "val_check_interval": 2500,  # Updated from 500
    "save_every_n_steps": 2500,  # Updated from 500
}

# Data settings
DATA_CONFIG = {
    "train_file": "input.txt",
    "val_block_size": 128,
    "val_subset_size": 2000,
    "num_workers": 8,
    "val_num_workers": 2,
}

# Tokenizer
TOKENIZER_NAME = "HuggingFaceTB/cosmo2-tokenizer"
VOCAB_SIZE = 49152

# Pretrained model (set to None for training from scratch)
PRETRAINED_PATH = "HuggingFaceTB/SmolLM2-135M"

# Paths
CHECKPOINT_DIR = "checkpoints/"
LOG_DIR = "logs/"
EXPERIMENT_NAME = "smollm2_experiment"

# SEED
SEED = 42

# Hugging Face upload settings
HF_CONFIG = {
    "username": "vikashkr117",
    "model_name": "smollm2-135m-raw-trained",
    "private": False,
}

def calculate_sample_offset(steps: int) -> int:
    """
    Calculate the correct sample/token offset based on steps completed.
    
    Sample index = Token starting position (due to sliding window)
    """
    return steps * TRAIN_CONFIG["batch_size"]


def calculate_tokens_processed(steps: int) -> int:
    """
    Calculate total token POSITIONS processed (for reporting only).
    Note: This counts overlapping positions, not unique tokens.
    """
    return steps * TRAIN_CONFIG["batch_size"] * TRAIN_CONFIG["block_size"]