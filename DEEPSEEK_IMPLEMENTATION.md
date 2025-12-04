# DeepSeek Architecture Implementation

This document summarizes the conversion from SmolLM2 to DeepSeek architecture with MLHA and MoE.

## Architecture Changes

### 1. Model Size
- **Before**: SmolLM2-135M (~135 million parameters)
- **After**: DeepSeek with MoE (~1.06 billion parameters)

The increase is due to:
- Larger hidden size (576 → 768)
- MoE with 8 experts + 1 shared expert
- Each expert is a full FFN (gate_proj, up_proj, down_proj)

### 2. Multi-Head Latent Attention (MLHA)

**Implementation**: `deepseek_model.py:MultiHeadLatentAttention`

MLHA compresses the KV cache using low-rank decomposition:

```
Compression Flow:
Hidden States → [kv_a_proj] → Latent Vector (96 dim) → [kv_b_proj] → Full K,V
                              ↑ This is cached (8x compression)
```

**Parameters**:
- `hidden_size`: 768
- `kv_lora_rank`: 96 (compression dimension = hidden_size / 8)
- `qk_rope_head_dim`: 64 (RoPE portion of head)
- `qk_nope_head_dim`: 64 (non-RoPE portion)
- `v_head_dim`: 128
- Total head dimension: 128 (rope + nope)

**Benefits**:
- KV cache reduced by 8x (768 → 96 latent dimension)
- Maintains model performance while reducing memory
- Critical for inference at scale

### 3. Mixture of Experts (MoE)

**Implementation**: `deepseek_model.py:MoELayer`

DeepSeek MoE uses two types of experts:

**Routed Experts** (8 total):
- Each token is routed to top-k=2 experts
- Uses gating network to select experts
- Weighted combination of expert outputs

**Shared Experts** (1 total):
- Always active for all tokens
- Provides stable gradient signal
- Averaged output added to routed output

**Parameters**:
- `num_experts`: 8
- `num_shared_experts`: 1
- `moe_top_k`: 2
- `intermediate_size`: 1536 (per expert)

### 4. Loss-Free Load Balancing

**Implementation**: `deepseek_model.py:MoEGate`

Traditional MoE uses auxiliary loss for load balancing, which can hurt performance. DeepSeek introduces auxiliary-loss-free balancing:

**Key Innovation**:
- Learnable bias term per expert: `self.expert_bias`
- Bias dynamically adjusts during training
- Separates "expert selection" from "contribution weighting"
- No token dropping (lossless routing)

**How it works**:
```python
logits = gate_network(hidden_states)
logits = logits + expert_bias  # Learnable bias for balancing
top_k_experts = select_topk(logits)
weights = softmax(top_k_scores)
```

The bias terms naturally learn to balance load without explicit loss.

## Configuration Changes

### Model Config (`config.py`)

**Updated parameters**:
```python
hidden_size: 576 → 768
num_key_value_heads: 3 → 9  # Full MHA (compression in latent space)

# New MLHA parameters
kv_lora_rank: 96
qk_rope_head_dim: 64
qk_nope_head_dim: 64
v_head_dim: 128

# New MoE parameters
num_experts: 8
num_shared_experts: 1
moe_top_k: 2
use_moe: True
use_mlha: True
```

### Training Config

**Updated parameters**:
```python
max_steps: 5000 → 10000
val_check_interval: 500 → 2500
save_every_n_steps: 500 → 2500
```

**Training Phases**:
- Phase 1: Train for 10,000 steps
- Phase 2: Resume for 2,500 additional steps (total 12,500)
- Checkpoints saved every 2,500 steps

## File Changes

### New Files
1. **`deepseek_model.py`**: Complete DeepSeek implementation
   - `RMSNorm`: Layer normalization
   - `RotaryEmbedding`: Positional encoding
   - `MultiHeadLatentAttention`: MLHA implementation
   - `MoEGate`: Loss-free gating
   - `MoELayer`: MoE with shared experts
   - `DeepSeekBlock`: Transformer block (MLHA + MoE)
   - `DeepSeekModel`: Complete model
   - `DeepSeekForCausalLM`: Causal LM wrapper

2. **`DEEPSEEK_IMPLEMENTATION.md`**: This documentation

### Modified Files
1. **`config.py`**: Updated with DeepSeek parameters
2. **`model.py`**: Changed to use DeepSeekForCausalLM
3. **`train.py`**: Updated training configuration and removed Phase 0 validation

## Training Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Ensure `input.txt` exists in the project root with training data.

### 3. Run Training
```bash
python train.py
```

This will:
- Initialize DeepSeek model (~1.06B parameters)
- Train for 10,000 steps (Phase 1)
- Save checkpoints every 2,500 steps
- Resume for 2,500 more steps (Phase 2)
- Total: 12,500 training steps

### 4. Monitor Training
```bash
# In a separate terminal
tensorboard --logdir=logs/

# Monitor GPU
watch -n 1 nvidia-smi
```

### 5. Run Inference
```bash
python inference.py
```

### 6. Upload to Hugging Face
```bash
huggingface-cli login
python upload_to_hf.py
```

## Key Implementation Details

### MLHA Compression
The compression happens in two stages:
1. **Compression**: `kv_a_proj_with_mqa` projects to 96-dim latent + RoPE part
2. **Decompression**: `kv_b_proj` expands back to full K,V dimensions

During inference, only the 96-dim latent vector is cached, saving 8x memory.

### MoE Routing
Each token goes through:
1. **Gating**: Compute expert scores with learnable bias
2. **Selection**: Pick top-2 experts per token
3. **Routing**: Send token to selected experts
4. **Aggregation**: Weighted sum of expert outputs
5. **Shared**: Add output from always-active shared expert

### Load Balancing
The `expert_bias` parameter learns to balance load automatically:
- If an expert is overloaded, its bias decreases (fewer assignments)
- If an expert is underutilized, its bias increases (more assignments)
- No explicit auxiliary loss needed

## Expected Performance

### Memory Usage
- **KV Cache**: 8x smaller than standard attention
- **Model Size**: ~4.2 GB (fp32) or ~2.1 GB (fp16)
- **Training**: Requires GPU with at least 24GB VRAM (RTX 3090/4090 or better)

### Computational Efficiency
- **MoE**: Only 2 out of 8 experts active per token
- **Effective parameters per token**: Much less than 1.06B
- **Training speed**: Depends on GPU, expect ~85-95% utilization

## Testing

All components have been tested:
- ✅ Model initialization
- ✅ Forward pass
- ✅ Loss computation
- ✅ Generation
- ✅ Lightning module integration
- ✅ Dataset loading

## References

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2408.15664)
- [Understanding Multi-Head Latent Attention](https://planetbanatt.net/articles/mla.html)
- [DeepSeek-V3 Explained](https://medium.com/data-science/deepseek-v3-explained-1-multi-head-latent-attention-ed6bee2a67c4)
