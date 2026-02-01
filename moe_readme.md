# MoE Upcycling for SmolLM2-135M

This document describes the Mixture of Experts (MoE) implementation for upcycling the dense SmolLM2-135M model to a sparse MoE architecture.

## Overview

The MoE upcycling process converts a dense transformer model into a sparse Mixture of Experts model by:
1. Duplicating MLP weights into multiple expert networks
2. Adding a learned router to select experts per token
3. Continuing pretraining to specialize experts

This approach maintains the original model's capabilities while significantly increasing parameter count and potential model capacity.

## Architecture

### Base Model (SmolLM2-135M)
| Component | Value |
|-----------|-------|
| Hidden size | 576 |
| Intermediate size | 1536 |
| Layers | 30 |
| Attention heads | 9 |
| KV heads | 3 (GQA) |
| Vocab size | 49,152 |
| Parameters | ~135M |

### MoE Architecture
| Component | Value |
|-----------|-------|
| Experts per layer | 4 (default) or 8 (scaled) |
| Experts per token | 2 (top-k routing) |
| Router init std | 0.01 |
| Aux loss coefficient | 0.01 |

### Parameter Counts
| Configuration | Parameters | vs Dense |
|--------------|------------|----------|
| Dense (baseline) | 135M | 1.0x |
| 4 experts, top-2 | 453M | 3.37x |
| 8 experts, top-2 | 771M | 5.73x |

## File Structure

```
/root/SmolL2-135M/
├── config.py                 # Base model configuration
├── config_moe.py            # MoE configuration
├── model.py                  # Dense Lightning module
├── model_moe.py             # MoE Lightning module
├── train.py                  # Dense training script
├── train_moe.py             # MoE training script
├── conversion.py            # Dense-to-MoE conversion
├── moe/                     # MoE module directory
│   ├── __init__.py
│   ├── expert.py            # Single expert (SwiGLU MLP)
│   ├── router.py            # Top-K router with load balancing
│   └── moe_layer.py         # SparseMoE layer
└── test/
    └── test_moe.py          # MoE tests
```

## Components

### Expert (`moe/expert.py`)

Single expert implementing SwiGLU MLP, equivalent to LlamaMLP:

```python
def forward(self, x):
    # SwiGLU: down_proj(act(gate_proj(x)) * up_proj(x))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

Each expert has:
- `gate_proj`: Linear(576, 1536)
- `up_proj`: Linear(576, 1536)
- `down_proj`: Linear(1536, 576)

### Router (`moe/router.py`)

Top-K router that selects experts for each token:

```python
def forward(self, hidden_states):
    router_logits = self.gate(hidden_states)  # [batch, seq, num_experts]
    router_probs = F.softmax(router_logits, dim=-1)
    top_k_weights, top_k_indices = torch.topk(router_probs, self.top_k)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    aux_loss = self._compute_load_balance_loss(router_probs, top_k_indices)
    return router_logits, top_k_weights, top_k_indices, aux_loss
```

**Load Balancing Loss:**
```
aux_loss = coef * num_experts * sum_i(f_i * P_i)
```
Where:
- `f_i` = fraction of tokens routed to expert i
- `P_i` = average routing probability for expert i

### SparseMoE Layer (`moe/moe_layer.py`)

Combines router and experts:

1. Route tokens to top-k experts
2. Process tokens through selected experts
3. Combine outputs with routing weights
4. Return output + auxiliary loss

## Configuration

### `config_moe.py`

```python
MOE_CONFIG = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "router_aux_loss_coef": 0.01,
    "router_init_std": 0.01,
}

MOE_TRAIN_CONFIG = {
    "block_size": 1024,
    "batch_size": 8,
    "max_lr": 0.0003,  # Lower LR for MoE
    "min_lr": 0.0,
    "warmup_steps": 100,
    "phase1_steps": 1000,
    "phase2_steps": 1000,
    "val_check_interval": 100,
    "save_every_n_steps": 500,
}

MOE_CONFIG_SCALED = {
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "router_aux_loss_coef": 0.01,
    "router_init_std": 0.01,
}
```

## Usage

### Quick Start

```bash
# Run Phase 1: Convert to 4-expert MoE and train 1000 steps
python train_moe.py --phase 1

# Run Phase 2: Scale to 8 experts and train 1000 more steps
python train_moe.py --phase 2 --scale-to-experts 8
```

### Command Line Arguments

```
python train_moe.py [OPTIONS]

Options:
  --dense-model PATH      Path to dense model (default: HuggingFaceTB/SmolLM2-135M)
  --phase {1,2,3}         Training phase to run
  --num-experts N         Number of experts for Phase 1 (default: 4)
  --scale-to-experts N    Number of experts to scale to in Phase 2
  --phase1-steps N        Training steps for Phase 1 (default: 1000)
  --phase2-steps N        Training steps for Phase 2 (default: 1000)
  --phase1-checkpoint P   Path to Phase 1 checkpoint for Phase 2
```

### Training Phases

**Phase 1: Convert + Train**
1. Load dense SmolLM2-135M from HuggingFace
2. Convert to 4-expert MoE (duplicate MLP weights to all experts)
3. Verify conversion (outputs should match dense model)
4. Train for 1000 steps with lower learning rate (0.0003)

**Phase 2: Scale + Train**
1. Load Phase 1 checkpoint
2. Optionally scale to 8 experts (duplicate existing experts)
3. Train for 1000 more steps
4. Monitor loss stability and expert utilization

**Phase 3: Experiments**
- Test different top-k values (1 vs 2)
- Adjust auxiliary loss coefficient
- Analyze expert utilization patterns

### Programmatic Usage

```python
from conversion import convert_dense_to_moe, verify_conversion

# Convert dense model to MoE
moe_model = convert_dense_to_moe(
    dense_model_path="HuggingFaceTB/SmolLM2-135M",
    num_experts=4,
    num_experts_per_tok=2
)

# Verify conversion
verify_conversion(moe_model)

# Generate text
text = moe_model.generate_text("The quick brown fox", max_new_tokens=50)
print(text)
```

## Loss Stability Techniques

The following techniques ensure stable training when converting to MoE:

1. **Weight Duplication**: Copy pretrained MLP weights to ALL experts (not just first). This ensures identical expert outputs initially.

2. **Small Router Init**: Initialize router weights with small std (0.01). This produces near-uniform softmax outputs, making all experts contribute equally at start.

3. **Lower Learning Rate**: Use 0.0003 instead of 0.003 to prevent destabilizing the pretrained weights.

4. **Warmup Steps**: 100 warmup steps at the start of MoE training.

5. **Load Balancing Loss**: Auxiliary loss encourages uniform expert utilization, preventing expert collapse.

## Verification

### Pre-training Verification

The conversion script verifies that MoE outputs match dense model outputs:

```
============================================================
VERIFYING MoE CONVERSION
============================================================
Loading dense model from: HuggingFaceTB/SmolLM2-135M
Test input: 'The quick brown fox'
Input tokens: torch.Size([1, 4])

Output comparison:
  Max difference:      0.062500
  Mean difference:     0.001953
  Relative difference: 9.3209%

Verification PASSED (relative diff 9.3209% < 10%)

Next token prediction:
  Dense model: ' jumps' (id: 23831)
  MoE model:   ' jumps' (id: 23831)
  Next token predictions MATCH
============================================================
```

### Training Verification

Monitor these metrics during training:
- `train_loss`: Should not spike at conversion, should decrease
- `lm_loss`: Language modeling loss (without aux loss)
- `aux_loss`: Should decrease as experts specialize
- `val_loss`: Validation loss for generalization check

### Post-training Verification

1. Compare validation loss to dense baseline
2. Generate sample text to verify quality
3. Check expert utilization (no collapse to few experts)

## Logging

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir logs_moe/
```

Metrics logged:
- `train_loss`: Total loss (LM + aux)
- `lm_loss`: Language modeling loss only
- `aux_loss`: Load balancing auxiliary loss
- `val_loss`: Validation loss
- `learning_rate`: Current learning rate

## Checkpoints

Checkpoints are saved to `checkpoints_moe/`:

```
checkpoints_moe/
├── moe-phase1-00500.ckpt
├── moe-phase1-01000.ckpt
├── moe-phase1-final.ckpt
├── moe-phase2-00500.ckpt
├── moe-phase2-01000.ckpt
└── moe-phase2-final.ckpt
```

### Loading Checkpoints

```python
from model_moe import MoESmolLM2Lightning

model = MoESmolLM2Lightning.load_from_checkpoint(
    "checkpoints_moe/moe-phase1-final.ckpt"
)
```

## Testing

Run the test suite:

```bash
python test/test_moe.py
```

Tests include:
- Expert initialization and forward pass
- Router initialization and weight normalization
- SparseMoE layer forward and gradient flow
- Weight copying from LlamaMLP
- Parameter count verification
- Full model integration (requires CUDA)

## Troubleshooting

### High Initial Loss
- Verify conversion with `verify_conversion()`
- Check that router init std is small (0.01)
- Ensure all experts have identical initial weights

### Expert Collapse
- Increase `router_aux_loss_coef` (try 0.1)
- Check expert utilization during training
- Consider using more warmup steps

### Out of Memory
- Reduce batch size in `config_moe.py`
- Use gradient checkpointing (not implemented yet)
- Reduce number of experts

### Loss Spike After Scaling
- Use duplicate strategy for new experts
- Lower learning rate further
- Add warmup steps after scaling

## References

- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) - Mistral AI's MoE architecture
- [Switch Transformers](https://arxiv.org/abs/2101.03961) - Google's sparse MoE
- [GShard](https://arxiv.org/abs/2006.16668) - MoE scaling techniques
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) - Base model

## License

Same as the base SmolLM2 model license.
