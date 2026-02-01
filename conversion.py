"""Dense to MoE conversion utilities."""

import torch
from transformers import LlamaForCausalLM, AutoTokenizer
from typing import Optional

from config import MODEL_CONFIG, TOKENIZER_NAME, VOCAB_SIZE
from config_moe import MOE_CONFIG
from model_moe import MoESmolLM2Lightning


def convert_dense_to_moe(
    dense_model_path: str = "HuggingFaceTB/SmolLM2-135M",
    num_experts: int = None,
    num_experts_per_tok: int = None,
    router_init_std: float = None,
    router_aux_loss_coef: float = None,
    block_size: int = 1024,
    lr: float = 0.0003,
    warmup_steps: int = 100,
    max_steps: int = 1000,
) -> MoESmolLM2Lightning:
    """
    Convert a dense SmolLM2 model to MoE architecture.

    Args:
        dense_model_path: Path to dense model (HuggingFace or local)
        num_experts: Number of experts (default from MOE_CONFIG)
        num_experts_per_tok: Experts per token (default from MOE_CONFIG)
        router_init_std: Router init std (default from MOE_CONFIG)
        router_aux_loss_coef: Aux loss coefficient (default from MOE_CONFIG)
        block_size: Sequence length
        lr: Learning rate
        warmup_steps: Warmup steps
        max_steps: Max training steps

    Returns:
        MoESmolLM2Lightning model with converted weights
    """
    print("\n" + "=" * 60)
    print("CONVERTING DENSE MODEL TO MOE")
    print("=" * 60)

    # Use defaults from config
    num_experts = num_experts or MOE_CONFIG["num_experts"]
    num_experts_per_tok = num_experts_per_tok or MOE_CONFIG["num_experts_per_tok"]
    router_init_std = router_init_std or MOE_CONFIG["router_init_std"]
    router_aux_loss_coef = router_aux_loss_coef or MOE_CONFIG["router_aux_loss_coef"]

    print(f"Source model: {dense_model_path}")
    print(f"Target: {num_experts} experts, top-{num_experts_per_tok}")
    print(f"Router init std: {router_init_std}")
    print(f"Aux loss coef: {router_aux_loss_coef}")
    print()

    # Create MoE model (loads pretrained and converts in __init__)
    moe_model = MoESmolLM2Lightning(
        vocab_size=VOCAB_SIZE,
        block_size=block_size,
        lr=lr,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        router_init_std=router_init_std,
        router_aux_loss_coef=router_aux_loss_coef,
        pretrained_path=dense_model_path
    )

    print("\nConversion complete!")
    print("=" * 60 + "\n")

    return moe_model


def verify_conversion(
    moe_model: MoESmolLM2Lightning,
    dense_model_path: str = "HuggingFaceTB/SmolLM2-135M",
    test_input: str = "The quick brown fox",
    tolerance: float = 0.1
) -> bool:
    """
    Verify that MoE model produces similar outputs to dense model.

    With uniform routing (small router init), MoE should produce
    outputs close to the dense model initially.

    Args:
        moe_model: Converted MoE model
        dense_model_path: Path to original dense model
        test_input: Test input string
        tolerance: Maximum allowed relative difference

    Returns:
        True if verification passes
    """
    print("\n" + "=" * 60)
    print("VERIFYING MoE CONVERSION")
    print("=" * 60)

    device = next(moe_model.parameters()).device

    # Load dense model for comparison
    print(f"Loading dense model from: {dense_model_path}")
    dense_model = LlamaForCausalLM.from_pretrained(
        dense_model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    dense_model.eval()

    # Get tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # Tokenize input
    inputs = tokenizer(test_input, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    print(f"Test input: '{test_input}'")
    print(f"Input tokens: {input_ids.shape}")

    # Get dense model output
    with torch.no_grad():
        dense_outputs = dense_model(input_ids)
        dense_logits = dense_outputs.logits

    # Get MoE model output
    moe_model.eval()
    with torch.no_grad():
        moe_outputs = moe_model(input_ids=input_ids)
        moe_logits = moe_outputs.logits

    # Compare outputs
    diff = (moe_logits - dense_logits).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    relative_diff = mean_diff / dense_logits.abs().mean().item()

    print(f"\nOutput comparison:")
    print(f"  Max difference:      {max_diff:.6f}")
    print(f"  Mean difference:     {mean_diff:.6f}")
    print(f"  Relative difference: {relative_diff:.4%}")

    # Check if within tolerance
    passed = relative_diff < tolerance

    if passed:
        print(f"\nVerification PASSED (relative diff {relative_diff:.4%} < {tolerance:.0%})")
    else:
        print(f"\nVerification FAILED (relative diff {relative_diff:.4%} >= {tolerance:.0%})")
        print("Note: Some difference is expected due to router weights.")

    # Compare next token predictions
    dense_next = torch.argmax(dense_logits[0, -1, :]).item()
    moe_next = torch.argmax(moe_logits[0, -1, :]).item()

    dense_token = tokenizer.decode([dense_next])
    moe_token = tokenizer.decode([moe_next])

    print(f"\nNext token prediction:")
    print(f"  Dense model: '{dense_token}' (id: {dense_next})")
    print(f"  MoE model:   '{moe_token}' (id: {moe_next})")

    if dense_next == moe_next:
        print("  Next token predictions MATCH")
    else:
        print("  Next token predictions DIFFER (may be acceptable with top-k sampling)")

    print("=" * 60 + "\n")

    # Clean up
    del dense_model
    torch.cuda.empty_cache()

    return passed


def scale_moe_experts(
    moe_model: MoESmolLM2Lightning,
    new_num_experts: int,
    strategy: str = "duplicate"
) -> MoESmolLM2Lightning:
    """
    Scale the number of experts in an MoE model.

    Args:
        moe_model: Existing MoE model
        new_num_experts: New number of experts
        strategy: Scaling strategy ('duplicate' or 'random_init')

    Returns:
        New MoE model with scaled experts
    """
    print(f"\n" + "=" * 60)
    print(f"SCALING MOE: {moe_model.num_experts} -> {new_num_experts} experts")
    print("=" * 60)

    if new_num_experts <= moe_model.num_experts:
        print("Warning: new_num_experts should be greater than current")

    # Create new MoE model with more experts
    scaled_model = MoESmolLM2Lightning(
        vocab_size=moe_model.hparams.vocab_size,
        block_size=moe_model.hparams.block_size,
        lr=moe_model.hparams.lr,
        warmup_steps=moe_model.hparams.warmup_steps,
        max_steps=moe_model.hparams.max_steps,
        num_experts=new_num_experts,
        num_experts_per_tok=moe_model.num_experts_per_tok,
        router_init_std=moe_model.router_init_std,
        router_aux_loss_coef=moe_model.router_aux_loss_coef,
        pretrained_path=None  # Don't load pretrained, we'll copy
    )

    # Copy non-MoE weights from old model
    scaled_model.model.load_state_dict(moe_model.model.state_dict())

    # Copy/duplicate expert weights
    for layer_idx in range(len(scaled_model.moe_layers)):
        old_moe_layer = moe_model.moe_layers[layer_idx]
        new_moe_layer = scaled_model.moe_layers[layer_idx]

        if strategy == "duplicate":
            # Duplicate experts cyclically
            for new_expert_idx in range(new_num_experts):
                old_expert_idx = new_expert_idx % moe_model.num_experts
                old_expert = old_moe_layer.experts[old_expert_idx]
                new_expert = new_moe_layer.experts[new_expert_idx]

                new_expert.gate_proj.weight.data.copy_(old_expert.gate_proj.weight.data)
                new_expert.up_proj.weight.data.copy_(old_expert.up_proj.weight.data)
                new_expert.down_proj.weight.data.copy_(old_expert.down_proj.weight.data)

    print(f"Copied weights using '{strategy}' strategy")
    print("=" * 60 + "\n")

    return scaled_model


if __name__ == "__main__":
    # Example usage
    print("Converting SmolLM2-135M to 4-expert MoE...")

    moe_model = convert_dense_to_moe(
        dense_model_path="HuggingFaceTB/SmolLM2-135M",
        num_experts=4,
        num_experts_per_tok=2
    )

    # Verify conversion
    verify_conversion(moe_model)

    # Example: Scale to 8 experts
    # scaled_model = scale_moe_experts(moe_model, new_num_experts=8)
