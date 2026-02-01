"""Tests for MoE implementation."""

import sys
sys.path.insert(0, '/root/SmolL2-135M')

import torch
import torch.nn as nn
import pytest
from transformers import AutoTokenizer

from config import MODEL_CONFIG, TOKENIZER_NAME, VOCAB_SIZE
from moe.expert import Expert
from moe.router import Router
from moe.moe_layer import SparseMoELayer


class TestExpert:
    """Tests for the Expert module."""

    def test_expert_init(self):
        """Test expert initialization."""
        expert = Expert(
            hidden_size=576,
            intermediate_size=1536,
            hidden_act="silu"
        )

        assert expert.hidden_size == 576
        assert expert.intermediate_size == 1536
        assert expert.gate_proj.in_features == 576
        assert expert.gate_proj.out_features == 1536
        assert expert.up_proj.in_features == 576
        assert expert.up_proj.out_features == 1536
        assert expert.down_proj.in_features == 1536
        assert expert.down_proj.out_features == 576

    def test_expert_forward(self):
        """Test expert forward pass."""
        expert = Expert(hidden_size=576, intermediate_size=1536)
        x = torch.randn(2, 10, 576)  # batch=2, seq=10, hidden=576

        output = expert(x)

        assert output.shape == x.shape
        assert output.dtype == x.dtype

    def test_expert_forward_2d(self):
        """Test expert forward with 2D input (selected tokens)."""
        expert = Expert(hidden_size=576, intermediate_size=1536)
        x = torch.randn(20, 576)  # 20 tokens, hidden=576

        output = expert(x)

        assert output.shape == x.shape


class TestRouter:
    """Tests for the Router module."""

    def test_router_init(self):
        """Test router initialization."""
        router = Router(
            hidden_size=576,
            num_experts=4,
            num_experts_per_tok=2,
            router_init_std=0.01
        )

        assert router.hidden_size == 576
        assert router.num_experts == 4
        assert router.num_experts_per_tok == 2
        assert router.gate.in_features == 576
        assert router.gate.out_features == 4

    def test_router_small_init(self):
        """Test that router weights are initialized small."""
        router = Router(
            hidden_size=576,
            num_experts=4,
            router_init_std=0.01
        )

        weights_std = router.gate.weight.std().item()
        assert weights_std < 0.05  # Should be close to 0.01

    def test_router_forward(self):
        """Test router forward pass."""
        router = Router(
            hidden_size=576,
            num_experts=4,
            num_experts_per_tok=2
        )
        x = torch.randn(2, 10, 576)

        router_logits, top_k_weights, top_k_indices, aux_loss = router(x)

        assert router_logits.shape == (2, 10, 4)
        assert top_k_weights.shape == (2, 10, 2)
        assert top_k_indices.shape == (2, 10, 2)
        assert aux_loss.shape == ()  # Scalar

    def test_router_weights_normalized(self):
        """Test that router weights sum to 1."""
        router = Router(
            hidden_size=576,
            num_experts=4,
            num_experts_per_tok=2
        )
        x = torch.randn(2, 10, 576)

        _, top_k_weights, _, _ = router(x)

        weight_sums = top_k_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    def test_router_indices_valid(self):
        """Test that router indices are valid expert indices."""
        num_experts = 4
        router = Router(
            hidden_size=576,
            num_experts=num_experts,
            num_experts_per_tok=2
        )
        x = torch.randn(2, 10, 576)

        _, _, top_k_indices, _ = router(x)

        assert top_k_indices.min() >= 0
        assert top_k_indices.max() < num_experts


class TestSparseMoELayer:
    """Tests for the SparseMoELayer module."""

    def test_moe_layer_init(self):
        """Test MoE layer initialization."""
        moe = SparseMoELayer(
            hidden_size=576,
            intermediate_size=1536,
            num_experts=4,
            num_experts_per_tok=2
        )

        assert moe.hidden_size == 576
        assert moe.intermediate_size == 1536
        assert moe.num_experts == 4
        assert len(moe.experts) == 4
        assert isinstance(moe.router, Router)

    def test_moe_layer_forward(self):
        """Test MoE layer forward pass."""
        moe = SparseMoELayer(
            hidden_size=576,
            intermediate_size=1536,
            num_experts=4,
            num_experts_per_tok=2
        )
        x = torch.randn(2, 10, 576)

        output, aux_loss = moe(x)

        assert output.shape == x.shape
        assert aux_loss.shape == ()

    def test_moe_layer_deterministic(self):
        """Test that MoE layer gives consistent outputs."""
        moe = SparseMoELayer(
            hidden_size=576,
            intermediate_size=1536,
            num_experts=4,
            num_experts_per_tok=2
        )
        moe.eval()
        x = torch.randn(2, 10, 576)

        with torch.no_grad():
            output1, _ = moe(x)
            output2, _ = moe(x)

        assert torch.allclose(output1, output2)

    def test_moe_layer_gradient_flow(self):
        """Test that gradients flow through MoE layer."""
        moe = SparseMoELayer(
            hidden_size=576,
            intermediate_size=1536,
            num_experts=4,
            num_experts_per_tok=2
        )
        x = torch.randn(2, 10, 576, requires_grad=True)

        output, aux_loss = moe(x)
        loss = output.sum() + aux_loss
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape
        # Check that expert weights have gradients
        for expert in moe.experts:
            assert expert.gate_proj.weight.grad is not None

    def test_moe_weight_copy(self):
        """Test copying weights from LlamaMLP-like module."""
        from transformers import LlamaConfig, LlamaForCausalLM

        # Create a small Llama config for testing
        config = LlamaConfig(
            hidden_size=576,
            intermediate_size=1536,
            num_hidden_layers=1,
            num_attention_heads=9,
            num_key_value_heads=3,
            vocab_size=1000,
        )
        llama = LlamaForCausalLM(config)
        original_mlp = llama.model.layers[0].mlp

        # Create MoE layer and copy weights
        moe = SparseMoELayer(
            hidden_size=576,
            intermediate_size=1536,
            num_experts=4,
            num_experts_per_tok=2
        )
        moe.load_from_llama_mlp(original_mlp)

        # Verify all experts have the same weights as original
        for expert in moe.experts:
            assert torch.allclose(
                expert.gate_proj.weight,
                original_mlp.gate_proj.weight
            )
            assert torch.allclose(
                expert.up_proj.weight,
                original_mlp.up_proj.weight
            )
            assert torch.allclose(
                expert.down_proj.weight,
                original_mlp.down_proj.weight
            )


class TestMoEIntegration:
    """Integration tests for the full MoE system."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_moe_model_creation(self):
        """Test creating the full MoE model."""
        from model_moe import MoESmolLM2Lightning

        model = MoESmolLM2Lightning(
            vocab_size=VOCAB_SIZE,
            block_size=128,
            lr=0.0003,
            warmup_steps=10,
            max_steps=100,
            num_experts=4,
            num_experts_per_tok=2,
            pretrained_path=None  # Don't load pretrained for test
        )

        assert model.num_experts == 4
        assert model.num_experts_per_tok == 2
        assert len(model.moe_layers) == 30  # 30 layers

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_moe_model_forward(self):
        """Test MoE model forward pass."""
        from model_moe import MoESmolLM2Lightning

        model = MoESmolLM2Lightning(
            vocab_size=VOCAB_SIZE,
            block_size=128,
            lr=0.0003,
            warmup_steps=10,
            max_steps=100,
            num_experts=4,
            num_experts_per_tok=2,
            pretrained_path=None
        ).cuda()

        input_ids = torch.randint(0, VOCAB_SIZE, (2, 32)).cuda()
        labels = input_ids.clone()

        outputs = model(input_ids=input_ids, labels=labels)

        assert outputs.loss is not None
        assert outputs.logits.shape == (2, 32, VOCAB_SIZE)
        assert outputs.aux_loss is not None


def test_parameter_count():
    """Test that MoE increases parameter count as expected."""
    from model_moe import MoESmolLM2Lightning
    from transformers import LlamaConfig, LlamaForCausalLM

    # Dense model params
    config = LlamaConfig(**MODEL_CONFIG, vocab_size=VOCAB_SIZE)
    dense_model = LlamaForCausalLM(config)
    dense_params = sum(p.numel() for p in dense_model.parameters())

    print(f"Dense model params: {dense_params:,}")

    # Expected MoE params with 4 experts
    # Each layer's MLP has: gate_proj + up_proj + down_proj
    # = 576*1536 + 576*1536 + 1536*576 = 2,654,208 per layer
    # With 4 experts: 4 * 2,654,208 = 10,616,832 per layer
    # Plus router: 576 * 4 = 2,304 per layer
    # Increase per layer: 10,616,832 + 2,304 - 2,654,208 = 7,964,928

    # MoE model params (without loading to save memory)
    moe_layer = SparseMoELayer(
        hidden_size=576,
        intermediate_size=1536,
        num_experts=4,
        num_experts_per_tok=2
    )
    moe_layer_params = sum(p.numel() for p in moe_layer.parameters())
    print(f"MoE layer params: {moe_layer_params:,}")

    # Verify MoE layer has ~4x MLP params plus router
    mlp_params = 576 * 1536 * 3  # gate + up + down
    expected_moe_params = mlp_params * 4 + 576 * 4  # 4 experts + router
    assert moe_layer_params == expected_moe_params, f"Expected {expected_moe_params}, got {moe_layer_params}"


if __name__ == "__main__":
    print("Running MoE tests...")

    # Run basic tests
    print("\n=== Testing Expert ===")
    test_expert = TestExpert()
    test_expert.test_expert_init()
    test_expert.test_expert_forward()
    test_expert.test_expert_forward_2d()
    print("Expert tests passed!")

    print("\n=== Testing Router ===")
    test_router = TestRouter()
    test_router.test_router_init()
    test_router.test_router_small_init()
    test_router.test_router_forward()
    test_router.test_router_weights_normalized()
    test_router.test_router_indices_valid()
    print("Router tests passed!")

    print("\n=== Testing SparseMoELayer ===")
    test_moe = TestSparseMoELayer()
    test_moe.test_moe_layer_init()
    test_moe.test_moe_layer_forward()
    test_moe.test_moe_layer_deterministic()
    test_moe.test_moe_layer_gradient_flow()
    test_moe.test_moe_weight_copy()
    print("SparseMoELayer tests passed!")

    print("\n=== Testing Parameter Count ===")
    test_parameter_count()
    print("Parameter count test passed!")

    if torch.cuda.is_available():
        print("\n=== Testing MoE Integration (CUDA) ===")
        test_int = TestMoEIntegration()
        test_int.test_moe_model_creation()
        test_int.test_moe_model_forward()
        print("Integration tests passed!")
    else:
        print("\nSkipping CUDA integration tests (no GPU available)")

    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
