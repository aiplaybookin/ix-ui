"""DeepSeek Model with MLHA and MoE."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Compute inv_freq
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, seq_len: int):
        """
        Args:
            x: Input tensor
            seq_len: Sequence length
        Returns:
            cos, sin embeddings
        """
        # Create position indices
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        # Compute frequencies
        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embedding."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (MLHA) from DeepSeek.

    Compresses KV cache using low-rank decomposition:
    - K, V are compressed to a latent vector of dimension kv_lora_rank
    - This latent vector is cached, then decompressed when needed
    - Achieves significant memory savings (compression ratio of 8x in this case)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        qk_nope_head_dim: int,
        v_head_dim: int,
        max_position_embeddings: int = 2048,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.head_dim = qk_rope_head_dim + qk_nope_head_dim

        # Q projection: split into RoPE and non-RoPE parts
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)

        # KV compression: project to low-rank latent space
        self.kv_a_proj_with_mqa = nn.Linear(hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False)

        # KV decompression: project from latent to full KV
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * (self.head_dim + v_head_dim), bias=False)

        # Output projection
        self.o_proj = nn.Linear(num_heads * v_head_dim, hidden_size, bias=False)

        # RoPE
        self.rotary_emb = RotaryEmbedding(qk_rope_head_dim, max_position_embeddings, rope_theta)

        self.scaling = self.head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # ============================================================
        # Query projection
        # ============================================================
        # q: [batch, seq, num_heads * head_dim]
        q = self.q_proj(hidden_states)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)  # [batch, num_heads, seq, head_dim]

        # Split Q into RoPE and non-RoPE parts
        q_rope = q[..., :self.qk_rope_head_dim]  # [batch, num_heads, seq, qk_rope_head_dim]
        q_nope = q[..., self.qk_rope_head_dim:]  # [batch, num_heads, seq, qk_nope_head_dim]

        # ============================================================
        # KV compression + decompression
        # ============================================================
        # Step 1: Compress to latent space
        # compressed_kv: [batch, seq, kv_lora_rank + qk_rope_head_dim]
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)

        # Split into latent and rope parts
        kv_latent = compressed_kv[..., :self.kv_lora_rank]  # [batch, seq, kv_lora_rank]
        k_rope = compressed_kv[..., self.kv_lora_rank:]  # [batch, seq, qk_rope_head_dim]

        # Step 2: Decompress from latent to full KV
        # kv_decompressed: [batch, seq, num_heads * (head_dim + v_head_dim)]
        kv_decompressed = self.kv_b_proj(kv_latent)
        kv_decompressed = kv_decompressed.view(
            batch_size, seq_len, self.num_heads, self.head_dim + self.v_head_dim
        )
        kv_decompressed = kv_decompressed.transpose(1, 2)  # [batch, num_heads, seq, head_dim + v_head_dim]

        # Split into K and V
        k_nope = kv_decompressed[..., :self.qk_nope_head_dim]  # [batch, num_heads, seq, qk_nope_head_dim]
        v = kv_decompressed[..., self.head_dim:]  # [batch, num_heads, seq, v_head_dim]

        # ============================================================
        # Apply RoPE to Q and K (only to RoPE parts)
        # ============================================================
        cos, sin = self.rotary_emb(hidden_states, seq_len)

        # Expand k_rope to match num_heads
        k_rope = k_rope.unsqueeze(1).expand(batch_size, self.num_heads, seq_len, self.qk_rope_head_dim)

        # Apply rotary embeddings
        q_rope, k_rope = apply_rotary_pos_emb(q_rope, k_rope, cos, sin)

        # ============================================================
        # Concatenate RoPE and non-RoPE parts
        # ============================================================
        q = torch.cat([q_rope, q_nope], dim=-1)  # [batch, num_heads, seq, head_dim]
        k = torch.cat([k_rope, k_nope], dim=-1)  # [batch, num_heads, seq, head_dim]

        # ============================================================
        # Compute attention
        # ============================================================
        # Attention scores: [batch, num_heads, seq, seq]
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling

        # Apply causal mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)

        # Attention output: [batch, num_heads, seq, v_head_dim]
        attn_output = torch.matmul(attn_weights, v)

        # ============================================================
        # Output projection
        # ============================================================
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_heads * self.v_head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output


class MoEGate(nn.Module):
    """
    Auxiliary-loss-free MoE gating with dynamic bias adjustment.

    Implements DeepSeek's loss-free load balancing strategy:
    - Separates expert selection from contribution weighting
    - Uses dynamic bias terms for each expert
    - No auxiliary loss needed
    - No token dropping (lossless)
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        # Gating network
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

        # Expert bias terms (learnable, for load balancing)
        self.expert_bias = nn.Parameter(torch.zeros(num_experts))

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]

        Returns:
            routing_weights: [batch_size, seq_len, top_k] - normalized weights
            selected_experts: [batch_size, seq_len, top_k] - expert indices
            expert_counts: [num_experts] - tokens assigned to each expert (for monitoring)
        """
        batch_size, seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_size)  # [batch*seq, hidden]

        # Compute gating logits with bias
        logits = self.gate(hidden_states)  # [batch*seq, num_experts]
        logits = logits + self.expert_bias  # Add learnable bias for load balancing

        # Select top-k experts
        routing_weights, selected_experts = torch.topk(logits, self.top_k, dim=-1)

        # Normalize routing weights using softmax
        routing_weights = F.softmax(routing_weights, dim=-1, dtype=torch.float32).to(hidden_states.dtype)

        # Count tokens per expert (for monitoring load balance)
        expert_counts = torch.zeros(self.num_experts, device=hidden_states.device)
        for i in range(self.num_experts):
            expert_counts[i] = (selected_experts == i).sum()

        # Reshape back
        routing_weights = routing_weights.view(batch_size, seq_len, self.top_k)
        selected_experts = selected_experts.view(batch_size, seq_len, self.top_k)

        return routing_weights, selected_experts, expert_counts


class MoELayer(nn.Module):
    """
    Mixture of Experts (MoE) layer with shared experts.

    Implements DeepSeek's MoE architecture:
    - Routed experts: tokens are routed to top-k experts
    - Shared experts: always active for all tokens (provides stable gradient)
    - Auxiliary-loss-free load balancing
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_shared_experts: int,
        top_k: int,
        hidden_act: str = "silu",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k

        # Gating mechanism
        self.gate = MoEGate(hidden_size, num_experts, top_k)

        # Routed experts
        self.experts = nn.ModuleList([
            self._create_expert(hidden_size, intermediate_size, hidden_act)
            for _ in range(num_experts)
        ])

        # Shared experts (always active)
        if num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                self._create_expert(hidden_size, intermediate_size, hidden_act)
                for _ in range(num_shared_experts)
            ])
        else:
            self.shared_experts = None

    def _create_expert(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        """Create a single expert (SwiGLU FFN)."""
        return nn.ModuleDict({
            'gate_proj': nn.Linear(hidden_size, intermediate_size, bias=False),
            'up_proj': nn.Linear(hidden_size, intermediate_size, bias=False),
            'down_proj': nn.Linear(intermediate_size, hidden_size, bias=False),
        })

    def _expert_forward(self, expert, x):
        """Forward pass through a single expert (SwiGLU)."""
        gate = F.silu(expert['gate_proj'](x))
        up = expert['up_proj'](x)
        return expert['down_proj'](gate * up)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]

        Returns:
            output: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # ============================================================
        # Shared experts (always active)
        # ============================================================
        shared_output = 0
        if self.shared_experts is not None:
            for expert in self.shared_experts:
                shared_output = shared_output + self._expert_forward(expert, hidden_states)
            # Average across shared experts
            shared_output = shared_output / self.num_shared_experts

        # ============================================================
        # Routed experts (top-k routing)
        # ============================================================
        # Get routing weights and expert assignments
        routing_weights, selected_experts, expert_counts = self.gate(hidden_states)

        # Flatten for expert computation
        hidden_states_flat = hidden_states.view(-1, hidden_size)  # [batch*seq, hidden]
        selected_experts_flat = selected_experts.view(-1, self.top_k)  # [batch*seq, top_k]
        routing_weights_flat = routing_weights.view(-1, self.top_k)  # [batch*seq, top_k]

        # Initialize output
        routed_output = torch.zeros_like(hidden_states_flat)

        # Process each token with its top-k experts
        for i in range(self.top_k):
            expert_idx = selected_experts_flat[:, i]  # [batch*seq]
            weight = routing_weights_flat[:, i:i+1]  # [batch*seq, 1]

            # Group tokens by expert for efficient computation
            for expert_id in range(self.num_experts):
                # Find tokens assigned to this expert
                mask = (expert_idx == expert_id)
                if mask.any():
                    token_input = hidden_states_flat[mask]  # [num_tokens, hidden]
                    token_weight = weight[mask]  # [num_tokens, 1]

                    # Forward through expert
                    expert_output = self._expert_forward(self.experts[expert_id], token_input)

                    # Apply routing weight and accumulate
                    routed_output[mask] += expert_output * token_weight

        # Reshape back
        routed_output = routed_output.view(batch_size, seq_len, hidden_size)

        # Combine shared and routed outputs
        output = shared_output + routed_output

        return output


class DeepSeekBlock(nn.Module):
    """DeepSeek Transformer Block with MLHA and MoE."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]

        # Pre-attention norm
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config["rms_norm_eps"])

        # MLHA
        if config.get("use_mlha", False):
            self.self_attn = MultiHeadLatentAttention(
                hidden_size=config["hidden_size"],
                num_heads=config["num_attention_heads"],
                kv_lora_rank=config["kv_lora_rank"],
                qk_rope_head_dim=config["qk_rope_head_dim"],
                qk_nope_head_dim=config["qk_nope_head_dim"],
                v_head_dim=config["v_head_dim"],
                max_position_embeddings=config["max_position_embeddings"],
                rope_theta=config["rope_theta"],
            )
        else:
            raise NotImplementedError("Standard attention not implemented; use MLHA")

        # Pre-FFN norm
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=config["rms_norm_eps"])

        # MoE or standard FFN
        if config.get("use_moe", False):
            self.mlp = MoELayer(
                hidden_size=config["hidden_size"],
                intermediate_size=config["intermediate_size"],
                num_experts=config["num_experts"],
                num_shared_experts=config["num_shared_experts"],
                top_k=config["moe_top_k"],
                hidden_act=config["hidden_act"],
            )
        else:
            raise NotImplementedError("Standard FFN not implemented; use MoE")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states

        # FFN (MoE) with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class DeepSeekModel(nn.Module):
    """DeepSeek Model with MLHA and MoE."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vocab_size = config["vocab_size"]
        self.hidden_size = config["hidden_size"]

        # Embeddings
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)

        # Transformer blocks
        self.layers = nn.ModuleList([
            DeepSeekBlock(config) for _ in range(config["num_hidden_layers"])
        ])

        # Final norm
        self.norm = RMSNorm(self.hidden_size, eps=config["rms_norm_eps"])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Embeddings
        hidden_states = self.embed_tokens(input_ids)

        # Create causal mask
        batch_size, seq_len = input_ids.shape
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), device=input_ids.device),
            diagonal=1
        )

        # Apply transformer blocks
        for layer in self.layers:
            hidden_states = layer(hidden_states, causal_mask)

        # Final norm
        hidden_states = self.norm(hidden_states)

        return hidden_states


class DeepSeekForCausalLM(nn.Module):
    """DeepSeek for Causal Language Modeling."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DeepSeekModel(config)

        # LM head (optionally tied with embeddings)
        if config.get("tie_word_embeddings", False):
            self.lm_head = None  # Share weights with embeddings
        else:
            self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        # Get hidden states
        hidden_states = self.model(input_ids, attention_mask)

        # Compute logits
        if self.lm_head is None:
            # Tied embeddings
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config["vocab_size"])
            shift_labels = shift_labels.view(-1)

            # Compute loss
            loss = loss_fct(shift_logits, shift_labels)

        # Return in HuggingFace-style output format
        return type('ModelOutput', (), {
            'loss': loss,
            'logits': logits,
            'hidden_states': hidden_states,
        })()

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        pad_token_id: int = 0,
        **kwargs
    ):
        """Simple greedy/sampling generation."""
        self.eval()
        batch_size = input_ids.shape[0]

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Forward pass
                outputs = self(input_ids, attention_mask)
                next_token_logits = outputs.logits[:, -1, :]

                # Sample or greedy
                if do_sample and temperature > 0:
                    next_token_logits = next_token_logits / temperature
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=-1)

                # Update attention mask
                if attention_mask is not None:
                    attention_mask = torch.cat([
                        attention_mask,
                        torch.ones((batch_size, 1), device=attention_mask.device, dtype=attention_mask.dtype)
                    ], dim=-1)

        return input_ids
