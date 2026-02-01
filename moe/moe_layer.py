"""Sparse Mixture of Experts Layer."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .expert import Expert
from .router import Router


class SparseMoELayer(nn.Module):
    """
    Sparse Mixture of Experts layer.

    Replaces a standard MLP layer with multiple expert MLPs and a router.
    Each token is routed to top-k experts, and outputs are weighted sum.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int = 2,
        hidden_act: str = "silu",
        router_init_std: float = 0.01,
        router_aux_loss_coef: float = 0.01
    ):
        """
        Args:
            hidden_size: Model hidden dimension
            intermediate_size: FFN intermediate dimension
            num_experts: Number of expert MLPs
            num_experts_per_tok: Number of experts per token (top-k)
            hidden_act: Activation function
            router_init_std: Router initialization std
            router_aux_loss_coef: Auxiliary loss coefficient
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok

        # Router
        self.router = Router(
            hidden_size=hidden_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            router_init_std=router_init_std,
            router_aux_loss_coef=router_aux_loss_coef
        )

        # Expert modules
        self.experts = nn.ModuleList([
            Expert(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=hidden_act
            )
            for _ in range(num_experts)
        ])

    def forward(
        self,
        hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MoE layer.

        Args:
            hidden_states: Input tensor [batch_size, seq_len, hidden_size]

        Returns:
            output: Output tensor [batch_size, seq_len, hidden_size]
            aux_loss: Auxiliary load balancing loss (scalar)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Route tokens to experts
        router_logits, top_k_weights, top_k_indices, aux_loss = self.router(hidden_states)

        # Compute expert outputs
        # For efficiency, we process all tokens through all selected experts
        # and then combine using the routing weights

        # Initialize output tensor
        output = torch.zeros_like(hidden_states)

        # Flatten for processing
        hidden_flat = hidden_states.view(-1, hidden_size)  # [batch*seq, hidden]
        output_flat = output.view(-1, hidden_size)
        top_k_weights_flat = top_k_weights.view(-1, self.num_experts_per_tok)  # [batch*seq, k]
        top_k_indices_flat = top_k_indices.view(-1, self.num_experts_per_tok)  # [batch*seq, k]

        # Process each expert
        for expert_idx, expert in enumerate(self.experts):
            # Find tokens routed to this expert
            # expert_mask: [batch*seq, k] boolean mask where this expert is selected
            expert_mask = (top_k_indices_flat == expert_idx)

            # Get token indices and corresponding weight positions
            token_indices, k_indices = torch.where(expert_mask)

            if len(token_indices) == 0:
                continue

            # Get tokens for this expert
            expert_input = hidden_flat[token_indices]  # [num_selected, hidden]

            # Process through expert
            expert_output = expert(expert_input)  # [num_selected, hidden]

            # Get weights for these tokens
            weights = top_k_weights_flat[token_indices, k_indices].unsqueeze(-1)  # [num_selected, 1]

            # Add weighted output
            output_flat.index_add_(0, token_indices, expert_output * weights)

        # Reshape output
        output = output_flat.view(batch_size, seq_len, hidden_size)

        return output, aux_loss

    def load_from_llama_mlp(self, llama_mlp):
        """
        Load weights from a LlamaMLP module to ALL experts.

        This duplicates the dense MLP weights to all experts,
        which is the key technique for stable MoE upcycling.

        Args:
            llama_mlp: HuggingFace LlamaMLP instance
        """
        for expert in self.experts:
            expert.load_from_llama_mlp(llama_mlp)
