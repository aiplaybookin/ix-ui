"""Top-K Router with load balancing loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Router(nn.Module):
    """
    Top-K router for Mixture of Experts.

    Routes each token to top-k experts based on learned routing weights.
    Includes auxiliary load balancing loss to prevent expert collapse.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int = 2,
        router_init_std: float = 0.01,
        router_aux_loss_coef: float = 0.01
    ):
        """
        Args:
            hidden_size: Model hidden dimension
            num_experts: Total number of experts
            num_experts_per_tok: Number of experts to route each token to (top-k)
            router_init_std: Standard deviation for router weight initialization
            router_aux_loss_coef: Coefficient for auxiliary load balancing loss
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.router_aux_loss_coef = router_aux_loss_coef

        # Router gate: projects hidden states to expert logits
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

        # Initialize with small weights for near-uniform initial routing
        nn.init.normal_(self.gate.weight, mean=0.0, std=router_init_std)

    def forward(self, hidden_states: torch.Tensor):
        """
        Route tokens to experts.

        Args:
            hidden_states: Input tensor of shape [batch_size, seq_len, hidden_size]

        Returns:
            router_logits: Raw logits [batch_size, seq_len, num_experts]
            top_k_weights: Normalized weights for top-k experts [batch_size, seq_len, k]
            top_k_indices: Indices of top-k experts [batch_size, seq_len, k]
            aux_loss: Load balancing auxiliary loss (scalar)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Compute router logits
        router_logits = self.gate(hidden_states)  # [batch, seq, num_experts]

        # Compute routing probabilities
        router_probs = F.softmax(router_logits, dim=-1)  # [batch, seq, num_experts]

        # Select top-k experts
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.num_experts_per_tok, dim=-1
        )  # [batch, seq, k]

        # Normalize top-k weights to sum to 1
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        # Compute auxiliary load balancing loss
        aux_loss = self._compute_load_balance_loss(router_probs, top_k_indices)

        return router_logits, top_k_weights, top_k_indices, aux_loss

    def _compute_load_balance_loss(
        self,
        router_probs: torch.Tensor,
        top_k_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute load balancing auxiliary loss.

        This loss encourages uniform routing across experts to prevent
        expert collapse (where only a few experts are used).

        The loss is: aux_loss_coef * num_experts * sum_i(f_i * P_i)
        where:
            f_i = fraction of tokens routed to expert i
            P_i = average routing probability for expert i

        Args:
            router_probs: Routing probabilities [batch, seq, num_experts]
            top_k_indices: Selected expert indices [batch, seq, k]

        Returns:
            Scalar auxiliary loss
        """
        batch_size, seq_len, num_experts = router_probs.shape
        num_tokens = batch_size * seq_len

        # Flatten for easier computation
        router_probs_flat = router_probs.view(-1, num_experts)  # [tokens, experts]
        top_k_indices_flat = top_k_indices.view(-1, self.num_experts_per_tok)  # [tokens, k]

        # Compute f_i: fraction of tokens assigned to each expert
        # Create one-hot encoding of selected experts
        expert_mask = torch.zeros(
            num_tokens, num_experts,
            device=router_probs.device,
            dtype=router_probs.dtype
        )
        expert_mask.scatter_(1, top_k_indices_flat, 1.0)

        # f_i = mean tokens per expert (normalized by k since each token selects k experts)
        tokens_per_expert = expert_mask.sum(dim=0)  # [num_experts]
        f_i = tokens_per_expert / (num_tokens * self.num_experts_per_tok / num_experts)
        f_i = f_i / f_i.sum()  # Normalize to sum to 1

        # Compute P_i: average routing probability per expert
        P_i = router_probs_flat.mean(dim=0)  # [num_experts]

        # Load balance loss
        aux_loss = self.router_aux_loss_coef * num_experts * (f_i * P_i).sum()

        return aux_loss
