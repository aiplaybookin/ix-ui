"""Single Expert module (SwiGLU MLP)."""

import torch
import torch.nn as nn


class Expert(nn.Module):
    """
    Single expert implementing SwiGLU MLP.

    This is equivalent to LlamaMLP from HuggingFace transformers.
    Architecture: SwiGLU with gate_proj, up_proj, down_proj
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "silu"
    ):
        """
        Args:
            hidden_size: Model hidden dimension (576 for SmolLM2-135M)
            intermediate_size: FFN intermediate dimension (1536 for SmolLM2-135M)
            hidden_act: Activation function (silu for SwiGLU)
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # SwiGLU components
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        # Activation function
        if hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {hidden_act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert.

        Args:
            x: Input tensor of shape [batch_size, seq_len, hidden_size]
               or [num_tokens, hidden_size] for selected tokens

        Returns:
            Output tensor of same shape as input
        """
        # SwiGLU: down_proj(act(gate_proj(x)) * up_proj(x))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def load_from_llama_mlp(self, llama_mlp):
        """
        Load weights from a LlamaMLP module.

        Args:
            llama_mlp: HuggingFace LlamaMLP instance
        """
        self.gate_proj.weight.data.copy_(llama_mlp.gate_proj.weight.data)
        self.up_proj.weight.data.copy_(llama_mlp.up_proj.weight.data)
        self.down_proj.weight.data.copy_(llama_mlp.down_proj.weight.data)
