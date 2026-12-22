import torch

def forget_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
                W_f: torch.Tensor, b_f: torch.Tensor) -> torch.Tensor:
    """
    Returns the forget-gate values with the shape and dtype of h_prev.
    """
    # Concatenate previous hidden state and current input
    combined = torch.cat((h_prev, x_t), dim=-1)

    # Linear transformation
    z = torch.matmul(combined, W_f.T) + b_f

    # Apply sigmoid activation
    return torch.sigmoid(z)
