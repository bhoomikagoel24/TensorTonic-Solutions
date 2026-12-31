import torch

def lstm_forward(X: torch.Tensor, W_f: torch.Tensor, W_i: torch.Tensor,
                 W_c: torch.Tensor, W_o: torch.Tensor, b_f: torch.Tensor,
                 b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor,
                 W_y: torch.Tensor, b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O),
    final_hidden_state of shape (N, H), and
    final_cell_state of shape (N, H).
    """
    N, T, D = X.shape
    H = W_f.shape[0]

    # Initialize hidden and cell states
    h = torch.zeros((N, H), dtype=X.dtype, device=X.device)
    c = torch.zeros((N, H), dtype=X.dtype, device=X.device)

    outputs = []

    for t in range(T):
        x_t = X[:, t, :]

        # Concatenate previous hidden state and current input
        combined = torch.cat((h, x_t), dim=1)

        # Forget gate
        f = torch.sigmoid(combined @ W_f.T + b_f)

        # Input gate
        i = torch.sigmoid(combined @ W_i.T + b_i)

        # Candidate cell state
        c_tilde = torch.tanh(combined @ W_c.T + b_c)

        # Update cell state
        c = f * c + i * c_tilde

        # Output gate
        o = torch.sigmoid(combined @ W_o.T + b_o)

        # Update hidden state
        h = o * torch.tanh(c)

        # Project hidden state to output
        y = h @ W_y.T + b_y
        outputs.append(y)

    # Stack outputs along the time dimension
    outputs = torch.stack(outputs, dim=1)

    return {
        "outputs": outputs,
        "final_hidden_state": h,
        "final_cell_state": c
    }