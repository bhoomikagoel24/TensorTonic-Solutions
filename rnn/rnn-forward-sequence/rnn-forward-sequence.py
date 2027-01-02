import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    h_t = h_0
    hidden_states = []

    # Process each time step sequentially
    for t in range(X.shape[1]):
        x_t = X[:, t, :]

        # Vanilla RNN update
        h_t = torch.tanh(
            x_t @ W_xh.T +
            h_t @ W_hh.T +
            b_h
        )

        # Store current hidden state
        hidden_states.append(h_t)

    # Stack hidden states along the time dimension
    hidden_states = torch.stack(hidden_states, dim=1)

    return {
        "hidden_states": hidden_states,
        "final_hidden_state": h_t
    }
