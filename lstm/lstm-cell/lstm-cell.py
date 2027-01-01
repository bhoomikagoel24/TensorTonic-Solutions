import torch

def lstm_cell(x_t: torch.Tensor, h_prev: torch.Tensor, C_prev: torch.Tensor,
              W_f: torch.Tensor, W_i: torch.Tensor, W_c: torch.Tensor, W_o: torch.Tensor,
              b_f: torch.Tensor, b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_state and cell_state, both with the shape of h_prev and the dtype of x_t.
    """
    # Concatenate hidden state and input in the order [h_prev, x_t]
    combined = torch.cat((h_prev, x_t), dim=-1)

    # Forget gate
    f_t = torch.sigmoid(combined @ W_f.T + b_f)

    # Input gate
    i_t = torch.sigmoid(combined @ W_i.T + b_i)

    # Candidate cell state
    C_candidate = torch.tanh(combined @ W_c.T + b_c)

    # Updated cell state
    C_t = f_t * C_prev + i_t * C_candidate

    # Output gate
    o_t = torch.sigmoid(combined @ W_o.T + b_o)

    # Updated hidden state
    h_t = o_t * torch.tanh(C_t)

    return {
        "hidden_state": h_t,
        "cell_state": C_t
    }
