import torch

def output_gate(h_prev: torch.Tensor, x_t: torch.Tensor, C_t: torch.Tensor,
                W_o: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with output_gate and hidden_state, both with the shape and dtype of h_prev.
    """
    # Step 1: Concatenate previous hidden state and current input
    joined = torch.cat((h_prev, x_t), dim=-1)

    # Step 2: Calculate the output gate
    output_gate = torch.sigmoid(joined @ W_o.T + b_o)

    # Step 3: Bound the updated cell state using tanh
    bounded_memory = torch.tanh(C_t)

    # Step 4: Calculate the new hidden state
    hidden_state = output_gate * bounded_memory

    # Step 5: Return both results
    return {
        "output_gate": output_gate,
        "hidden_state": hidden_state
    }