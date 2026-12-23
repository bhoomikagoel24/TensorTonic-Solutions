import torch

def input_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
               W_i: torch.Tensor, b_i: torch.Tensor,
               W_c: torch.Tensor, b_c: torch.Tensor) -> dict:
    """
    Returns a dictionary with input_gate and candidate_state, each with the shape and dtype of h_prev.
    """
    # Step 1: Concatenate previous hidden state and current input
    # Step 2: CAlculate input GATE
    # Step 3: Calculate the Candidate Score
    # Step 4: Return both Branches
    joined = torch.cat((h_prev, x_t), dim=-1)
    input_gate = torch.sigmoid(joined @ W_i.T + b_i)
    candidate_state = torch.tanh(joined @ W_c.T + b_c)
    return {
        "input_gate": input_gate,
        "candidate_state": candidate_state
    }