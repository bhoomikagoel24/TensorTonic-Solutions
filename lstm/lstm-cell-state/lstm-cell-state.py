import torch

def update_cell_state(C_prev: torch.Tensor, f_t: torch.Tensor,
                      i_t: torch.Tensor, c_tilde: torch.Tensor) -> torch.Tensor:
    """
    Returns the updated cell state with the shape and dtype of the inputs.
    """
    # Step 1: Retain information from previous memory
    retained_memory = f_t * C_prev

    # Step 2: Calculate the new information to write
    new_memory = i_t * c_tilde

    # Step 3: Combine old and new memory
    C_t = retained_memory + new_memory

    return C_t
