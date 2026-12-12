import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Step 1: Convert input into NumPy array
    x = np.asarray(x, dtype=float)

    # Step 2: Generate random numbers
    if rng is not None:
        random_values = rng.random(x.shape)
    else:
        random_values = np.random.random(x.shape)

    # Step 3: Generate binary mask
    mask = (random_values < (1 - p)).astype(float)

    # Step 4: Scale the mask
    dropout_pattern = mask / (1 - p)

    # Step 5: Apply dropout
    output = x * dropout_pattern

    # Step 6: Return output and scaled mask
    return output, dropout_pattern