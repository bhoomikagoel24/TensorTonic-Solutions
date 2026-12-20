import numpy as np

def cosine_noise_schedule(num_steps: int, s: float, max_beta: float) -> dict:
    """
    Returns float64 arrays "betas" and "alpha_bars".
    """

    # Step 1: Generate T+1 timesteps
    u = np.arange(num_steps + 1, dtype=np.float64)

    # Step 2: Calculate cosine function
    f = np.cos(
        ((u / num_steps + s) / (1 + s)) * np.pi / 2
    ) ** 2

    # Step 3: Calculate and clip betas
    betas = np.minimum(
        1 - f[1:] / f[:-1],
        max_beta
    )

    # Step 4: Calculate cumulative product
    alpha_bars = np.cumprod(1 - betas)

    return {
        "betas": betas,
        "alpha_bars": alpha_bars
    }