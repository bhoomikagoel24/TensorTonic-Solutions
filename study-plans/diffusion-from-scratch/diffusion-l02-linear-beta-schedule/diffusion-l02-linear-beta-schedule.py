import numpy as np

def linear_beta_schedule(num_steps: int, beta_start: float, beta_end: float) -> dict:
    """
    Returns a dict with float64 arrays "betas", "alphas" and "alpha_bars", each of shape (num_steps,).
    """
# generates evenly spaced values between beta_start and beta_end. It also handles num_steps = 1 correctly.
    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    alphas = 1.0 - betas  # calculates the variance retained at each timestep.
    alpha_bars = np.cumprod(alphas) # calculates the cumulative product of alphas.
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars
    }
