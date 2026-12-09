import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    x = np.asarray(x, dtype=float)

    # create a random generator
    rng = np.random.default_rng(seed)
    # create random indices: bootstrap samples
    idx = rng.integers(0, len(x), size=(n_bootstrap, len(x)))
    samples = x[idx]

    # calculate sample means
    means = np.mean(samples, axis=1)

    # Calculate confidence interval CI
    alpha = (1 - ci) / 2

    # calculate confidence interval bounds
    return {
        "bootstrap_mean": float(np.mean(means)),
        "lower": float(np.quantile(means, alpha)),
        "upper": float(np.quantile(means, 1 - alpha))
    }