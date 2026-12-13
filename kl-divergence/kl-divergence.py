import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    p = np.asarray(p)
    q = np.asarray(q)

# Ignore terms where p is zero. Ex: p = [0.4, 0.0, 0.6] then the MASK = [True,False, True]
    mask = p>0

    # Select corresponding positive probabilities. Alignment To be same among both
    p_pos = p[mask]
    q_pos = q[mask]

    # Clamp q values to at least eps before Division. (Qn demands)
    q_pos = np.maximum(q_pos, eps)

    # Calculate KL divergence
    divergence = np.sum(
        p_pos * np.log(p_pos / q_pos)
    )

    return float(divergence)