import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    x = np.asarray(x, dtype=float)
    mean = np.mean(x)
    s = np.std(x, ddof=1)

    if s==0:
        if mean == mu0:
            return 0.0
        return float(np.copysign(np.inf, mean-mu0))

    t = (mean-mu0) / (s/np.sqrt(len(x)))
    return float(t)