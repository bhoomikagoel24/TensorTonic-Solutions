import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # A = np.asarray(A, dtype=float)
    # n = A.shape[0]

    A = np.array(A, dtype=float)

    try:
        return np.linalg.inv(A)
        # return np.linalg.solve(A, np.eye(len(A)))        # AX=I
    except np.linalg.LinAlgError:
        return None