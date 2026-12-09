import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    
    A = np.asarray(A, dtype=float)
    n = len(A)               # n = A.shape[0]

    aug = np.hstack((A, np.eye(n)))

    for i in range(n):
        p = i + np.argmax(np.abs(aug[i:, i]))

        if abs(aug[p, i]) < 1e-12:
            return None

        aug[[i, p]] = aug[[p, i]]

        aug[i] /= aug[i, i]

        for j in range(n):
            if j != i:
                aug[j] -= aug[j, i] * aug[i]

    return aug[:, n:]
# =========================================================================================
    # A = np.array(A, dtype=float)
    # try:
    #     return np.linalg.inv(A)
    #     # return np.linalg.solve(A, np.eye(len(A)))        # AX=I
    # except np.linalg.LinAlgError:
    #     return None