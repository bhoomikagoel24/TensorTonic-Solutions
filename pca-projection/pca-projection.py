import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    X = np.array(X, dtype=float)

    # 1. Center the data
    X_centered = X - np.mean(X, axis=0)

    # 2. Calculate covariance matrix
    C = np.cov(X_centered, rowvar=False)

    # 3. Find eigenvalues and eigenvectors
    values, vectors = np.linalg.eigh(C)

    # 4. Sort eigenvectors in descending order
    idx = np.argsort(values)[::-1]
    W = vectors[:, idx[:k]]

    # 5. Project data
    result = X_centered @ W

    return result.tolist()