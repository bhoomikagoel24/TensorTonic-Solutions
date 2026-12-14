import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Step 1: Convert input into NumPy arrays
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    # Step 2: Get number of samples and features
    N, D = X.shape

    # Step 3: Initialize weights and bias
    w = np.zeros(D)
    b = 0.0

    # Step 4: Training loop
    for _ in range(steps):

        # Forward propagation
        z = X @ w + b
        p = _sigmoid(z)

        # Calculate gradients
        dw = (X.T @ (p - y)) / N
        db = np.sum(p - y) / N

        # Update weights and bias
        w -= lr * dw
        b -= lr * db

    # Step 5: Return trained parameters
    return w, float(b)