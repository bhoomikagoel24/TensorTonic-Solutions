import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=float)

    # y_pred = np.clip(y_pred, 1e-7, 1.0)
    correct_probs = y_pred[np.arange(len(y_true)), y_true]
    loss = -np.log(correct_probs)

    return float(np.mean(loss))