import math
import numpy as np
def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    #  Clip probabilities
    y_pred = np.clip(y_pred, eps, 1-eps)

    # Calculate the loss for each sample
    losses = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    return losses.tolist()