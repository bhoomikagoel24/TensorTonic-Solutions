import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """  Returns the area as a float.
    """
    # Write code here
    fpr = np.asarray(fpr)
    tpr = np.asarray(tpr)

    widths = np.diff(fpr)
    heights = (tpr[:-1] + tpr[1:])/2

    return float(np.sum(widths * heights))