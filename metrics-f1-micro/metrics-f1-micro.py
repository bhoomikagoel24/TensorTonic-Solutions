def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    tp = 0
    fp = 0
    fn = 0

    for actual, predicted in zip(y_true, y_pred):
        if actual == predicted:
            tp += 1
        else:
            fp += 1
            fn += 1
    # Every incorrect prediction: Adds one false positive and Adds one false negative.
    return float(2 * tp / (2 * tp + fp + fn))