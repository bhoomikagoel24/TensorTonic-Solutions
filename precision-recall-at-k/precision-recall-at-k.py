def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Take only top k recommendations as these first k user wants to be evaluated.
    top_k = recommended[:k]

    # Count relevant items in top k (FIND WHICH RECOMMENDATIONS ARE RELEVANT)
    # top_k =   [1,3,5] 
    # relevant= [1,2,3,4,5]
    hits = len(set(top_k) & set(relevant))   # hits=3
    # Calculate precision
    precision = hits / k
    # Calculate recall
    recall = hits / len(relevant)

    return [float(precision), float(recall)]
    