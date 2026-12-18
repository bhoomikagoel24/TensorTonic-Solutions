import numpy as np
from collections import Counter
import math
def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    if not y:
        return 0.0

    counts = Counter(y)
    entropy = 0.0
    for count in counts.values():
        p = count / len(y)
        entropy-=p*math.log2(p)
    return float(entropy)
    