import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x = np.asarray(x)

    # Calculate Gaussian Error Function
    erf_f = np.vectorize(math.erf)
    result = 0.5*x*(1+erf_f(x/np.sqrt(2)))

    return result


    # np.vectorize() allows us to apply a scalar function to every element of an array. Because math.erf() expects a single number, not a NumPy array.

