import math

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    x = np.asarray(x)
    l = 1.0507
    a = 1.6733
    rr = np.where(x>0, l*x, l*a*(np.exp(x)-1))

    return rr.tolist()