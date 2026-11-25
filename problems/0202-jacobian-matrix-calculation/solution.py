import numpy as np

def jacobian_matrix(f, x: list[float], h: float = 1e-5) -> list[list[float]]:
    """
    Compute the Jacobian matrix using numerical differentiation.
    
    Args:
        f: Function that takes a list and returns a list
        x: Point at which to evaluate the Jacobian
        h: Step size for finite differences
    
    Returns:
        Jacobian matrix as list of lists
    """
    x = np.asarray(x, dtype=np.float64)
    fx = f(x)
    m = len(x)
    n = len(fx)

    J = np.zeros((n, m), dtype=np.float64)
    for i in range(m):
        zeros = np.zeros(m)
        zeros[i] = h
        x_h = x + zeros
        f_h = np.asarray(f(x_h))
        J[:, i] = (f_h - fx) / h

    return J




