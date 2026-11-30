import numpy as np
def softmax_derivative(x: list[float]) -> list[list[float]]:
    """
    Compute the Jacobian matrix of the softmax function.
    
    Args:
        x: Input vector of real numbers
        
    Returns:
        Jacobian matrix J where J[i][j] = d(softmax_i)/d(x_j)
    """
    # Your code here
    x = np.asarray(x, dtype=np.float32)
    x = x - np.max(x)
    exp = np.exp(x)
    sum_exp = np.sum(exp)
    softmax = exp / sum_exp 
    J =np.eye(len(x))
    for i in range(len(x)):
        J[i, :] = -softmax[i] * softmax[np.arange(0, len(x))]
        J[i, i] = softmax[i] * (1.0-softmax[i])


    return J