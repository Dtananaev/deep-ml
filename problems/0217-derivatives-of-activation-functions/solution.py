import numpy as np
def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
    result= {}
    result['sigmoid']= sigmoid(x)*(1.0 - sigmoid(x))
    result['tanh'] = 1.0 - np.tanh(x)**2
    result['relu'] = 1.0 if x>0 else 0
    return result
