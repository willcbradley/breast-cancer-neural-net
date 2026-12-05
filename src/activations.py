import numpy as np

def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    return np.all(Z > 0)
