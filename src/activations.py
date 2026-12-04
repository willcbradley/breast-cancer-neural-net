import numpy as np

def relu(Z):
    return max(0, Z)

def relu_derivative(Z):
    return Z > 0
