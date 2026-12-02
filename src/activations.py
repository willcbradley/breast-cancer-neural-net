import numpy as np

def relu(z):
    return max(0, z)

def relu_derivative(z):
    return z > 0
