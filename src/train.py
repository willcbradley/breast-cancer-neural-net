import numpy as np
from activations import *
from loss import *

def forward_pass(X, y, layers, reg)

    """
    outline function + inputs/outputs
    """
    
    A = X
    cache = []

    for layer in layers:
        Z = A @ layer["W"] + layer["b"]
        A_next = relu(Z)
        cache.append({"A_prev": A, "Z":  Z, "A":  A_next})
        A = A_next

    loss, loss_dw = softmax_loss(X, y, reg, cache, layers)

    return cache, loss, loss_dw

def backward_pass():
    # todo: implement backprop
