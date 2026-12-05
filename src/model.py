import numpy as np
from activations import *
from loss import *
from layers import *

class NeuralNet:

    def __init__(self, layer_sizes):
        self.layers = init_layers(layer_sizes)

    def forward(self, X, y, reg):

        """
        outline function + inputs/outputs
        """
        
        A = X
        cache = []

        for layer in self.layers:
            print(f"A.shape: ", A.shape)
            print(f"layer['W'].shape: ", layer["W"].shape)
            Z = A @ layer["W"] + layer["b"]
            A_next = relu(Z)
            cache.append({"A_prev": A, "Z":  Z, "A":  A_next})
            A = A_next

        loss, loss_dW = softmax_loss(X, y, reg, cache, self.layers)

        return cache, loss, loss_dW


    def backward(self, loss_dW):

        grads = []
        incoming = loss_dW

        for layer in reversed(self.layers):
            dZ = incoming * (incoming > 0)
            dW = layer["X"].T @ dZ
            db = np.sum(dZ, axis=0, keepdims=True)
            dX = dZ @ layer["W"].T
            grads.append({"dZ": dZ, "dW": dW, "db": db, "dX": dX})
            incoming = dX

        grads.reverse() # to align with layers during param updates

        return grads
