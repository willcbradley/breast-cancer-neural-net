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
            Z = A @ layer["W"] + layer["b"]
            A_next = relu(Z)
            cache.append({"A_prev": A, "Z":  Z, "A":  A_next})
            A = A_next

        loss, loss_dW = softmax_loss(X, y, reg, cache, self.layers)

        return cache, loss, loss_dW


    def backward(self, loss_dW, cache):

        grads = []
        incoming = loss_dW

        for i in reversed(range(len(self.layers))):
            dZ = incoming * (incoming > 0)
            print(f"cache[i]['A_prev'].T.shape: ", cache[i]["A_prev"].T.shape)
            print(f"dZ.shape: ", dZ.shape)
            dW = cache[i]["A_prev"].T @ dZ
            db = np.sum(dZ, axis=0, keepdims=True)
            dX = dZ @ self.layers[i]["W"].T
            grads.append({"dZ": dZ, "dW": dW, "db": db, "dX": dX})
            incoming = dX

        grads.reverse() # to align with layers during param updates

        return grads
