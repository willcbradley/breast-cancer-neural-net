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

        for i, layer in enumerate(self.layers):
            Z = A @ layer["W"] + layer["b"]
            A_next = Z if i == len(self.layers) - 1 else relu(Z) # softmax replaces relu in final layer
            cache.append({"A_prev": A, "Z":  Z, "A":  A_next})
            A = A_next

        loss, data_loss, reg_loss, loss_dZ = softmax_loss(X, y, reg, cache, self.layers)

        return cache, data_loss, reg_loss, loss, loss_dZ


    def backward(self, loss_dZ, cache, reg):

        grads = []
        incoming = loss_dZ

        for i in reversed(range(len(self.layers))):

            if i != len(self.layers) - 1:
                dZ = incoming * relu_derivative(cache[i]["Z"])
            else:
                dZ = incoming # no relu on final layer

            dW = cache[i]["A_prev"].T @ dZ
            dW += 2 * reg * self.layers[i]["W"]
            db = np.sum(dZ, axis=0, keepdims=True)
            dX = dZ @ self.layers[i]["W"].T
            grads.append({"dZ": dZ, "dW": dW, "db": db, "dX": dX})
            incoming = dX

        grads.reverse() # to align with layers during param updates

        return grads
