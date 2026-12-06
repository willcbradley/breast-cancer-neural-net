import numpy as np
from optimiser import update_params
from model import NeuralNet

def train(model, X, y, epochs, learning_rate, reg, i):

    for epoch in range(epochs):

        cache, data_loss, reg_loss, loss, loss_dZ = model.forward(X, y, reg)

        grads = model.backward(loss_dZ, cache, reg)

        update_params(model.layers, grads, learning_rate)
        
        print(f"Epoch: {epoch} | Loss: {loss:.5f} | Data: {data_loss:.5f} | Reg: {reg_loss:.5f} | Val_Fold: {i}")
