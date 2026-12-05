import numpy as np
from optimiser import update_params
from model import NeuralNet

def train(model, X, y, epochs, learning_rate):

    for epoch in range(epochs):

        cache, loss, loss_dW = model.forward(X, y, 0.5) # reg = 0.5 (arbitrarily; ?hyperparam sweep in future implementation)

        grads = model.backward(loss_dW, cache)

        update_params(model.layers, grads, learning_rate)

        print(f"loss: {loss}")
