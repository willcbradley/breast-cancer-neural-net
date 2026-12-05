import numpy as np
from optimiser import update_params
from model import NeuralNet

def train(model, X, y, epochs, learning_rate):

    for epoch in range(epochs):

        cache, data_loss, reg_loss, loss, loss_dZ = model.forward(X, y, 0.0003) # arbitrary reg constant; ?hyperparam sweep in future implementation

        grads = model.backward(loss_dZ, cache)

        update_params(model.layers, grads, learning_rate)

        # print(f"loss: {loss}")
        print(f"data_loss: ", data_loss)
        print(f"reg_loss: ", reg_loss)
