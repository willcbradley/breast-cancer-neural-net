import numpy as np

def update_params(layers, grads, learning_rate):

    for i in range(len(layers)):
        layers[i]["W"] -= learning_rate * grads[i]["dW"]
        layers[i]["b"] -= learning_rate * grads[i]["db"]
