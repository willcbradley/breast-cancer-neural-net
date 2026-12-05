import numpy as np

def init_layers(layer_sizes):
    """
    explain function, inputs/outputs
    """

    layers = []

    for i in range(len(layer_sizes) - 1):

        layers.append({"W": np.random.normal(0, np.sqrt(2 / layer_sizes[i]), (layer_sizes[i], layer_sizes[i+1])), "b": np.zeros((1, layer_sizes[i+1]))})

    return layers
