import numpy as np

def add_layer(layers, n_in, n_out):
    return {"W": np.random.normal(0, 1, (n_in, n_out)), "b": np.zeros(1, n_out)}
