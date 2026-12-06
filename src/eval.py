import numpy as np

def get_logits(cache):
    return cache[-1]["Z"]

def predict(logits):
    return np.argmax(logits, axis=1) # model prediction = output neuron w/ highest value

def eval(predictions, y):
    return np.mean(predictions == y)

    

    
