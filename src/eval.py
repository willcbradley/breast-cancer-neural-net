import numpy as np

def predict(logits):
    return np.argmax(logits, axis=1) # model prediction = output neuron w/ highest value

def evaluate(predictions, y):
    return np.mean(predictions == y)

    

    
