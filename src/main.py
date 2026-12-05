import numpy as np
from data import *
from model import NeuralNet
from train import train

def main():

    X, y = load_data()

    layer_sizes = [30, 16, 8, 2]
    epochs = 1000
    learning_rate = 5e-3
    reg = 1e-3

    model = NeuralNet(layer_sizes) 

    train(model, X, y, epochs, learning_rate, reg)

if __name__ == "__main__":
    main()
