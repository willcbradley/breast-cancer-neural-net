import numpy as np
from data import *
from model import NeuralNet
from train import train

def main():

    X, y = load_data()

    layer_sizes = [30, 16, 18, 2]
    epochs = 1000
    learning_rate = 1e-7
    reg = 0.5

    model = NeuralNet(layer_sizes) 

    train(model, X, y, epochs, learning_rate)

if __name__ == "__main__":
    main()

