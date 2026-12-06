import numpy as np
from data import *
from model import NeuralNet
from train import train

def main():

    np.random.default_rng(69) # reproducible for cross val :)

    # process data
    X, y = load_data()
    X_train, X_test, y_train, y_test = test_train_split(X, y, 0.2) # 20% test, 80% train
    X_train, X_test = standardise_data(X_train, X_test)

    # hyperparameters
    layer_sizes = [30, 16, 8, 2]
    epochs = 1000
    learning_rate = 5e-3
    reg = 1e-3

    model = NeuralNet(layer_sizes) 

    train(model, X_train, y_train, epochs, learning_rate, reg)

if __name__ == "__main__":
    main()
