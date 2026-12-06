import numpy as np
from data import *
from model import NeuralNet
from train import train
from crossval import *

def main():

    # TODO: import np.random.default_rng as a seed - needs to be stored in a var and passed into functions somewhere (?)

    # process data
    X, y = load_data()
    print(f"y.shape: ", y.shape)
    X_train, X_test, y_train, y_test = test_train_split(X, y, 0.2) # 20% test, 80% train
    X_train, X_test = standardise_data(X_train, X_test)
    X_folds, y_folds = make_folds(X_train, y_train, 10)

    # hyperparameters
    layer_sizes = [30, 16, 8, 2]
    epochs = 1000
    learning_rate = 5e-3
    reg = 1e-3

    model = NeuralNet(layer_sizes) 

    accuracy, avg_accuracy = cross_validate(model, X_folds, y_folds, epochs, learning_rate, reg)

    print(f"Accuracies per fold: ", accuracy)
    print(f"Average accuracy: " + str((avg_accuracy * 100)) + "%")

if __name__ == "__main__":
    main()
