import numpy as np
from data import *
from model import NeuralNet
from train import train
from crossval import *
from tune import tune

def main():

    # TODO: import np.random.default_rng as a seed - needs to be stored in a var and passed into functions somewhere (?)

    # static (at least for now)
    layer_sizes = [30, 16, 8, 2]
    test_size = 0.2
    num_folds = 10


    # hyperparams for tuning
    hyperparam_values = [
            [10, 50, 100, 500, 1000], # epochs [0]
            [1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4], # learning_rate [1]
            [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1], # reg [2]
            [5, 8, 10, 16, 20], # batch_size [3]
    ]

    # process data
    X, y = load_data()
    X_train, X_test, y_train, y_test = test_train_split(X, y, test_size)
    X_train, X_test = standardise_data(X_train, X_test)
    X_folds, y_folds = make_folds(X_train, y_train, num_folds)

    best_avg, best_config = tune(layer_sizes, X_folds, y_folds, hyperparam_values, 0) # pass initial best accuracy as zero

    print(f"Best average accuracy: " + str(best_avg * 100) + "%")
    print(f"Best config: {best_config[0]} epochs, learning rate {best_config[1]}, reg {best_config[2]}, batch size {best_config[3]}")

    cross_val_model = NeuralNet(layer_sizes)

    train(cross_val_model, X_train, y_train, *best_config)

    cache, data_loss, reg_loss, loss, loss_dZ = cross_val_model.forward(X_test, y_test, best_config[2])

    predictions = predict(cache[-1]["Z"])
    performance = float(evaluate(predictions, y_test))

    print(f"Accuracy on test data: {performance * 100}%")


if __name__ == "__main__":
    main()
