import numpy as np
from data import *
from train import *
from model import *
from eval import *

def cross_validate(layer_sizes, X_folds, y_folds, epochs, learning_rate, reg, batch_size):

    accuracy = [] 

    for i in range(len(X_folds)):

        model = NeuralNet(layer_sizes)

        X_train_folds, y_train_folds = X_folds[:i] + X_folds[i+1:], y_folds[:i] + y_folds[i+1:]
        X_val, y_val = X_folds[i], y_folds[i]

        # remove extra nesting in train folds so data can be passed into train() without causing issues
        X_train = np.vstack(X_train_folds)
        y_train = np.concatenate(y_train_folds, axis=0).reshape(-1)

        # standardise training folds within crossval to avoid leakage of val fold into test standardisation
        X_mean = np.mean(X_train, axis=0)
        X_std = np.std(X_train, axis=0)
        X_std[X_std == 0] = 1 # prevent dividing by zero
        X_train = (X_train - X_mean) / X_std
        X_val = (X_val - X_mean) / X_std # standardise validation fold the same way

        train(model, X_train, y_train, epochs, learning_rate, reg, batch_size)

        cache, data_loss, reg_loss, loss, loss_dZ = model.forward(X_val, y_val, reg)

        predictions = predict(cache[-1]["Z"])
        performance = float(evaluate(predictions, y_val))
        accuracy.append(performance)

        avg_accuracy = sum(accuracy) / len(accuracy)

    return accuracy, avg_accuracy
