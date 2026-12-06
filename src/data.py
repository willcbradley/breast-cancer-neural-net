import numpy as np
import pandas as pd


def load_data():

    df = pd.read_csv("../data/wdbc.data", header=None)

    # input matrix (569, 30)
    X = df.iloc[:, 2:].to_numpy()


    # label matrix (569,)
    y = df.iloc[:, 1].to_numpy()

    # convert labels to integers for use in calculation
    label_map = {
        "B": 0, # Benign
        "M": 1, # Malignant
    }

    y = np.array([label_map[label] for label in y])

    return X, y


def test_train_split(X, y, test_size):

    benign = np.where(y == 0)[0] # where returns tuple w/ one array, hence pull index zero
    malignant = np.where(y == 1)[0]

    # mix up datapoints within each class
    np.random.shuffle(benign)
    np.random.shuffle(malignant)

    n_test_benign = int(len(benign) * test_size)
    n_test_malignant = int(len(malignant) * test_size)

    test_indices = np.concatenate([
            benign[:n_test_benign],
            malignant[:n_test_malignant]
    ])

    train_indices = np.concatenate([
            benign[n_test_benign:],
            malignant[n_test_malignant:]
    ])

    # mix up classes in train/test data (concat will just join)
    np.random.shuffle(test_indices)
    np.random.shuffle(train_indices)

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test

def standardise_data(X_train, X_test):

    # standardise values to prevent different feature scales from warping the model
    # standardise AFTER split to avoid leakage of test means into processing of training data
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0)

    X_std[X_std == 0] = 1 # prevent dividing by zero

    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std

    return X_train, X_test

def make_folds(X_train, y_train, num_folds=10):
    X_folds = np.array_split(X_train, num_folds)
    y_folds = np.array_split(y_train, num_folds)
    return X_folds, y_folds
