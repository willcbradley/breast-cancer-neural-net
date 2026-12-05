import numpy as np
import pandas as pd

df = pd.read_csv("../data/wdbc.data", header=None)

# input matrix (569, 30)
X = df.iloc[:, 2:].to_numpy()

# standardise values to prevent different features scales from warping the model
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)

X_std[X_std == 0] = 1
X = (X - X_mean) / X_std

# label matrix (569,)
y = df.iloc[:, 1].to_numpy()

# convert labels to integers for loss function calculation down the line
label_map = {
    "B": 0, # Benign
    "M": 1, # Malignant
}

y = np.array([label_map[label] for label in y])

def load_data():
    return X, y

def test():
    print(f"type(X): ", type(X))
    print(f"type(y): ", type(y))
    print(f"X.shape: ", X.shape)
    print(f"y.shape: ", y.shape)
