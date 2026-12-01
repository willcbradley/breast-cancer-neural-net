import numpy as np
import pandas as pd

df = pd.read_csv("../data/raw/wdbc.data", header=None)

# input matrix (569, 30)
X = df.iloc[:, 2:].to_numpy()

# label matrix (569,)
y = df.iloc[:, 1].to_numpy()

def load_data():
    return X, y
