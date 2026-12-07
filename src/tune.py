import numpy as np
from crossval import *
from data import *
from train import *
from model  import *
from eval import *


def tune(layer_sizes, X_folds, y_folds, hyperparam_values, best_avg=0, best_config=None, current=None, depth=0):
    
    if current is None:
        current = []

    if depth == len(hyperparam_values):

        _, avg = cross_validate(layer_sizes, X_folds, y_folds, *current) # asterix unpacks current in order

        if avg > best_avg:
            best_avg = avg
            best_config = current.copy()

        print(f"\nConfig: ", current)
        print(f"Accuracies: ", _)
        print(f"Mean accuracy: ", avg)

        return best_avg, best_config

    for value in hyperparam_values[depth]:

        current.append(value)

        best_avg, best_config = tune(layer_sizes, X_folds, y_folds, hyperparam_values, best_avg, best_config, current, depth + 1)

        current.pop()

    return best_avg, best_config
