import numpy as np

def softmax_loss(X, y, reg, cache, layers):
    """
    add function, inputs/outputs here
    """
    num_train = X.shape[0]
    scores = cache[-1]["Z"]

    scores = scores - np.max(scores, axis=1, keepdims=True) # prevent overflow

    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)

    indices = (list(range(num_train)), y)

    data_loss = -np.sum(np.log(np.clip(p[indices], 1e-20, 1))) / num_train # clip probabilities to prevent log(0) -> infinite loss. Max is 1 (=100%)

    reg_loss = reg * sum(np.sum(layer["W"] ** 2) for layer in layers)

    loss = reg_loss + data_loss

    p[indices] -= 1 # for derivative calculation: dW = X(P - y_onehot)
    loss_dZ = p / num_train

    return loss, data_loss, reg_loss, loss_dZ
