import numpy as np

def softmax_loss(X, y, reg, cache, layers):
    """
    add function, inputs/outputs here
    """
    num_train = X.shape(0)
    scores = cache[-1]["Z"]

    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)

    indices = (range(num_train), y)

    data_loss = -np.sum(np.log(p[indices]))
    data_loss /= num_train

    reg_loss = reg * np.sum(layer["W"] ** 2 for layer in layers)

    loss = reg_loss + data_loss

    p[indices] -= 1 # for derivative calculation: dW = X(P - y_onehot)
    loss_dw = X.T @ p + 2 * reg * np.sum(layer for layer in layers)

    return loss, loss_dw
