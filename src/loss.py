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

    data_loss = -np.sum(np.log(p[indices])) / num_train

    reg_loss = reg * sum(np.sum(layer["W"] ** 2) for layer in layers)

    loss = reg_loss + data_loss

    p[indices] -= 1 # for derivative calculation: dW = X(P - y_onehot)
    loss_dW = X.T @ p + 2 * reg * layers[-1]["W"]

    return loss, loss_dW

def test():
    print(f"type(X): ", type(X))
    print(f"type(y): ", type(y))
