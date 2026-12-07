import numpy as np
from optimiser import update_params
from model import NeuralNet

def train(model, X, y, epochs, learning_rate, reg, i, batch_size):

    X_batches = [X[i:i+batch_size, :] for i in range(0, X.shape[0], batch_size)]
    y_batches = [y[i:i+batch_size] for i in range(0, y.shape[0], batch_size)] # array is one-dimensional, so no column coords provided
    
    for epoch in range(epochs):

        for j, batch in enumerate(X_batches):

            cache, data_loss, reg_loss, loss, loss_dZ = model.forward(batch, y_batches[j], reg)

            grads = model.backward(loss_dZ, cache, reg)

            update_params(model.layers, grads, learning_rate)
            
            # if (epoch + 1) % max(1, epochs // 10) == 0: # avoid flooding the terminal w/ billions of lines of print!

                # print(f"Num_Epochs: {epochs} | Learning_Rate: {learning_rate} | Reg_Constant: {reg} | Batch_Size: {batch_size} | Val_Fold: {i} | Epoch: {epoch} | Batch {j} | Loss: {loss:.5f} | Data: {data_loss:.5f} | Reg: {reg_loss:.5f} ")
