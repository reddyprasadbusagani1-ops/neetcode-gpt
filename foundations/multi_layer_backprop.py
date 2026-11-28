import numpy as np

class Solution:
    def forward_and_backward(self, x, W1, b1, W2, b2, y_true):
        x = np.array(x, dtype=float)
        W1 = np.array(W1, dtype=float)
        b1 = np.array(b1, dtype=float)
        W2 = np.array(W2, dtype=float)
        b2 = np.array(b2, dtype=float)
        y_true = np.array(y_true, dtype=float)

        z1 = np.dot(W1, x) + b1
        a1 = np.maximum(0, z1)
        z2 = np.dot(W2, a1) + b2

        loss = np.mean((z2 - y_true) ** 2)

        dz2 = 2 * (z2 - y_true) / len(y_true)
        dW2 = np.outer(dz2, a1)
        db2 = dz2

        da1 = np.dot(W2.T, dz2)
        dz1 = da1 * (z1 > 0)

        dW1 = np.outer(dz1, x)
        db1 = dz1

        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(dW1, 4).tolist(),
            'db1': np.round(db1, 4).tolist(),
            'dW2': np.round(dW2, 4).tolist(),
            'db2': np.round(db2, 4).tolist()
        }