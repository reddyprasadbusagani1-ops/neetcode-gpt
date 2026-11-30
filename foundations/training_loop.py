import numpy as np

class Solution:
    def train(self, X, y, epochs, lr):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        n_samples, n_features = X.shape

        w = np.zeros(n_features)
        b = 0.0

        for _ in range(epochs):
            # Forward pass
            y_pred = np.dot(X, w) + b

            # Calculate gradients
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update parameters
            w -= lr * dw
            b -= lr * db

        return (
            np.round(w, 5).tolist(),
            round(float(b), 5)
        )