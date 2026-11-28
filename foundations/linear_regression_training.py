import numpy as np

class Solution:
    def __init__(self):
        self.learning_rate = 0.01

    def train_model(self, X, Y, num_iterations, initial_weights):
        X = np.array(X, dtype=float)
        Y = np.array(Y, dtype=float)
        weights = np.array(initial_weights, dtype=float)

        n = len(Y)

        for _ in range(num_iterations):
            predictions = np.dot(X, weights)
            errors = predictions - Y

            gradient = (2 / n) * np.dot(X.T, errors)

            weights = weights - self.learning_rate * gradient

        return np.round(weights, 5).tolist()