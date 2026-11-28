import numpy as np

class Solution:
    def forward(self, x, weights, biases):
        x = np.array(x, dtype=float)

        for i in range(len(weights)):
            W = np.array(weights[i], dtype=float)
            b = np.array(biases[i], dtype=float)

            x = np.dot(x, W) + b

            if i < len(weights) - 1:
                x = np.maximum(0, x)

        return np.round(x, 5)