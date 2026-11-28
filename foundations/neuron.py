import numpy as np

class Solution:
    def forward(self, x, w, b, activation):
        # Calculate weighted sum + bias
        z = np.dot(x, w) + b

        # Apply activation function
        if activation == "sigmoid":
            output = 1 / (1 + np.exp(-z))

        elif activation == "relu":
            output = max(0, z)

        return round(float(output), 5)