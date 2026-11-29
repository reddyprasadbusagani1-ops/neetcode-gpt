
import numpy as np

class Solution:
    def forward(self, x, gamma, beta):
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)

        epsilon = 1e-5

        # Calculate mean
        mean = np.mean(x)

        # Calculate variance
        variance = np.mean((x - mean) ** 2)

        # Normalize input
        x_norm = (x - mean) / np.sqrt(variance + epsilon)

        # Apply scale and shift
        output = gamma * x_norm + beta

        return np.round(output, 5)
