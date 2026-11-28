import numpy as np

class Solution:
    def sigmoid(self, z):
        return np.round(1 / (1 + np.exp(-z)), 5)

    def relu(self, z):
        return np.maximum(0, z)