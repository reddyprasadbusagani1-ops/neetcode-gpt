import numpy as np

class Solution:
    def backward(self, x, w, b, y_true):
        # Forward pass
        z = np.dot(x, w) + b
        y_pred = 1 / (1 + np.exp(-z))

        # Calculate error
        error = y_pred - y_true

        # Derivative of sigmoid
        sigmoid_derivative = y_pred * (1 - y_pred)

        # Gradient with respect to z
        delta = error * sigmoid_derivative

        # Gradients for weights and bias
        dL_dw = delta * np.array(x)
        dL_db = delta

        # Round to 5 decimal places
        dL_dw = np.round(dL_dw, 5)
        dL_db = round(float(dL_db), 5)

        return dL_dw, dL_db