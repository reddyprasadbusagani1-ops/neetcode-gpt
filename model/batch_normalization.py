
import numpy as np

class Solution:
    def batch_norm(self, x, gamma, beta, running_mean, running_var,
                   momentum=0.1, eps=1e-5, training=True):

        x = np.array(x, dtype=float)
        gamma = np.array(gamma, dtype=float)
        beta = np.array(beta, dtype=float)
        running_mean = np.array(running_mean, dtype=float)
        running_var = np.array(running_var, dtype=float)

        if training:
            # Calculate batch mean and variance
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)

            # Update running statistics
            running_mean = (
                (1 - momentum) * running_mean
                + momentum * batch_mean
            )

            running_var = (
                (1 - momentum) * running_var
                + momentum * batch_var
            )

            mean = batch_mean
            var = batch_var

        else:
            # Use running statistics during inference
            mean = running_mean
            var = running_var

        # Normalize
        x_norm = (x - mean) / np.sqrt(var + eps)

        # Apply gamma and beta
        output = gamma * x_norm + beta

        return (
            np.round(output, 4).tolist(),
            np.round(running_mean, 4).tolist(),
            np.round(running_var, 4).tolist()
        )
