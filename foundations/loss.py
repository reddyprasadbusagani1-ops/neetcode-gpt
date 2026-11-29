
import math

class Solution:
    def binary_cross_entropy(self, y_true, y_pred):
        epsilon = 1e-7
        n = len(y_true)
        loss = 0.0

        for y, p in zip(y_true, y_pred):
            p = max(epsilon, min(1 - epsilon, p))

            loss += (
                y * math.log(p)
                + (1 - y) * math.log(1 - p)
            )

        return round(-loss / n, 4)

    def categorical_cross_entropy(self, y_true, y_pred):
        epsilon = 1e-7
        n = len(y_true)
        loss = 0.0

        for true_row, pred_row in zip(y_true, y_pred):
            for y, p in zip(true_row, pred_row):
                p = max(epsilon, min(1 - epsilon, p))
                loss += y * math.log(p)

        return round(-loss / n, 4)

    def cross_entropy_loss(self, y_true, y_pred):
        if isinstance(y_true[0], (int, float)):
            return self.binary_cross_entropy(y_true, y_pred)

        return self.categorical_cross_entropy(y_true, y_pred)
