import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_positional_encoding(
        self, seq_len: int, d_model: int
    ) -> NDArray[np.float64]:

        # Create position indices
        positions = np.arange(seq_len)[:, np.newaxis]

        # Create dimension indices
        dimensions = np.arange(0, d_model, 2)

        # Calculate angle frequencies
        angles = positions / (10000 ** (dimensions / d_model))

        # Create positional encoding matrix
        pe = np.zeros((seq_len, d_model))

        # Apply sine to even columns
        pe[:, 0::2] = np.sin(angles)

        # Apply cosine to odd columns
        pe[:, 1::2] = np.cos(angles)

        # Round to 5 decimal places
        return np.round(pe, 5)