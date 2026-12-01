import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)

        self.embedding = nn.Embedding(vocabulary_size, 16)
        self.linear = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: TensorType[int]) -> TensorType[float]:

        # Convert token IDs into embedding vectors
        x = self.embedding(x)

        # Average embeddings across the sequence dimension
        x = x.mean(dim=1)

        # Linear classification
        x = self.linear(x)

        # Convert output into probability
        x = self.sigmoid(x)

        # Round to 4 decimal places
        return torch.round(x * 10000) / 10000