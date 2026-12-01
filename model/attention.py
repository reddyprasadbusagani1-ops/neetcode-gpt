import torch
import torch.nn as nn
from torchtyping import TensorType

class SingleHeadAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)

        # Key, Query and Value linear projections
        self.key = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.query = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value = nn.Linear(embedding_dim, attention_dim, bias=False)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:

        # 1. Calculate Key, Query and Value
        K = self.key(embedded)
        Q = self.query(embedded)
        V = self.value(embedded)

        # 2. Calculate attention scores
        scores = (Q @ K.transpose(-2, -1)) / (K.shape[-1] ** 0.5)

        # 3. Apply causal mask
        seq_len = embedded.shape[1]

        mask = torch.tril(
            torch.ones(seq_len, seq_len, device=embedded.device)
        )

        scores = scores.masked_fill(mask == 0, float('-inf'))

        # 4. Apply softmax
        scores = torch.softmax(scores, dim=2)

        # 5. Calculate final attention output
        output = scores @ V

        # Round to 4 decimal places
        return torch.round(output * 10000) / 10000