import torch
import torch.nn as nn
import torch.nn.functional as F

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            torch.manual_seed(epoch)

            max_start = len(data) - context_length - 1

            starts = torch.randint(0, max_start + 1, (batch_size,))

            X = torch.stack([
                data[start:start + context_length]
                for start in starts
            ])

            Y = torch.stack([
                data[start + 1:start + context_length + 1]
                for start in starts
            ])

            optimizer.zero_grad()

            logits = model(X)

            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                Y.reshape(-1)
            )

            loss.backward()
            optimizer.step()

        return round(loss.item(), 4)