import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:

        # Step 1: Combine positive and negative sentences
        sentences = positive + negative

        # Step 2: Build vocabulary and sort alphabetically
        words = sorted(set(word for sentence in sentences for word in sentence.split()))

        # Step 3: Assign unique IDs starting from 1
        word_to_id = {word: i + 1 for i, word in enumerate(words)}

        # Step 4: Convert sentences into tensors
        tensors = [
            torch.tensor([word_to_id[word] for word in sentence.split()])
            for sentence in sentences
        ]

        # Step 5: Pad shorter sentences with zeros
        result = nn.utils.rnn.pad_sequence(
            tensors,
            batch_first=True,
            padding_value=0
        )

        return result