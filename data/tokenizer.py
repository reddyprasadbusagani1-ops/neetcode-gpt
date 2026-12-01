from typing import List
from collections import Counter


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        tokens = list(corpus)
        merges = []

        for _ in range(num_merges):
            pairs = Counter(
                (tokens[i], tokens[i + 1])
                for i in range(len(tokens) - 1)
            )

            if not pairs:
                break

            best_pair = min(
                pairs,
                key=lambda pair: (-pairs[pair], pair)
            )

            merges.append(list(best_pair))

            merged_tokens = []
            i = 0

            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    merged_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    merged_tokens.append(tokens[i])
                    i += 1

            tokens = merged_tokens

        return merges