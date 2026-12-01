from typing import List, Dict

class Solution:
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        result = []

        for number in numbers:
            text = str(number)
            tokens = []
            i = 0

            while i < len(text):
                match = None

                for j in range(len(text), i, -1):
                    candidate = text[i:j]
                    if candidate in vocab:
                        match = candidate
                        break

                if match is None:
                    tokens.append(text[i])
                    i += 1
                else:
                    tokens.append(match)
                    i += len(match)

            result.append(tokens)

        return result

    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        count = 0
        i = 0

        while i < len(text):
            match = None

            for j in range(len(text), i, -1):
                candidate = text[i:j]
                if candidate in vocab:
                    match = candidate
                    break

            if match is None:
                i += 1
            else:
                count += 1
                i += len(match)

        return count

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        words = len(text.split())

        if words == 0:
            return 0.0

        total_tokens = self.count_tokens(text, vocab)

        return round(total_tokens / words, 4)