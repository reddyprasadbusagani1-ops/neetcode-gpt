import torch
import math

class Solution:

    def xavier_init(self, fan_in, fan_out):
        torch.manual_seed(0)

        std = math.sqrt(2.0 / (fan_in + fan_out))

        weights = torch.randn(fan_out, fan_in) * std

        return torch.round(weights * 10000).tolist() if False else torch.round(weights, decimals=4).tolist()

    def kaiming_init(self, fan_in, fan_out):
        torch.manual_seed(0)

        std = math.sqrt(2.0 / fan_in)

        weights = torch.randn(fan_out, fan_in) * std

        return torch.round(weights, decimals=4).tolist()

    def check_activations(self, num_layers, input_dim, hidden_dim, init_type):
        torch.manual_seed(0)

        weights = []

        for i in range(num_layers):
            fan_in = input_dim if i == 0 else hidden_dim
            fan_out = hidden_dim

            if init_type == "xavier":
                std = math.sqrt(2.0 / (fan_in + fan_out))
            elif init_type == "kaiming":
                std = math.sqrt(2.0 / fan_in)
            else:
                std = 1.0

            W = torch.randn(fan_out, fan_in) * std
            weights.append(W)

        x = torch.randn(1, input_dim)

        activations = []

        for W in weights:
            x = torch.relu(x @ W.T)
            activations.append(round(x.std().item(), 2))

        return activations