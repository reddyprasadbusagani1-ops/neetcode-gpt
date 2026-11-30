import torch
import torch.nn as nn

class Solution:

    def compute_activation_stats(self, model, x):
        stats = []
        layers = []
        activations = {}
        hooks = []

        def hook_fn(module, inputs, output):
            activations[id(module)] = output.detach()

        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                layers.append(layer)
                hooks.append(layer.register_forward_hook(hook_fn))

        with torch.no_grad():
            model(x)

        for layer in layers:
            output = activations[id(layer)]
            output = output.reshape(-1, output.shape[-1])

            stats.append({
                "mean": round(output.mean().item(), 4),
                "std": round(output.std().item(), 4),
                "dead_fraction": round(
                    (output <= 0).all(dim=0).float().mean().item(), 4
                )
            })

        for hook in hooks:
            hook.remove()

        return stats

    def compute_gradient_stats(self, model, x, y):
        stats = []
        model.zero_grad()

        prediction = model(x)
        loss = nn.MSELoss()(prediction, y)
        loss.backward()

        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                grad = layer.weight.grad

                stats.append({
                    "mean": round(grad.mean().item(), 4),
                    "std": round(grad.std().item(), 4),
                    "norm": round(torch.norm(grad).item(), 4)
                })

        return stats

    def diagnose(self, activation_stats, gradient_stats):

        if any(s["dead_fraction"] > 0.5 for s in activation_stats):
            return "dead_neurons"

        if any(g["norm"] > 1000 for g in gradient_stats):
            return "exploding_gradients"

        if gradient_stats and gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"

        if any(s["std"] < 0.1 for s in activation_stats):
            return "vanishing_gradients"

        if any(s["std"] > 10.0 for s in activation_stats):
            return "exploding_gradients"

        return "healthy"