import torch
import torch.nn as nn

class Solution:

    def detect_dead_neurons(self, model, x):
        dead_fractions = []

        def hook_fn(module, inputs, output):
            # Flatten batch dimensions, keeping neurons as the last dimension
            output = output.reshape(-1, output.shape[-1])

            # A neuron is dead if its output is zero for every sample
            dead = (output == 0).all(dim=0)

            fraction = dead.float().mean().item()
            dead_fractions.append(round(fraction, 4))

        hooks = []

        # Register hooks only on ReLU layers
        for layer in model.modules():
            if isinstance(layer, nn.ReLU):
                hooks.append(layer.register_forward_hook(hook_fn))

        # Forward pass
        with torch.no_grad():
            model(x)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        return dead_fractions

    def suggest_fix(self, dead_fractions):

        if not dead_fractions:
            return "healthy"

        # 1. Severe dead neurons
        if any(f > 0.5 for f in dead_fractions):
            return "use_leaky_relu"

        # 2. First layer has significant dead neurons
        if dead_fractions[0] > 0.3:
            return "reinitialize"

        # 3. Dead fractions strictly increase with depth
        if (
            len(dead_fractions) > 1
            and all(
                dead_fractions[i] < dead_fractions[i + 1]
                for i in range(len(dead_fractions) - 1)
            )
            and dead_fractions[-1] > 0.1
        ):
            return "reduce_learning_rate"

        # 4. Minor dead neurons are normal
        if max(dead_fractions) < 0.1:
            return "healthy"

        return "healthy"