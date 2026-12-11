import torch.nn as nn

LAYERS = (784, 128, 64, 10)


class MLP(nn.Module):
    """784-128-64-10 fully connected network with ReLU."""
    def __init__(self, dims=LAYERS):
        super().__init__()
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        x = x.flatten(1)
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < len(self.fcs) - 1:
                x = x.relu()
        return x

    def activations(self, x):
        """Post-ReLU outputs of each hidden layer (for calibration)."""
        x = x.flatten(1)
        outs = []
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < len(self.fcs) - 1:
                x = x.relu()
                outs.append(x)
        return outs
