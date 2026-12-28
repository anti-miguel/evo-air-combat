"""One actor and critic format for all six aircraft."""

import torch
from torch import nn

BINS = (
    [-1.0, -0.4, -0.1, 0.0, 0.15, 0.35, 0.6, 1.0],
    [-1.0, -0.5, -0.2, -0.07, 0.0, 0.07, 0.2, 0.5, 1.0],
    [-1.0, -0.4, -0.12, 0.0, 0.12, 0.4, 1.0],
    [-1.0, 0.0, 0.5, 1.0],
    [0.0, 1.0],
)
SIZES = tuple(map(len, BINS))
WIDTH = 67


def mlp(width, hidden, output):
    layers = []
    for size in hidden:
        layers.extend((nn.Linear(width, size), nn.SiLU()))
        width = size
    return nn.Sequential(*layers, nn.Linear(width, output))


class Pilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = mlp(WIDTH, (256, 256), sum(SIZES))
        self.v = mlp(WIDTH, (512, 512, 256), 1)
        self.register_buffer("mu", torch.zeros(WIDTH))
        self.register_buffer("sd", torch.ones(WIDTH))
        self.register_buffer(
            "bins",
            nn.utils.rnn.pad_sequence([torch.tensor(b) for b in BINS], batch_first=True),
            persistent=False,
        )

    def norm(self, o):
        return ((o - self.mu) / self.sd).clamp(-8, 8)

    def logits(self, o):
        return [torch.log_softmax(x, -1) for x in self.pi(self.norm(o)).split(SIZES, -1)]

    def value(self, o):
        return self.v(self.norm(o))[..., 0]

    def controls(self, indices):
        return torch.stack([b[i] for b, i in zip(self.bins, indices.unbind(-1), strict=True)], -1)

    def forward(self, o):
        indices = torch.stack([x.argmax(-1) for x in self.logits(o)], -1)
        return self.controls(indices)

    def sample(self, o):
        logs = self.logits(o)
        actions = torch.stack(
            [
                (x - torch.log(-torch.log(torch.rand_like(x).clamp(1e-9, 1 - 1e-7)))).argmax(-1)
                for x in logs
            ],
            -1,
        )
        return actions, log_probability(logs, actions)


def log_probability(logs, actions):
    return sum(
        x.gather(-1, i[..., None]).squeeze(-1)
        for x, i in zip(logs, actions.unbind(-1), strict=True)
    )
