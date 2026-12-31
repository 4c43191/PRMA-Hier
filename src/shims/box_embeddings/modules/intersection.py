import torch
import torch.nn as nn
from ..parameterizations.box_tensor import BoxTensor


class Intersection(nn.Module):
    """Exact Gumbel-box soft intersection matching box-embeddings==0.1.0 (`Intersection`)."""

    def __init__(self, intersection_temperature: float = 0.0001):
        super().__init__()
        self.intersection_temperature = float(intersection_temperature)

    def forward(self, left: BoxTensor, right: BoxTensor) -> BoxTensor:
        t = max(self.intersection_temperature, 1e-5)
        z1, Z1 = left.z, left.Z
        z2, Z2 = right.z, right.Z
        z_inter = t * torch.logaddexp(z1 / t, z2 / t)
        Z_inter = -t * torch.logaddexp(-Z1 / t, -Z2 / t)
        return BoxTensor(torch.stack([z_inter, Z_inter], dim=-2))
