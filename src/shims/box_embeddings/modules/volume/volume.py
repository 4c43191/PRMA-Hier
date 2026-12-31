import torch
import torch.nn as nn
import torch.nn.functional as F
from ...common.constant import EULER_GAMMA


class Volume(nn.Module):
    """Exact Gumbel/Softplus log-volume matching box-embeddings==0.1.0 (`Volume`)."""

    def __init__(self, volume_temperature: float = 0.1, intersection_temperature: float = 0.0001):
        super().__init__()
        self.volume_temperature = float(volume_temperature)
        self.intersection_temperature = float(intersection_temperature)

    def forward(self, box_tensor) -> torch.Tensor:
        side = F.softplus(
            box_tensor.Z - box_tensor.z - 2.0 * EULER_GAMMA * self.intersection_temperature,
            beta=1.0 / max(self.volume_temperature, 1e-6),
        )
        return torch.sum(torch.log(side.clamp_min(1e-12)), dim=-1)
