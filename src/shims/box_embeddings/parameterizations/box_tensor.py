import torch


class BoxTensor:
    """Exact PyTorch 2.x-compatible BoxTensor matching box-embeddings==0.1.0 API."""

    def __init__(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            self.data = torch.stack([data[0], data[1]], dim=-2)
        else:
            self.data = data

    @property
    def z(self) -> torch.Tensor:
        return self.data[..., 0, :]

    @property
    def Z(self) -> torch.Tensor:
        return self.data[..., 1, :]

    def broadcast(self, target_shape):
        # target_shape omits the box (2) axis, e.g. (N, 1, D) -> (N, 1, 2, D)
        new_shape = list(target_shape[:-1]) + [2, target_shape[-1]]
        self.data = self.data.reshape(*new_shape)
        return self
