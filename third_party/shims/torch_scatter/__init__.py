"""torch_scatter 的最小纯 PyTorch 替身（HyperSED 仅用到 scatter_sum / scatter_softmax 的一维/首维形式）.

torch_scatter 在 macOS/MPS 上无官方二进制轮子；该替身数值语义与原库一致。
"""
import torch


def _broadcast(index, src, dim):
    if dim < 0:
        dim = src.dim() + dim
    if index.dim() == 1:
        for _ in range(0, dim):
            index = index.unsqueeze(0)
    for _ in range(index.dim(), src.dim()):
        index = index.unsqueeze(-1)
    return index.expand_as(src)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    index = _broadcast(index, src, dim)
    if out is None:
        size = list(src.size())
        d = dim if dim >= 0 else src.dim() + dim
        size[d] = dim_size if dim_size is not None else (int(index.max()) + 1 if index.numel() > 0 else 0)
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
    return out.scatter_add_(dim, index, src)


def scatter_max(src, index, dim=-1, dim_size=None):
    index_b = _broadcast(index, src, dim)
    d = dim if dim >= 0 else src.dim() + dim
    size = list(src.size())
    size[d] = dim_size if dim_size is not None else int(index_b.max()) + 1
    out = torch.full(size, float("-inf"), dtype=src.dtype, device=src.device)
    out = out.scatter_reduce(d, index_b, src, reduce="amax", include_self=True)
    return out


def scatter_softmax(src, index, dim=-1, dim_size=None):
    d = dim if dim >= 0 else src.dim() + dim
    index_b = _broadcast(index, src, d)
    mx = scatter_max(src, index, dim=d, dim_size=dim_size)
    z = (src - mx.gather(d, index_b)).exp()
    s = scatter_sum(z, index, dim=d, dim_size=dim_size)
    return z / (s.gather(d, index_b) + 1e-16)
