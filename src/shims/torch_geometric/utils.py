"""Minimal pure-PyTorch shim for `torch_geometric.utils` functions used by official HyperSED (AAAI'25)."""
from __future__ import annotations

import torch


def add_self_loops(edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None, fill_value: float = 1.0, num_nodes: int | None = None):
    n = int(num_nodes) if num_nodes is not None else (int(edge_index.max().item()) + 1 if edge_index.numel() > 0 else 0)
    loop_idx = torch.arange(0, n, dtype=edge_index.dtype, device=edge_index.device).unsqueeze(0).repeat(2, 1)
    out_idx = torch.cat([edge_index, loop_idx], dim=1)
    if edge_weight is not None:
        loop_w = torch.full((n,), float(fill_value), dtype=edge_weight.dtype, device=edge_weight.device)
        return out_idx, torch.cat([edge_weight, loop_w], dim=0)
    return out_idx, None


def dropout_edge(edge_index: torch.Tensor, p: float = 0.5, force_undirected: bool = False, training: bool = True):
    if not training or p <= 0.0 or edge_index.numel() == 0:
        mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=edge_index.device)
        return edge_index, mask
    mask = torch.rand(edge_index.size(1), device=edge_index.device) >= p
    return edge_index[:, mask], mask


def negative_sampling(edge_index: torch.Tensor, num_nodes: int | None = None, num_neg_samples: int | None = None):
    n = int(num_nodes) if num_nodes is not None else (int(edge_index.max().item()) + 1 if edge_index.numel() > 0 else 1)
    m = int(num_neg_samples) if num_neg_samples is not None else max(1, edge_index.size(1))
    src = torch.randint(0, max(1, n), (m,), dtype=torch.long, device=edge_index.device)
    dst = torch.randint(0, max(1, n), (m,), dtype=torch.long, device=edge_index.device)
    return torch.stack([src, dst], dim=0)


def from_networkx(G):
    raise NotImplementedError("from_networkx not required for in-memory block execution")
