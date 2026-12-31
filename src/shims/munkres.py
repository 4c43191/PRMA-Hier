"""Pure-SciPy shim for `munkres.Munkres` used by HyperSED `eval_utils.py`."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


class Munkres:
    def compute(self, cost_matrix):
        arr = np.asarray(cost_matrix, dtype=np.float64)
        rows, cols = linear_sum_assignment(arr)
        return list(zip(rows.tolist(), cols.tolist()))
