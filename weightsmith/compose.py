"""Composable multi-layer transformer builder and reusable primitives for weightsmith.tfm.

Eliminates manual subspace collisions, supports multi-layer pipelines, residual clearing/overwriting,
and provides verified multi-layer composed recipes:
  - global_max_val_model(V, L): 2 layers, out[i] = max(seq) for all i (works with ties & len 1..L)
  - span_model(V, L):           2 layers, 4 heads, 2 MLPs, out[i] = max(seq) - min(seq) (ties & len 1..L)
"""
from __future__ import annotations

import numpy as np

from .tfm import BIG, Layout, Net, _z


class Composer:
    """Declarative subspace allocator and multi-layer Net builder."""

    def __init__(self, V: int, L: int, causal: bool = False):
        self.V = V
        self.L = L
        self.causal = causal
        self._extras: list[tuple[str, int]] = []
        self._extra_names: set[str] = {"tok", "pos", "prev", "out"}
        self._lay: Layout | None = None
        self._layers: list[dict] = []

    def alloc(self, name: str, size: int) -> str:
        """Allocate a named extra subspace before adding layers."""
        if self._lay is not None:
            raise RuntimeError("Cannot allocate blocks after layout has been finalized; call alloc() before lay/add_layer().")
        if name in self._extra_names:
            raise ValueError(f"Block name {name!r} already exists in layout.")
        if size < 1:
            raise ValueError(f"Block size must be >= 1, got {size}.")
        self._extras.append((name, int(size)))
        self._extra_names.add(name)
        return name

    @property
    def extra(self) -> tuple[tuple[str, int], ...]:
        return tuple(self._extras)

    @property
    def lay(self) -> Layout:
        if self._lay is None:
            self._lay = Layout(self.V, self.L, self.extra)
        return self._lay

    def add_layer(self, heads: list, mlp=None) -> "Composer":
        """Append one transformer layer (list of head tuples + optional (W1, b1, W2) MLP)."""
        _ = self.lay  # lock layout
        ly: dict = {"heads": list(heads)}
        if mlp is not None:
            ly["mlp"] = mlp
        self._layers.append(ly)
        return self

    def build(self) -> Net:
        _ = self.lay
        return Net(self.V, self.L, self.causal, self._layers, self.extra)


def concat_mlps(*mlps):
    """Combine multiple independent (W1, b1, W2) MLPs in parallel inside a single layer."""
    W1 = np.concatenate([m[0] for m in mlps], axis=1)
    b1 = np.concatenate([m[1] for m in mlps], axis=0)
    W2 = np.concatenate([m[2] for m in mlps], axis=0)
    return W1, b1, W2


def clear_block_mlp(lay: Layout, block: str):
    """Subtract a non-negative residual block from itself (exact zeroing for safe reuse)."""
    size = lay.dims[block]
    W1 = np.zeros((lay.d, size))
    b1 = np.zeros(size)
    W2 = np.zeros((size, lay.d))
    for k in range(size):
        idx = lay.i(block, k)
        W1[idx, k] = 1.0
        W2[k, idx] = -1.0
    return W1, b1, W2


def compare_head(lay: Layout, cmp: str, dst: str = "frac", big: float = BIG):
    """Bidirectional head writing 1/(#{j : tok[j] <cmp> tok[i]} + 1) into `dst[0]`.

    cmp: ">" (strictly greater) or "<" (strictly smaller).
    Minimal non-zero weights: omits unused key entries (tok 0 for ">", tok V-1 for "<").
    """
    if cmp not in (">", "<"):
        raise ValueError(f"cmp must be '>' or '<', got {cmp!r}")
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    V = lay.V
    if cmp == ">":
        for a in range(V):
            for b in range(a + 1, V + 1):  # b = V is BOS
                Wq[lay.i("tok", a), lay.i("tok", b)] = big
        for b in range(1, V + 1):
            Wk[lay.i("tok", b), lay.i("tok", b)] = 1.0
    else:
        for a in range(V):
            for b in range(0, a):
                Wq[lay.i("tok", a), lay.i("tok", b)] = big
            Wq[lay.i("tok", a), lay.i("tok", V)] = big
        for b in range(0, V - 1):
            Wk[lay.i("tok", b), lay.i("tok", b)] = 1.0
        Wk[lay.i("tok", V), lay.i("tok", V)] = 1.0

    Wv[lay.i("tok", V), lay.i(dst, 0)] = 1.0
    Wo[lay.i(dst, 0), lay.i(dst, 0)] = 1.0
    return Wq, Wk, Wv, Wo


def threshold_flag_mlp(lay: Layout, frac_block: str, flag_block: str):
    """Single ReLU unit: writes 1.0 into `flag_block[0]` iff `frac_block[0] == 1.0` (else 0.0)."""
    W1 = np.zeros((lay.d, 1))
    b1 = np.array([-3.0])
    W2 = np.zeros((1, lay.d))
    W1[lay.i(frac_block, 0), 0] = 4.0
    W2[0, lay.i(flag_block, 0)] = 1.0
    return W1, b1, W2


def broadcast_flagged_tok_head(lay: Layout, flag_block: str, dst: str, big: float = BIG):
    """Every ordinary token attends uniformly to positions with peak `flag_block[0]` (== 1.0 vs <= 0.5) and copies `tok` into `dst`.

    Using `2 * big` on `flag_block` lets Layer 2 route directly from `frac = 1/(#cmp+1)` without needing an intermediate
    threshold MLP (since max/min positions have frac = 1.0 while BOS and all non-extremal tokens have frac <= 0.5,
    giving a score gap >= big = 30.0).
    When multiple positions tie for the extremum, they all hold the exact same token value, so uniform averaging
    produces the exact one-hot token vector with zero attenuation.
    """
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    f_idx = lay.i(flag_block, 0)
    for a in range(lay.V):
        Wq[lay.i("tok", a), f_idx] = 2.0 * big
    Wk[f_idx, f_idx] = 1.0
    for a in range(lay.V):
        Wv[lay.i("tok", a), lay.i("tok", a)] = 1.0
        Wo[lay.i("tok", a), lay.i(dst, a)] = 1.0
    return Wq, Wk, Wv, Wo


def pair_mlp(lay: Layout, src_a: str, src_b: str, dst: str, fn, domain_filter=None):
    """General 2-block AND-MLP: relu(src_a[a] + src_b[b] - 1) -> dst[fn(a, b)]."""
    V = lay.V
    pairs = [(a, b) for a in range(V) for b in range(V) if domain_filter is None or domain_filter(a, b)]
    n = len(pairs)
    W1 = np.zeros((lay.d, n))
    b1 = -np.ones(n)
    W2 = np.zeros((n, lay.d))
    for u, (a, b) in enumerate(pairs):
        W1[lay.i(src_a, a), u] = 1.0
        W1[lay.i(src_b, b), u] = 1.0
        W2[u, lay.i(dst, fn(a, b))] = 1.0
    return W1, b1, W2


# ---- Composed Multi-Layer Recipes -----------------------------------------

def global_max_val_model(V: int, L: int) -> Net:
    """2-layer attention-only (0-MLP) bidirectional model: out[i] = max(seq) for every i (handles ties & len 1..L)."""
    c = Composer(V, L, causal=False)
    c.alloc("frac_hi", 1)
    lay = c.lay
    c.add_layer(heads=[compare_head(lay, ">", dst="frac_hi")])
    c.add_layer(heads=[broadcast_flagged_tok_head(lay, "frac_hi", dst="out")])
    return c.build()


def span_model(V: int, L: int) -> Net:
    """2-layer, 4-head, 1-MLP bidirectional model: out[i] = max(seq) - min(seq) for all i (ties & len 1..L)."""
    c = Composer(V, L, causal=False)
    c.alloc("frac_hi", 1)
    c.alloc("frac_lo", 1)
    c.alloc("max_tok", V)
    c.alloc("min_tok", V)
    lay = c.lay
    c.add_layer(
        heads=[
            compare_head(lay, ">", dst="frac_hi"),
            compare_head(lay, "<", dst="frac_lo"),
        ],
    )
    c.add_layer(
        heads=[
            broadcast_flagged_tok_head(lay, "frac_hi", dst="max_tok"),
            broadcast_flagged_tok_head(lay, "frac_lo", dst="min_tok"),
        ],
        # Only reachable pairs have max >= min; omitting unreachable (a < b) gives 100% MLP mutation coverage.
        mlp=pair_mlp(lay, "max_tok", "min_tok", "out", lambda hi, lo: hi - lo, domain_filter=lambda hi, lo: hi >= lo),
    )
    return c.build()
