# J-lens write-side interventions: steer / swap / ablate residual-stream directions.
#
# Ported, with light adaptation, from MRIIOT/jspace-scope (interventions.py),
# Apache-2.0 — https://github.com/MRIIOT/jspace-scope. See NOTICE for attribution.
# Adaptation: the unembedding weight W_U is passed in explicitly (rather than read
# off a model-private attribute) so this stays decoupled from the jlens model
# wrapper Subtext uses.
#
# Implements the paper's write-side operations ("Writing"):
#   steer:  h' = h + alpha * ||h|| * v_hat        (add a direction, strength tracks
#                                                  the local residual norm)
#   ablate: h' = h - alpha * (h . v) * v          (remove the projection onto v)
#   swap:   lens-coordinate patch on span{v_s, v_t}; exchange the two coordinates,
#           leaving the orthogonal component of h untouched.
#
# The J-lens vector for token t at layer l is v_t(l) = (g ⊙ W_U[t]) @ J_l: the
# residual-stream direction at layer l that, transported through J_l and unembedded,
# aligns with t's output logit. The readout is unembed(h @ J_l.T), and jlens.unembed
# applies the final RMSNorm (learned per-dim gain g) and an optional logit softcap
# before lm_head: logit[t] = softcap((g ⊙ W_U[t]) . normalize(h @ J_l.T)). The RMS
# normalization scalar and the softcap are benign monotonic factors and dropped, but
# the per-dim gain g must be folded into the target direction to match the readout
# basis (g varies across dimensions for Qwen). If g is unavailable it defaults to 1.
# Interventions are "clamped": applied to the output of every block in the chosen
# layer range, at every position, during both the reading prefill and decode.

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch

logger = logging.getLogger("subtext.interventions")


@dataclass
class Intervention:
    kind: str                    # swap | ablate | steer
    source: str                  # word (swap: removed; ablate: removed; steer: added)
    target: str = ""             # swap only
    alpha: float = 1.0
    layer_range: tuple[int, int] | None = None  # None -> workspace band
    vectors: dict = field(default_factory=dict)  # layer -> resolved tensors


def _best_id(tok, word: str) -> int:
    """Single-token id for a word, preferring the leading-space variant
    (how words appear mid-text). Raises if the word is not single-token."""
    for v in (" " + word, word, " " + word.lower(), word.lower(),
              " " + word.capitalize(), word.capitalize()):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    raise ValueError(f"{word!r} has no single-token encoding")


class LensVectors:
    """Per-(token, layer) J-lens vectors v_t(l) = (g ⊙ W_U[t]) @ J_l, cached on device.

    unembed_weight: the [vocab, d_model] output-embedding weight (W_U).
    lens: a jlens.JacobianLens (uses lens.jacobians[l]).
    finalnorm_weight: the final-norm (RMSNorm) learned gain g [d_model], folded into
        the target direction so it matches the readout basis; None => treated as 1."""

    def __init__(self, unembed_weight: torch.Tensor, lens,
                 finalnorm_weight: torch.Tensor | None = None):
        self._W = unembed_weight            # [vocab, d_model]
        self.lens = lens
        self._g = finalnorm_weight          # final-norm gain [d_model] or None
        self._J_cache: dict[int, torch.Tensor] = {}
        self._v_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _J(self, layer: int) -> torch.Tensor:
        if layer not in self._J_cache:
            self._J_cache[layer] = self.lens.jacobians[layer].to(
                self._W.device, torch.float32)
        return self._J_cache[layer]

    def vector(self, token_id: int, layer: int) -> torch.Tensor:
        key = (token_id, layer)
        if key not in self._v_cache:
            w = self._W[token_id].float()            # [d_model]
            if self._g is not None:                  # fold in the final-norm gain
                w = w * self._g.to(w.device, torch.float32)
            self._v_cache[key] = w @ self._J(layer)  # [d_model]
        return self._v_cache[key]


def prepare(interventions: list[dict], tok, vectors: LensVectors,
            band: tuple[int, int], fitted: list[int]) -> list[Intervention]:
    """Parse request dicts into Intervention objects with per-layer tensors.

    Each request dict: {kind, source, target?, alpha?, layers?:[lo,hi]}.
    `fitted` is the list of lens source layers (only these can be touched)."""
    out = []
    for spec in interventions:
        iv = Intervention(
            kind=spec["kind"],
            source=spec["source"].strip(),
            target=(spec.get("target") or "").strip(),
            alpha=float(spec.get("alpha", 1.0)),
            layer_range=tuple(spec["layers"]) if spec.get("layers") else None,
        )
        if iv.kind not in ("steer", "ablate", "swap"):
            raise ValueError(f"unknown intervention kind {iv.kind!r}")
        if iv.kind == "swap" and not iv.target:
            raise ValueError("swap requires a target word")
        lo, hi = iv.layer_range or band
        layers = [l for l in fitted if lo <= l <= hi]
        if not layers:
            raise ValueError(f"no fitted layers in range {lo}-{hi}")
        iv.layer_range = (lo, hi)
        src_id = _best_id(tok, iv.source)
        tgt_id = _best_id(tok, iv.target) if iv.kind == "swap" else None
        for l in layers:
            v_s = vectors.vector(src_id, l)
            entry = {"v_s": v_s / v_s.norm().clamp_min(1e-6)}
            if iv.kind == "swap":
                v_t = vectors.vector(tgt_id, l)
                # Normalise both directions to unit length before stacking so the
                # swap strength is symmetric and consistent with steer/ablate.
                vs_n = v_s / v_s.norm().clamp_min(1e-6)
                vt_n = v_t / v_t.norm().clamp_min(1e-6)
                V = torch.stack([vs_n, vt_n])                  # [2, d]
                entry["V"] = V
                # SVD-backed pinv is unreliable on the MPS backend; compute the
                # tiny [2,d] pseudo-inverse on CPU and move back (device-safe on
                # cuda/mps/cpu). Result is [d, 2].
                entry["pinvT"] = torch.linalg.pinv(V.detach().cpu()).to(V.device).float()
            iv.vectors[l] = entry
        out.append(iv)
        logger.info("prepared %s %r->%r alpha=%.2f layers %s..%s (%d fitted)",
                    iv.kind, iv.source, iv.target, iv.alpha, lo, hi, len(layers))
    return out


def apply_to_hidden(h: torch.Tensor, iv: Intervention, layer: int) -> torch.Tensor:
    """h: [batch, pos, d_model] residual at `layer`'s output. Returns modified h."""
    entry = iv.vectors.get(layer)
    if entry is None:
        return h
    orig_dtype = h.dtype
    x = h.float()
    if iv.kind == "swap":
        V, pinvT = entry["V"], entry["pinvT"]
        c = x @ pinvT                        # [b, p, 2] least-squares coords
        swapped = c.flip(-1)                 # exchange the two coordinates
        x = x + iv.alpha * ((swapped - c) @ V)
    elif iv.kind == "ablate":
        v = entry["v_s"]
        x = x - iv.alpha * (x @ v).unsqueeze(-1) * v
    elif iv.kind == "steer":
        v = entry["v_s"]
        # Clamp the per-position scaling norm to the median over positions so the
        # huge-norm attention-sink (BOS) token cannot dominate the steer.
        n = x.norm(dim=-1, keepdim=True)
        n = n.clamp_max(n.median(dim=-2, keepdim=True).values)
        x = x + iv.alpha * n * v
    return x.to(orig_dtype)


class InterventionHooks:
    """Forward hooks on decoder blocks that rewrite the residual stream.

    layers_modulelist: the model's decoder blocks (model.layers).
    Registers one hook per touched layer; handles tuple block outputs."""

    def __init__(self, layers_modulelist, interventions: list[Intervention]):
        self.layers = layers_modulelist
        self.interventions = interventions
        self.handles = []

    def __enter__(self):
        touched: dict[int, list[Intervention]] = {}
        for iv in self.interventions:
            for l in iv.vectors:
                touched.setdefault(l, []).append(iv)
        for l, ivs in touched.items():
            # Invariant: register with prepend=False so the read hook
            # (ResidualCatcher) runs after this and sees the post-edit residual.
            self.handles.append(
                self.layers[l].register_forward_hook(self._make_hook(l, ivs)))
        return self

    def _make_hook(self, layer: int, ivs: list[Intervention]):
        def hook(module, args, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            for iv in ivs:
                h = apply_to_hidden(h, iv, layer)
            return (h, *output[1:]) if is_tuple else h
        return hook

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False
