"""Implement the two substitution curves and controls from reports/ars-circuit-protocol.md."""

import numpy as np
import torch
from torch.nn.functional import linear

from transfer.actor import standardize

from .fit import evaluate, least_squares, predict, tree, weights

UNIT = 8


def construct(d, rules, ids, refit):
    """Wire in index order. For the new head regress on predicted, not original, responses."""
    indices = sorted(map(int, ids))
    if not refit:
        return {"wire": list(range(len(rules))), "replace": indices}
    x = np.column_stack([predict(rules[i], d["obs"], "hidden") for i in indices])
    beta = least_squares(x, d["raw"][:, 0].astype(float), weights(d["start"]))
    return {"wire": indices, "replace": indices, "head": beta.tolist()}


def ranking(actor, d):
    """Compute the weighted RMS change in the raw sum about each discovery mean."""
    w = weights(d["start"])
    h = d["h0"].astype(float)
    outgoing = actor.params[-1][0].numpy().ravel().astype(float)
    return abs(outgoing) * np.sqrt(w @ np.square(h - w @ h))


def candidates(actor, d, rules):
    """Use a stable secondary index even for identically constant hidden responses."""
    impact = ranking(actor, d)
    order = np.argsort(-impact, kind="stable")
    reverse = np.argsort(impact, kind="stable")
    out = {}
    for label, ids in [("partial", reverse), ("fit", order)]:
        for k in range(1, len(ids) + 1):
            out[f"{label}-{k:02d}"] = construct(d, rules, ids[:k], label == "fit")
    out["nominated"] = construct(d, rules, [UNIT], False)
    out["top-two"] = construct(d, rules, order[:2], False)
    return out


def fields(rule):
    """Field labels are structural information and are not counted as floating-point values."""

    def traverse(node):
        if not isinstance(node, list):
            return set()
        return {node[0]} | traverse(node[2]) | traverse(node[3])

    if rule["family"] == "tree":
        return traverse(rule["root"])
    result = set()
    for term in rule["terms"]:
        result.update((0, 1) if term[0] == "product" else (term[1],))
    return result


def inventory(actor, rules, cfg):
    """Count every fitted scalar, including zeros, separately from retained original coefficients."""
    n = len(rules)
    wire = cfg.get("wire", [])
    retained = sorted(set(wire) - set(cfg.get("replace", [])))
    head = len(wire) + 1 if wire else 0
    original = 0
    constants = 0
    assigned = []
    if not cfg:
        retained = wire = list(range(n))
        original = n + 1
    elif "tree" in cfg:
        assigned = [cfg["tree"]]
    elif "constant" in cfg:
        constants = 1
    else:
        if "head" in cfg:
            constants += head
        else:
            original += head
        if "means" in cfg:
            constants += len(cfg["means"])
        else:
            assigned = [rules[i] for i in cfg["replace"]]
    original += len(retained) * 3
    constants += sum(r["scalars"] for r in assigned)
    norms = sum(np.size(v) for v in actor.moments.values()) if retained and actor.moments else 0
    used = {0, 1} if retained else set()
    for rule in assigned:
        used.update(fields(rule))
    return {
        "total": constants + original,
        "original": original,
        "fitted": constants,
        "normalization": int(norms),
        "paths": len(wire),
        "fields": sorted(used),
        "nodes": sum(r["nodes"] for r in assigned),
        "splits": sum(r.get("splits", 0) for r in assigned),
        "rectified": len(wire) if "means" not in cfg else len(retained),
        "terms": sum(len(r.get("terms", [])) for r in assigned),
    }


def controls(actor, d, rules, cfg):
    """Match the selected count, budget or interface according to the predeclared comparison."""
    ids = cfg["replace"]
    other = np.random.default_rng([20261229, 1602]).permutation(len(rules))[: len(ids)]
    shuffle = np.random.default_rng([20261229, 1603]).permutation(len(ids)).tolist()
    w = weights(d["start"])
    budget = inventory(actor, rules, cfg)["total"]
    direct = tree(d["obs"], d["action"][:, 0], w, leaves=(budget + 1) // 2)
    if direct["scalars"] > budget:
        raise ValueError("Exceeded the direct controller budget")
    return {
        "random": construct(d, rules, other, "head" in cfg),
        "shuffled": {**cfg, "permute": shuffle},
        "means": {**cfg, "means": (w @ d["h0"][:, ids].astype(float)).tolist()},
        "constant": {"constant": float(w @ d["action"][:, 0])},
        "direct": {"tree": direct},
    }


class Controller:
    """A fully replaced controller never consults the original hidden state or readout."""

    def __init__(self, actor, rules, cfg):
        self.base = actor if not cfg else None
        self.direct = cfg.get("tree")
        self.constant = cfg.get("constant")
        self.wire = cfg.get("wire", list(range(len(rules))) if not cfg else [])
        self.has_unit = UNIT in self.wire
        self.ids = cfg.get("replace", [])
        self.retained = sorted(set(self.wire) - set(self.ids))
        self.functions = [rules[i] for i in self.ids]
        self.means = cfg.get("means")
        self.order = cfg.get("permute")
        self.head = cfg.get("head")
        self.output = actor.params[-1] if self.head is None and self.wire else None
        if self.retained and cfg:
            self.moments = actor.moments
            self.hidden = tuple(v[self.retained] for v in actor.params[0])
        self.width = len(rules)

    def responses(self, obs):
        """Return hidden values in original slots, prior to any permutation of the wiring."""
        if self.base:
            return self.base.trace(obs).hidden[0].copy()
        h = np.zeros(self.width, dtype=float)
        if self.retained:
            x = torch.from_numpy(standardize(obs, self.moments)[None, :])
            h[self.retained] = torch.relu(linear(x, *self.hidden)).numpy()[0]
        if self.means is None:
            pos = tuple(map(float, obs))
            for i, rule in zip(self.ids, self.functions, strict=True):
                h[i] = max(0.0, evaluate(rule, pos))
        else:
            h[self.ids] = self.means
        return h

    def command(self, obs, edit=None):
        """Overwriting the output of one aligned rule precedes the control permutation."""
        if self.constant is not None:
            return float(np.float32(self.constant))
        if self.direct is not None:
            return float(np.float32(min(1.0, max(-1.0, evaluate(self.direct, obs)))))
        if self.base and edit is None:
            return float(self.base.trace(obs).action[0])
        h = self.responses(obs)
        if edit is not None and self.has_unit:
            h[UNIT] = edit
        if self.order is not None:
            h[self.ids] = h[self.ids][self.order]
        if self.head is None:
            raw = linear(torch.from_numpy(np.asarray(h[None, :], np.float32)), *self.output)
        else:
            # Convert only the complete double-valued affine sum to the original dtype.
            raw = torch.tensor(
                [[self.head[0] + np.dot(h[self.wire], self.head[1:])]], dtype=torch.float32
            )
        # Match transfer.actor.Actor._output, including final SB3 float32 rescaling.
        return float((-1.0 + 0.5 * (torch.tanh(raw).numpy() + 1.0) * 2.0)[0, 0])
