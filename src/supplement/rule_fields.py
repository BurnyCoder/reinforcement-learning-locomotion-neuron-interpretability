"""Check the predictive information in the observation names in an explanation.

See reports/field-protocol.md. The fitted covariance signs are supplied by the
discovery observations. No part of this score grades the wording of a claim.
"""

import re

import numpy as np

from locomotion import language, rules


def extract(names, rule):
    """Match literal whole identifiers once each, in observation order."""
    tokens = set(re.findall(r"\b[a-z_]\w*\b", rule.casefold()))
    return [i for i, name in enumerate(names) if name.casefold() in tokens]


def orientation(obs, y, starts):
    """Estimate every target–field direction with equal weight per trip."""
    w = rules.weights(starts)

    def center(x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or len(x) != len(w) or not np.isfinite(x).all():
            raise ValueError("Invalid discovery matrix")
        centered = x - np.average(x, axis=0, weights=w)
        # Exact constants cannot carry a direction, even after floating point summation.
        centered[:, np.ptp(x, axis=0) == 0] = 0
        return centered

    covariance = center(y).T @ (w[:, None] * center(obs))
    return np.sign(covariance).astype(np.int8)


def verify_labels(values, starts, rows, truth):
    """Require the original blind panel and every corresponding signed label."""
    if not np.array_equal(rows, language.pairs(starts)) or len(np.unique(starts[rows])) != rows.size:
        raise ValueError("The pair order or set of held-out resets has changed")
    if not np.array_equal(truth, language.signed_truth(values, rows).T):
        raise ValueError("Held-out response ordering disagrees with the original panel")


def field_scores(signs, selected, widths, targets, ranks):
    """Return scores for assigned names, exact random assignment, and all input names.

    Under uniform permutation within a layer and basis, each row receives
    each list with the same probability. Average the field weights, retaining
    the receiver's directions. A missing list has zero advantage over chance.
    """
    n, fields = signs.shape
    if (
        n != 2 * sum(widths)
        or len(selected) != n
        or targets.shape != (n, ranks.shape[1])
        or ranks.shape[0] != fields
    ):
        raise ValueError("Incompatible targets or layer widths")
    if not all(np.isin(a, [-1, 0, 1]).all() for a in (signs, targets, ranks)):
        raise ValueError("Expected signs only")
    assigned = np.zeros((n, fields))
    for i, indices in enumerate(selected):
        if indices:
            if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= fields:
                raise ValueError("Duplicate or unknown observation name")
            assigned[i, indices] = 1 / len(indices)
    null = np.empty_like(assigned)
    first = 0
    for width in list(widths) * 2:
        block = slice(first, first + width)
        null[block] = assigned[block].mean(axis=0)
        first += width
    direction = signs[:, :, None] * ranks[None, :, :] * targets[:, None, :]

    def score(weights):
        return 0.5 + 0.5 * np.einsum("ij,ijk->ik", weights, direction)

    return score(assigned), score(null), 0.5 + 0.5 * direction.mean(axis=1)
