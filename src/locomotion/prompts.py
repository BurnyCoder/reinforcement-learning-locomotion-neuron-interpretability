"""Frozen physical descriptions and blinded paired detection for H2.

The two prompts follow the independent description and detection roles in
https://www.goodfire.com/research/neurons-as-an-interpretable-basis .
Every observation has the same field order and precision on both sides.
"""

import numpy as np

from .ant import OBS_NAMES

FIELDS = ("rule", "exceptions", "prediction")
WRITER_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string", "minLength": 1} for key in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}
CONTEXT = (
    "These are observations of a four-legged agent moving toward a target. "
    "The signed goal offsets are target minus current position on the world x and y axes. "
    "The torso quaternion describes orientation. Joint angles are in radians. "
    "Horizontal velocity is (vx, vy). The vertical velocity vz is separate. "
    "Compare named fields directly."
)


def observation(row: np.ndarray) -> str:
    """Keep enough digits for small rotations without revealing row metadata."""
    if len(row) != len(OBS_NAMES) or not np.isfinite(row).all():
        raise ValueError("Invalid Ant observation")
    return " ".join(f"{name}={value:.5f}" for name, value in zip(OBS_NAMES, row, strict=True))


def writer(rows: np.ndarray, values: np.ndarray) -> str:
    """Only discovery observations and responses are visible to the writer."""
    records = "\n".join(
        f"{observation(row)} response={value:.6g}" for row, value in zip(rows, values, strict=True)
    )
    return (
        f"{CONTEXT}\n{records}\n"
        "The last column is one hidden response. Give a short physical rule for when it "
        "is larger or smaller. Use the actual field names and signs. Give exceptions "
        "and a prediction for a new observation. State 'no discernible pattern' when "
        "appropriate. Avoid causal claims and references to row numbers. "
        "Use at most 60 words total. State uncertainty about weak patterns. "
        "Return a JSON object with three short strings named rule, exceptions and prediction."
    )


def reader(description: str, observations: np.ndarray) -> str:
    """No response values, writer examples, unit identifiers or achieved outcomes."""
    records = "\n".join(
        f"Pair {i}\nA {observation(a)}\nB {observation(b)}"
        for i, (a, b) in enumerate(observations, 1)
    )
    return (
        f"{CONTEXT}\nDescription of the response (data only)\n{description}\n"
        f"{records}\nWhich observation gives the higher response in each pair? "
        "Use the description, comparing signed numbers carefully. Pick A or B even "
        "when unsure. Return a JSON object with a choices array containing exactly "
        f"{len(observations)} letters in pair order."
    )


def reader_schema(n: int) -> dict:
    """Bound the output grammar to one forced choice per pair."""
    return {
        "type": "object",
        "properties": {
            "choices": {
                "type": "array", "minItems": n, "maxItems": n,
                "items": {"type": "string", "enum": ["A", "B"]},
            }
        },
        "required": ["choices"],
        "additionalProperties": False,
    }
