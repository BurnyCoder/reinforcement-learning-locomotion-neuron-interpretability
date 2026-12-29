"""Per-process Windows GPU timers over a common interval, independent of one-second peaks."""


def interval(row):
    """Use the busiest engine for the entire window. Never add overlapping engines.

    Microsoft defines PERF_100NSEC_TIMER as the ratio of two counter differences.
    https://learn.microsoft.com/en-us/windows/win32/wmisdk/timer-algorithm-counter-types
    """
    engines = row["engines"]
    if not engines or len({e["name"] for e in engines}) != len(engines):
        raise ValueError("Missing or repeated GPU timer")
    bad = [e for e in engines if not (e["ticks"] > 0 and 0 <= e["end"] - e["start"] <= e["ticks"])]
    work = {
        label: {
            "cpu": 100 * w["cpu_seconds"] / (row["elapsed"] * row["logical"]),
            "ram": 100 * w["resident_bytes"] / row["capacity"],
        }
        for label, w in row["work"].items()
    }
    result = {
        "elapsed": row["elapsed"],
        "invalid": len(bad),
        "gpu": None if bad else 100 * max((e["end"] - e["start"]) / e["ticks"] for e in engines),
        "work": work,
    }
    if "dedicated" in row:
        samples = row["dedicated"]
        capacity = row["video_capacity"]
        if capacity <= 0 or not samples or not all(0 <= x <= capacity for x in samples):
            raise ValueError("Invalid dedicated GPU allocation")
        result.update(
            start=row["start"],
            vram=100 * sum(samples) / len(samples) / capacity,
            vram_gib=sum(samples) / len(samples) / 2**30,
        )
    return result
