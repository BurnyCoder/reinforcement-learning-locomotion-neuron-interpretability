"""Atomic records, reproducible stream names and unabridged local logs."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

START = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
COUNT = {"pilot":32, "discovery":256, "validation":128, "test":256, "circuit":256}
ROOT = Path("results/ant-sb3")


def seed(split, index, channel=0):
    """Use separate entropy for every reset, split and control."""
    number = {name:i for i,name in enumerate(COUNT)}[split]
    return int(np.random.SeedSequence([20261229,number,index,channel]).generate_state(1)[0])


def log(message):
    """Keep local prompts and answers intact even when the terminal scrolls."""
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line,flush=True)
    Path("logs").mkdir(exist_ok=True)
    with Path(f"logs/{START}-{os.getpid()}.log").open("a",encoding="utf-8") as stream:
        print(line,file=stream)


def encode(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    if isinstance(x,Path):
        return str(x)
    raise TypeError(type(x).__name__)


def save_json(path, data):
    """Replace only after a complete, portable JSON record exists."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=encode)+"\n",encoding="utf-8")
    temp.replace(path)


def save_npz(path, **arrays):
    """Never expose a truncated archive to the dashboard or a resume."""
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
