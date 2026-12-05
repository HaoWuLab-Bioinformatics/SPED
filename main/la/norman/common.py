import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
DATA = ROOT / "inputs/norman/data"
UPSTREAM = Path(os.environ.get("PERTURBENCH_CHECKOUT", ROOT / "third_party/perturbench")).resolve()
CONTROL = DATA / "controls.npz"
COMMIT = "c84038bc1ea409aa54f3832cfa6f34f5059adf0c"


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest_stream(stream)


def digest_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def table(path, values):
    pd.DataFrame(values).to_csv(path, sep="\t", index=False)


def load(path):
    with np.load(path, allow_pickle=True) as archive:
        return {key: archive[key] for key in archive.files}


def canon(s):
    genes = sorted(g for g in s.split("+") if g != "ctrl")
    return "+".join(genes) if len(genes) == 2 else genes[0] + "+ctrl" if genes else "ctrl"


def verify_inventory(name):
    inv = pd.read_csv(RUN / name, sep="\t")
    errors = [r.path for r in inv.itertuples() if not Path(r.path).is_file() or sha(r.path) != r.sha256]
    if errors:
        raise RuntimeError(f"Changed or missing frozen files: {errors}")
