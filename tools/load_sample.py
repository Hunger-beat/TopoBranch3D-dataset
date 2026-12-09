"""Load one published sample; only NumPy is required."""
from pathlib import Path
import sys
import numpy as np

FIELDS = {"points", "instance_labels", "skeleton_nodes", "skeleton_edges"}

def load_sample(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != FIELDS:
            raise ValueError("Unexpected sample fields")
        return {name: archive[name].copy() for name in sorted(FIELDS)}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/load_sample.py SAMPLE.npz")
    sample = load_sample(Path(sys.argv[1]))
    for name, array in sample.items():
        print(f"{name}: shape={array.shape}, dtype={array.dtype}")
    print("Coordinate units: metres")
    print("Branch instances:", len(np.unique(sample["instance_labels"])))
