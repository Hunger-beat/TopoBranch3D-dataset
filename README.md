# Multi-Branch Wire Harness Point Cloud Dataset

This dataset contains synthetic wire harness data and real automotive wire harness data. Each sample provides a **processed 4,096-point cloud, a 3D skeleton, and point-wise branch instance labels**.

## Dataset size

| Data type | Harnesses | Samples | Split |
|---|---:|---:|---|
| Synthetic | 270 | 8,100 | Training |
| Synthetic | 30 | 900 | Validation |
| Real | 9 | 80 | Evaluation |

Each synthetic harness has 30 spatial configurations. All configurations of the same harness belong to the same split.

## Data organization

```text
data/
├─ synthetic/
│  ├─ train/
│  └─ validation/
└─ real/
```

Each `.npz` file contains one sample with four arrays:

| Field | Content |
|---|---|
| `points` | XYZ coordinates of 4,096 points |
| `instance_labels` | A branch instance label for each point |
| `skeleton_nodes` | Skeleton node coordinates |
| `skeleton_edges` | Connections between skeleton nodes |

Point cloud and skeleton coordinates are in **metres**. Instance labels start at zero, and zero is a valid branch instance. Skeleton edges use zero-based node indices.

## Reading a sample

Read a sample using Python and NumPy:

```python
import numpy as np

with np.load("data/synthetic/train/syn_000001.npz") as sample:
    points = sample["points"]
    labels = sample["instance_labels"]
    nodes = sample["skeleton_nodes"]
    edges = sample["skeleton_edges"]
```

Split lists are in `splits/`, and reading and validation tools are in `tools/`. See [DATA_FORMAT.md](DATA_FORMAT.md) for the detailed format.
