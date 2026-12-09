# Data Format

## Sample files

Each `.npz` file contains one sample with four NumPy arrays:

| Field | Shape | Type | Description |
|---|---|---|---|
| `points` | `(4096, 3)` | `float32` | Input XYZ coordinates, in metres. |
| `instance_labels` | `(4096,)` | `int32` | Branch instance label for each point. |
| `skeleton_nodes` | `(M, 3)` | `float64` | Skeleton node coordinates, in metres. |
| `skeleton_edges` | `(E, 2)` | `int32` | Pairs of skeleton node indices defining undirected edges. |

`M` and `E` vary between samples. Point clouds and skeletons are aligned within each sample. Instance labels are sample-local, contiguous integers starting at zero; **zero is a valid branch instance, not background**. Row `i` of `instance_labels` corresponds to row `i` of `points`. Skeleton node indices also start at zero.

Skeletons include endpoints, junctions, and intermediate centreline nodes. Use the supplied edges to determine connectivity; a spatial crossing does not imply a junction.

## Sample index

Each line of `samples.jsonl` describes one sample:

| Field | Description |
|---|---|
| `sample_id` | Sample identifier, e.g. `syn_000001` or `real_000001`. |
| `domain` | `synthetic` or `real`. |
| `split` | `train`, `validation`, or `evaluation`. |
| `harness_id` | Identifier shared by configurations of the same harness. |
| `configuration_index` | Configuration number within a harness, starting at one. |
| `path` | Relative path to the sample file. |
| `point_count` | Number of input points: 4,096. |
| `instance_count` | Number of branch instances in the point labels. |
| `skeleton_node_count` | Number of skeleton nodes (`M`). |
| `skeleton_edge_count` | Number of skeleton edges (`E`). |
| `sha256` | SHA-256 checksum of the sample file. |

## Data splits

Each split file contains one sample identifier per line:

| File | Samples | Harnesses |
|---|---:|---:|
| `splits/synthetic_train.txt` | 8,100 | 270 |
| `splits/synthetic_validation.txt` | 900 | 30 |
| `splits/real_evaluation.txt` | 80 | 9 |

All configurations of the same synthetic harness belong to the same split.

## Validation

File checksums are listed in `checksums.sha256`. To verify files and annotations, run:

```bash
python tools/validate_dataset.py
```
