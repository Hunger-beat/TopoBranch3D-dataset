"""Independently validate the published files, labels, trees, and splits."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, hashlib, json
import numpy as np

FIELDS = {"points", "instance_labels", "skeleton_nodes", "skeleton_edges"}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def read_manifest(root):
    return [json.loads(line) for line in (root / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

def validate(root, checksums=True):
    root = Path(root).resolve()
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert meta["coordinate_units"] == "metres" and meta["point_count"] == 4096
    rows = read_manifest(root)
    assert len(rows) == 9080 and len({row["sample_id"] for row in rows}) == 9080
    domains = Counter(); splits = Counter(); groups = defaultdict(set); group_sizes = Counter(); listed = set()
    for row in rows:
        rel = Path(row["path"]);assert not rel.is_absolute() and ".." not in rel.parts
        path = (root / rel).resolve();assert path.is_relative_to(root)
        assert sha256(path) == row["sha256"], row["sample_id"]
        listed.add(rel.as_posix())
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == FIELDS
            p,l,n,e = (z[key] for key in ["points","instance_labels","skeleton_nodes","skeleton_edges"])
            assert p.shape == (4096,3) and p.dtype == np.float32 and np.isfinite(p).all()
            assert l.shape == (4096,) and l.dtype == np.int32
            unique = np.unique(l);assert np.array_equal(unique, np.arange(len(unique)))
            assert n.ndim == 2 and n.shape[1] == 3 and len(n) >= 2 and n.dtype == np.float64 and np.isfinite(n).all()
            assert e.shape == (len(n)-1,2) and e.dtype == np.int32
            assert e.min() >= 0 and e.max() < len(n) and (e[:,0] != e[:,1]).all()
            assert len(np.unique(np.sort(e,axis=1),axis=0)) == len(e)
            adjacent = [[] for _ in n]
            for a,b in e:adjacent[int(a)].append(int(b));adjacent[int(b)].append(int(a))
            visited = {0};pending = [0]
            while pending:
                for node in adjacent[pending.pop()]:
                    if node not in visited:visited.add(node);pending.append(node)
            assert len(visited) == len(n)
            assert row["point_count"] == 4096 and row["instance_count"] == len(unique)
            assert row["skeleton_node_count"] == len(n) and row["skeleton_edge_count"] == len(e)
        domains[row["domain"]] += 1;splits[row["split"]] += 1
        groups[row["split"]].add(row["harness_id"]);group_sizes[row["harness_id"]] += 1
    assert dict(domains) == {"synthetic":9000,"real":80}
    assert dict(splits) == {"train":8100,"validation":900,"evaluation":80}
    assert len(groups["train"]) == 270 and len(groups["validation"]) == 30 and len(groups["evaluation"]) == 9
    assert not groups["train"] & groups["validation"]
    assert all(group_sizes[group] == 30 for group in groups["train"] | groups["validation"])
    assert {p.relative_to(root).as_posix() for p in (root / "data").rglob("*.npz")} == listed
    for split,filename in [("train","synthetic_train.txt"),("validation","synthetic_validation.txt"),("evaluation","real_evaluation.txt")]:
        values = (root/"splits"/filename).read_text(encoding="utf-8").splitlines()
        assert len(values) == len(set(values)) and set(values) == {r["sample_id"] for r in rows if r["split"] == split}
    if checksums:
        checked = set()
        for line in (root/"checksums.sha256").read_text(encoding="utf-8").splitlines():
            digest,name = line.split("  ",1);rel = Path(name)
            assert not rel.is_absolute() and ".." not in rel.parts
            assert sha256(root/rel) == digest,name;checked.add(rel.as_posix())
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "checksums.sha256" and ".git" not in p.relative_to(root).parts}
        assert checked == actual,"Unlisted or missing package files"
    return dict(passed=True,samples=len(rows),domains=dict(domains),splits=dict(splits),synthetic_harnesses=300,real_harnesses=9,point_count=4096,coordinate_units="metres",all_sample_hashes_verified=True,all_numeric_fields_verified=True,all_skeletons_connected_trees=True,synthetic_harness_split_disjoint=True,all_package_checksums_verified=checksums)

if __name__ == "__main__":
    parser = argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(validate(args.root),indent=2))
