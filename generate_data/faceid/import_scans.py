"""
Step 0 for real data: scanner captures (.ply) -> a dataset folder the rest of
faceid reads exactly like the synthetic ones.

    captures/                   one folder per person; the folder name says who
        vaughn/
            001.ply             live scans (any file names; .ply, .pcd, .npy or .npz)
            002.ply
            spoof/              optional: attacks on this person. The subfolder name
                photo_1.ply     becomes the scan's kind ("spoof", "print_flat", "screen", ...)
        ryan/
            ...
        |
        |  python -m faceid.import_scans captures data/rig_v1
        V
    data/rig_v1/                the layout facesim.generate writes
        index.csv               path, identity, kind, split, n_points, yaw_deg, distance
        people.csv              identity -> person (the folder name)
        id_00000/scan_000.npz   points: meters, camera frame (+ colors, meta)
        |
        |  python -m faceid.cache data/rig_v1        then faceid.train / faceid.evaluate as usual
        V

Every file goes through facesim.pointcloud.load_cloud, so millimeters and
viewer-frame (y up) clouds are converted on the way in. The summary says what
was found; pass --units / --frame if a file was guessed wrong.

Splits are by person, never by scan (scans from one sitting are near-duplicates):
    --split 0.6 0.2 0.2   train / val / test fractions of the people (default)
    --split 0 0.5 0.5     measure a trained model on real people: faceid.evaluate
                          picks thresholds on val and reports on test
    --everyone test       one split for all, e.g. as the dashboard's placeholder data

Run from the generate_data folder:
    python -m faceid.import_scans captures data/rig_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from facesim.pointcloud import load_cloud, preprocess_face

SCAN_TYPES = {".ply", ".pcd", ".npy", ".npz"}
MIN_FACE_POINTS = 3000 # same as gallery.MIN_FACE_POINTS: fewer face points -> "rescan"


def find_scans(root):
    """{person: [(path, kind), ...]}: files right in a person's folder are live, files in a subfolder are attacks."""
    people = {}
    for person in sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(".")):
        scans = []
        for path in sorted(person.rglob("*")):
            if path.suffix.lower() in SCAN_TYPES and not any(part.startswith(".") for part in path.parts):
                sub = path.relative_to(person).parts
                scans.append((path, "live" if len(sub) == 1 else sub[0]))
        if scans:
            people[person.name] = scans
    return people


def assign_splits(names, fractions, everyone=None, seed=0):
    """{person: 'train' | 'val' | 'test'}, by person, at least one in each split asked for."""
    if everyone:
        return {n: everyone for n in names}
    order = list(names)
    np.random.default_rng(seed).shuffle(order)
    f = np.asarray(fractions, float) / sum(fractions)
    counts = np.floor(f * len(order)).astype(int)
    for i in np.argsort(-f): # people left over by rounding go to the biggest splits
        if counts.sum() < len(order):
            counts[i] += 1
    for i in np.nonzero((f > 0) & (counts == 0))[0]: # every split asked for gets somebody
        donor = int(counts.argmax())
        if counts[donor] > 1:
            counts[donor] -= 1
            counts[i] += 1
    splits = np.repeat(["train", "val", "test"], counts)
    return dict(zip(order, splits.tolist()))


def import_scans(root, out, fractions=(0.6, 0.2, 0.2), everyone=None, units="auto", frame="auto",
                 first_identity=0, seed=0):
    root, out = Path(root), Path(out)
    if (out / "index.csv").exists():
        raise SystemExit(f"{out} already has an index.csv; pick a new folder so datasets don't get mixed")
    people = find_scans(root)
    if not people:
        raise SystemExit(f"No scans found: expected {root}/<person>/*.ply (see python -m faceid.import_scans -h)")
    split_of = assign_splits(list(people), fractions, everyone, seed)

    out.mkdir(parents=True, exist_ok=True)
    rows, found = [], {"units": {}, "frame": {}}
    for n, (person, scans) in enumerate(people.items()):
        identity = first_identity + n
        folder = out / f"id_{identity:05d}"
        folder.mkdir(exist_ok=True)
        n_live = n_attack = 0
        for path, kind in scans:
            try:
                cloud, info = load_cloud(path, units, frame, return_info=True)
            except ValueError as error:
                print(f"  skipped {path}: {error}")
                continue
            for key in ("units", "frame"):
                found[key][info[key]] = found[key].get(info[key], 0) + 1
            try: # the same face finding faceid uses; distance = nose depth
                _, face = preprocess_face(cloud, 16, return_info=True)
                n_face, distance = face["n_face_points"], float(face["nose"][2])
            except ValueError:
                n_face, distance = 0, float("nan")
            if n_face < MIN_FACE_POINTS:
                print(f"  warning: {path} has only {n_face} points around the face; faceid would ask for a rescan")

            name = f"scan_{n_live:03d}.npz" if kind == "live" else f"attack_{n_attack:03d}.npz"
            n_live, n_attack = (n_live + 1, n_attack) if kind == "live" else (n_live, n_attack + 1)
            meta = {"source": str(path), "person": person, "identity": identity, "kind": kind,
                    "units": info["units"], "frame": info["frame"], "n_face_points": int(n_face)}
            arrays = {"points": cloud, "meta": np.array(json.dumps(meta))}
            if info["colors"] is not None:
                arrays["colors"] = info["colors"]
            np.savez_compressed(folder / name, **arrays)
            rows.append({"path": f"{folder.name}/{name}", "identity": identity, "kind": kind,
                         "split": split_of[person], "n_points": len(cloud), "yaw_deg": "",
                         "distance": round(distance, 3)})
        print(f"  {person:20s} -> id_{identity:05d}  {split_of[person]:5s}  {n_live} live, {n_attack} attack")

    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "identity", "kind", "split", "n_points", "yaw_deg", "distance"])
        w.writeheader()
        w.writerows(rows)
    with open(out / "people.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["identity", "person", "split"])
        w.writerows([first_identity + n, p, split_of[p]] for n, p in enumerate(people))

    per_split = {s: sum(v == s for v in split_of.values()) for s in ("train", "val", "test")}
    print(f"Wrote {len(rows)} scans of {len(people)} people to {out}  "
          f"(people per split: {per_split}; units {found['units']}, frame {found['frame']})")
    print(f"Next: python -m faceid.cache {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder with one subfolder of scans per person")
    ap.add_argument("out", help="new dataset folder to write")
    ap.add_argument("--split", type=float, nargs=3, default=(0.6, 0.2, 0.2), metavar=("TRAIN", "VAL", "TEST"),
                    help="fractions of the PEOPLE in each split (default 0.6 0.2 0.2)")
    ap.add_argument("--everyone", choices=["train", "val", "test"], help="put every person in this split")
    ap.add_argument("--units", choices=["auto", "m", "mm"], default="auto")
    ap.add_argument("--frame", choices=["auto", "camera", "viewer"], default="auto",
                    help="camera: z away from the camera; viewer: y up, z toward you")
    ap.add_argument("--first-identity", type=int, default=0,
                    help="number of the first person (use e.g. 100000 to keep clear of synthetic ids)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import_scans(a.root, a.out, a.split, a.everyone, a.units, a.frame, a.first_identity, a.seed)
