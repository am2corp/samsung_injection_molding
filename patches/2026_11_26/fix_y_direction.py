#!/usr/bin/env python3
"""
Patch: make PhoneFillTime preprocessing consistent for 0 / 90 / 180 / 270 degree rotations around Z

Problem
-------
`RawDataForPhoneFillTime._processing()` already
  1. swaps X/Y so that the part length lies along Y   (`_check_xy`)
  2. moves the runner start node to X=0, Y=0          (`_center_to_start_node`)
This makes 0 and 90 degrees identical, and 180 and 270 degrees identical, but a part
rotated by 180 degrees still reaches the model pointing in the opposite Y direction,
so the predicted fill time differs.

Fix
---
A new step `_fix_y_direction` runs right after `_center_to_start_node`:
the product must lie on the +Y side of the start node. If its centroid is clearly
on the -Y side, the part is rotated by 180 degrees around Z: (x, y) -> (-x, -y).
If the product lies on both sides of the start node (|mean Y| <= 10% of the Y extent),
the direction cannot be decided reliably: coordinates are kept and a warning is shown.

Usage
-----
    python fix_y_direction.py <path>                          # apply the patch, then run the self-check
    python fix_y_direction.py <path> --dry-run                # show what would change, modify nothing
    python fix_y_direction.py <path> --check-only             # only run the self-check
    python fix_y_direction.py <path> --compare DIR1 DIR2 ...  # self-check + compare rotated sample folders

<path> can be the file RawDataForPhoneFillTime_df.py itself, or any folder that
contains it (e.g. the project root or the `injection_simulation` folder).

A backup of the original file is written next to it (*.bak_before_y_direction).
To revert: copy the backup over RawDataForPhoneFillTime_df.py.

Requires only the Python standard library to patch. The self-check imports the
patched module, so it needs the project environment (numpy, pandas, ...).
"""

import argparse
import importlib
import inspect
import re
import shutil
import sys
import warnings
from pathlib import Path

TARGET_NAME = "RawDataForPhoneFillTime_df.py"
PATCH_TAG = "[PATCH fix_y_direction]"
BACKUP_SUFFIX = ".bak_before_y_direction"

# Anchor 1: the call is inserted right before this line inside _processing().
CALL_ANCHOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)element_1d_processor\.merge_with_coordinates\(\s*coord_df\s*=\s*coordinates\s*\)[ \t]*\n",
    re.MULTILINE,
)
# The call to _center_to_start_node must come before anchor 1.
CENTER_CALL_RE = re.compile(r"^[ \t]*coordinates\s*=\s*cls\._center_to_start_node\(", re.MULTILINE)

# Anchor 2: the new method is inserted right before the definition of _center_to_start_node.
METHOD_ANCHOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)@classmethod[ \t]*\n[ \t]*def _center_to_start_node\(",
    re.MULTILINE,
)

# The fix is already present (e.g. applied by hand).
FIXED_DEF_RE = re.compile(r"^[ \t]*def _fix_y_direction\(", re.MULTILINE)
FIXED_CALL_RE = re.compile(r"^[ \t]*coordinates\s*=\s*cls\._fix_y_direction\(", re.MULTILINE)

CALL_BLOCK = [
    "# {tag} 180-degree consistency: product on the +Y side of the start node.",
    "coordinates = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)",
]

# Indented relative to the class body; `@classmethod` gets the indent of the anchor.
METHOD_BLOCK = '''\
# {tag}
@classmethod
def _fix_y_direction(
    cls,
    coordinates_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    ambiguity_ratio: float = 0.1,
) -> pd.DataFrame:
    """
    Resolve the 180-degree ambiguity left by _check_xy (which only puts the length along Y).
    Must run after _center_to_start_node (start node at X=0, Y=0).

    Convention: the product lies on the +Y side of the start node.
    If the product centroid is clearly on the -Y side, rotate 180 degrees around Z: (x, y) -> (-x, -y).
    If |mean Y| <= ambiguity_ratio * (Y extent), the direction cannot be decided reliably:
    coordinates are kept unchanged and a warning is raised.
    """
    import warnings

    product_idx = np.unique(edges_df.values)
    product_y = coordinates_df.loc[coordinates_df.index.intersection(product_idx), "Y"].values

    mean_y = product_y.mean()
    extent_y = product_y.max() - product_y.min()

    if abs(mean_y) <= ambiguity_ratio * extent_y:
        warnings.warn(
            "Product lies on both sides of the start node along Y "
            f"(mean Y={{mean_y:.4g}}, Y extent={{extent_y:.4g}}): Y direction kept unchanged. "
            "Predictions for this part may depend on its orientation."
        )
        return coordinates_df

    if mean_y < 0:
        coordinates_df = coordinates_df.copy()
        coordinates_df[["X", "Y"]] = -coordinates_df[["X", "Y"]]

    return coordinates_df

'''

# The module path relative to the folder that must be on sys.path for imports to work.
MODULE_PARTS = ("injection_simulation", "src", "pkg_module_tuple", "RawData", "PhoneFillTime")
DATASET_MODULE = "injection_simulation.src.pkg_module_tuple.DataSet.PhoneFillTime.DataSetPhoneFilltimeFull"


# ----------------------------------------------------------------------------------
# Locate / patch
# ----------------------------------------------------------------------------------
def find_target(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_file():
        if path.name != TARGET_NAME:
            sys.exit(f"ERROR: expected a file named {TARGET_NAME}, got {path.name}")
        return path
    if not path.is_dir():
        sys.exit(f"ERROR: path not found: {path}")

    candidates = [
        p for p in path.rglob(TARGET_NAME)
        if p.parent.name == "PhoneFillTime" and p.parent.parent.name == "RawData"
    ]
    if not candidates:
        sys.exit(f"ERROR: {TARGET_NAME} not found under {path}")
    if len(candidates) > 1:
        listing = "\n  ".join(str(c) for c in candidates)
        sys.exit(f"ERROR: several copies of {TARGET_NAME} found, pass the file path directly:\n  {listing}")
    return candidates[0]


def _refuse(reason: str) -> None:
    sys.exit(
        f"ERROR: {reason}\n"
        "The file differs from the shipped version. Nothing was changed.\n"
        "Please apply the change manually (see the patch instructions)."
    )


def patch_source(source: str) -> str:
    """Return the patched source. Exit with a clear message if the patch cannot be applied safely."""
    calls = list(CALL_ANCHOR_RE.finditer(source))
    if len(calls) != 1:
        _refuse(f"expected exactly 1 call to merge_with_coordinates(coord_df=coordinates), found {len(calls)}.")
    methods = list(METHOD_ANCHOR_RE.finditer(source))
    if len(methods) != 1:
        _refuse(f"expected exactly 1 definition of _center_to_start_node, found {len(methods)}.")
    centers = list(CENTER_CALL_RE.finditer(source))
    if len(centers) != 1 or centers[0].start() > calls[0].start():
        _refuse("the call to _center_to_start_node was not found right before merge_with_coordinates.")

    call, method = calls[0], methods[0]

    call_indent = call.group("indent")
    call_block = "".join(f"{call_indent}{line.format(tag=PATCH_TAG)}\n" for line in CALL_BLOCK)

    method_indent = method.group("indent")
    method_block = "".join(
        (f"{method_indent}{line}\n" if line.strip() else "\n")
        for line in METHOD_BLOCK.format(tag=PATCH_TAG).split("\n")[:-1]
    )

    # Insert the later position first so the earlier offset stays valid.
    edits = sorted([(call.start(), call_block), (method.start(), method_block)], reverse=True)
    for pos, text in edits:
        source = source[:pos] + text + source[pos:]
    return source


def apply_patch(target: Path, dry_run: bool) -> bool:
    """Return True if the file was (or would be) modified."""
    raw = target.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    source = raw.replace("\r\n", "\n")

    has_def, has_call = bool(FIXED_DEF_RE.search(source)), bool(FIXED_CALL_RE.search(source))
    if has_def and has_call:
        print(f"Already patched (the fix is present): {target}")
        return False
    if has_def or has_call or PATCH_TAG in source:
        _refuse("the fix is only partly present (method or call missing).")

    patched = patch_source(source)

    try:
        compile(patched, str(target), "exec")
    except SyntaxError as e:
        sys.exit(f"ERROR: patched file would not compile ({e}). Nothing was changed.")

    if dry_run:
        print(f"[dry-run] Would patch: {target}")
        print("[dry-run] 1) In _processing(), before merge_with_coordinates(...):")
        for line in CALL_BLOCK:
            print("    " + line.format(tag=PATCH_TAG))
        print("[dry-run] 2) New method, before _center_to_start_node():")
        for line in METHOD_BLOCK.format(tag=PATCH_TAG).rstrip("\n").split("\n"):
            print("    " + line)
        return True

    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.exists():
        sys.exit(f"ERROR: backup already exists ({backup}). Remove or rename it first. Nothing was changed.")
    shutil.copy2(target, backup)

    target.write_bytes(patched.replace("\n", newline).encode("utf-8"))
    print(f"Patched: {target}")
    print(f"Backup:  {backup}")
    return True


# ----------------------------------------------------------------------------------
# Self-check
# ----------------------------------------------------------------------------------
def _project_root(target: Path) -> Path:
    parents = target.parents
    if tuple(p.name for p in reversed(parents[:5])) != MODULE_PARTS:
        raise ImportError(f"unexpected folder layout around {target}")
    return parents[5]


def import_rawdata_class(target: Path):
    sys.path.insert(0, str(_project_root(target)))
    module = importlib.import_module(".".join(MODULE_PARTS + (target.stem,)))
    return module.RawDataForPhoneFillTime


def _synthetic_part(np, pd, center_y: float):
    """Bar-shaped product (20 x 60 mm) with an asymmetric bump; start node at the origin."""
    rng = np.random.default_rng(0)
    bar = np.column_stack([rng.uniform(-0.010, 0.010, 3000),
                           rng.uniform(center_y - 0.030, center_y + 0.030, 3000),
                           rng.uniform(-0.002, 0.000, 3000)])
    bump = np.column_stack([rng.uniform(-0.010, -0.004, 300),
                            rng.uniform(center_y + 0.020, center_y + 0.030, 300),
                            rng.uniform(0.000, 0.003, 300)])
    xyz = np.vstack([bar, bump])
    node_ids = np.arange(len(xyz)) + 1
    coordinates = pd.DataFrame(xyz, columns=["X", "Y", "Z"], index=pd.Index(node_ids, name="NodeIndex"))
    edges = pd.DataFrame(node_ids.reshape(-1, 4), columns=["Node1", "Node2", "Node3", "Node4"])
    return coordinates, edges


def _rotate_z(df, quarter_turns: int):
    x, y = df["X"].values, df["Y"].values
    xy = {0: (x, y), 1: (-y, x), 2: (-x, -y), 3: (y, -x)}[quarter_turns]
    out = df.copy()
    out["X"], out["Y"] = xy
    return out


def self_check(target: Path) -> bool:
    try:
        import numpy as np
        import pandas as pd
        cls = import_rawdata_class(target)
    except Exception as e:  # noqa: BLE001
        print(f"Self-check SKIPPED: could not import the module ({type(e).__name__}: {e}).")
        print("Run this script with the project's Python environment to verify the patch.")
        return False

    ok = True

    # 1. The new step runs after centering and before the runner coordinates are merged.
    src = inspect.getsource(cls._processing)
    i_center = src.find("_center_to_start_node(")
    i_fix = src.find("_fix_y_direction(")
    i_merge = src.find("merge_with_coordinates(")
    if not (hasattr(cls, "_fix_y_direction") and 0 <= i_center < i_fix < i_merge):
        print("  _fix_y_direction is missing or not called between _center_to_start_node and merge_with_coordinates")
        ok = False

    # 2. The same part rotated by 0/90/180/270 degrees gives identical coordinates.
    if ok:
        coordinates, edges = _synthetic_part(np, pd, center_y=0.040)
        results = []
        for k in range(4):
            c = cls._check_xy(coordinates_df=_rotate_z(coordinates, k))
            c = cls._fix_y_direction(coordinates_df=c, edges_df=edges)
            results.append(c[["X", "Y", "Z"]].values)
        worst = max(float(np.abs(r - results[0]).max()) for r in results[1:])
        if worst > 1e-12:
            print(f"  rotated copies differ after preprocessing (max |diff| = {worst:.3g})")
            ok = False

    # 3. A part centred on the start node is left unchanged, with a warning.
    if ok:
        coordinates, edges = _synthetic_part(np, pd, center_y=0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)
        if not caught or not np.array_equal(out.values, coordinates.values):
            print("  ambiguous part: expected unchanged coordinates and a warning")
            ok = False

    print("Self-check PASSED: 0/90/180/270 degree rotations give identical coordinates" if ok
          else "Self-check FAILED")
    return ok


# ----------------------------------------------------------------------------------
# Optional: compare real sample folders (same part, different rotations)
# ----------------------------------------------------------------------------------
def compare_samples(target: Path, sample_dirs) -> bool:
    import numpy as np
    sys.path.insert(0, str(_project_root(target)))
    dataset_cls = importlib.import_module(DATASET_MODULE).DataSetPhoneFillTimeFull

    loaded = {}
    for d in sample_dirs:
        d = Path(d).expanduser().resolve()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded[d] = dataset_cls.from_sample_dir(
                sample_dir=str(d), load_filltime=False, load_gates=(d / "gates.csv").exists()
            )
        for w in caught:
            if "Y direction kept unchanged" in str(w.message):
                print(f"  WARNING {d.name}: {w.message}")

    ref_dir, ref = next(iter(loaded.items()))
    ok = True
    print(f"Compare (reference: {ref_dir.name})")
    for d, ds in list(loaded.items())[1:]:
        if ds.product_coordinates.shape != ref.product_coordinates.shape or \
                not np.array_equal(ds.product_raw_idx, ref.product_raw_idx):
            print(f"  {d.name}: different mesh (node numbering differs), cannot compare node by node")
            ok = False
            continue
        diff = max(float(np.abs(ds.product_coordinates - ref.product_coordinates).max()),
                   float(np.abs(ds.runner_coordinates - ref.runner_coordinates).max()))
        status = "OK" if diff < 1e-4 else "DIFFERENT"
        ok &= status == "OK"
        print(f"  {d.name}: max coordinate difference {diff:.3g}  -> {status}")
    return ok


# ----------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Make PhoneFillTime preprocessing consistent for 180-degree rotations.")
    parser.add_argument("path", type=Path, help=f"{TARGET_NAME} or a folder containing it")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="show what would change, modify nothing")
    group.add_argument("--check-only", action="store_true", help="only run the self-check")
    parser.add_argument("--compare", nargs="+", metavar="SAMPLE_DIR",
                        help="sample folders of the same part in different rotations, to compare after the self-check")
    args = parser.parse_args()

    target = find_target(args.path)
    print(f"Target:  {target}")

    if not args.check_only:
        apply_patch(target, dry_run=args.dry_run)
        if args.dry_run:
            return

    ok = self_check(target)
    if ok and args.compare:
        if len(args.compare) < 2:
            sys.exit("ERROR: --compare needs at least 2 sample folders")
        ok = compare_samples(target, args.compare)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
