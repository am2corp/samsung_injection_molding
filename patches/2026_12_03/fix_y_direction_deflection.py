#!/usr/bin/env python3
"""
Patch: make PhoneDeflection preprocessing consistent for 0 / 90 / 180 / 270 degree rotations
around Z, and return predicted deflections in the original X / Y axes.

Problem
-------
The PhoneDeflection raw-data loaders already
  1. swap X/Y so that the part length lies along Y   (`_check_xy`; the deflection target is
     swapped the same way)
  2. move the runner start node to X=0, Y=0          (`_center_to_start_node`)
This makes 0 and 90 degrees identical, and 180 and 270 degrees identical, but a part rotated by
180 degrees still reaches the model pointing in the opposite Y direction, so the prediction differs.
In addition, `PhoneDeflectionPredictor.predict_to_df` returns the X / Y deflection in these
preprocessed axes, not in the axes of the input mesh.

Fix
---
1. New step `_fix_y_direction` right after `_center_to_start_node` (both loaders):
   the product must lie on the +Y side of the start node; if it is clearly on the -Y side, the part
   is rotated by 180 degrees around Z: (x, y) -> (-x, -y). The deflection target X / Y are negated
   the same way. If the product lies on both sides of the start node (|mean Y| <= 10% of the
   Y extent), nothing is changed and a warning is shown.
2. The total X / Y rotation is stored as a 2x2 matrix `xy_transform` (raw data -> DataSetPhoneDeflection).
3. `predict_to_df` rotates the predicted X / Y deflection back to the original axes.
4. Side fix: `RawDataForPhoneDeflection_df.from_files` passed `filltime=` to `_processing`
   (no such argument); it now passes `deflection=`.

Files
-----
    injection_simulation/src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection.py
    injection_simulation/src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection_df.py
    injection_simulation/src/pkg_module_tuple/DataSet/PhoneDeflection/DataSetPhoneDeflection.py
    injection_simulation/src/model.py

Usage
-----
    python fix_y_direction_deflection.py <path>                          # apply the patch, then run the self-check
    python fix_y_direction_deflection.py <path> --dry-run                # show what would change, modify nothing
    python fix_y_direction_deflection.py <path> --check-only             # only run the self-check
    python fix_y_direction_deflection.py <path> --compare DIR1 DIR2 ...  # self-check + compare rotated sample folders

<path> is the project folder (any folder containing `injection_simulation`) or the
`injection_simulation` folder itself.

The patch is all-or-nothing: if any of the 4 files cannot be patched safely, no file is changed.
A backup of each modified file is written next to it (*.bak_before_y_direction_deflection).
To revert: copy each backup over its original file.

Requires only the Python standard library to patch. The self-check imports the patched modules,
so it needs the project environment (numpy, pandas, jax, ...).
"""

import argparse
import difflib
import importlib
import inspect
import re
import shutil
import sys
import types
import warnings
from pathlib import Path

PATCH_TAG = "[PATCH fix_y_direction_deflection]"
BACKUP_SUFFIX = ".bak_before_y_direction_deflection"
M = re.MULTILINE

FILES = {
    "raw": Path("src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection.py"),
    "raw_df": Path("src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection_df.py"),
    "dataset": Path("src/pkg_module_tuple/DataSet/PhoneDeflection/DataSetPhoneDeflection.py"),
    "model": Path("src/model.py"),
}
MODULES = {
    "raw": "injection_simulation.src.pkg_module_tuple.RawData.PhoneDeflection.RawDataForPhoneDeflection",
    "raw_df": "injection_simulation.src.pkg_module_tuple.RawData.PhoneDeflection.RawDataForPhoneDeflection_df",
    "dataset": "injection_simulation.src.pkg_module_tuple.DataSet.PhoneDeflection.DataSetPhoneDeflection",
    "model": "injection_simulation.src.model",
}


# ----------------------------------------------------------------------------------
# Code blocks inserted by the patch ({i} = indent of the anchor)
# ----------------------------------------------------------------------------------
METHODS_BLOCK = '''\
# {tag}
@classmethod
def _fix_y_direction(
    cls,
    coordinates_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    ambiguity_ratio: float = 0.1,
) -> tp.Tuple[pd.DataFrame, bool]:
    """
    Resolve the 180-degree ambiguity left by _check_xy (which only puts the length along Y).
    Must run after _center_to_start_node (start node at X=0, Y=0).

    Convention: the product lies on the +Y side of the start node.
    If the product centroid is clearly on the -Y side, rotate 180 degrees around Z: (x, y) -> (-x, -y).
    If |mean Y| <= ambiguity_ratio * (Y extent), the direction cannot be decided reliably:
    coordinates are kept unchanged and a warning is raised.

    Returns the coordinates and a flip indicator, used to rotate the deflection the same way.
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
        return coordinates_df, False

    has_flipped = False
    if mean_y < 0:
        has_flipped = True
        coordinates_df = coordinates_df.copy()
        coordinates_df[["X", "Y"]] = -coordinates_df[["X", "Y"]]

    return coordinates_df, has_flipped

# {tag}
@classmethod
def _get_xy_transform(cls, has_permuted: bool, has_flipped: bool) -> np.ndarray:
    """
    2x2 matrix T of the (X, Y) changes made by _check_xy and _fix_y_direction:
        [x, y]_processed = T @ [x, y]_original
    T is a rotation (orthogonal), so the inverse is T.T: used to bring predicted deflections
    back to the original axes.
    """
    T = np.eye(2)
    if has_permuted:
        T = np.array([[0., 1.], [-1., 0.]]) @ T   # (x, y) -> (y, -x)
    if has_flipped:
        T = -np.eye(2) @ T                        # (x, y) -> (-x, -y)
    return T

'''


def _indent_block(block: str, indent: str) -> str:
    """Indent every non-empty line of `block` (which ends with a newline)."""
    return "".join((indent + line if line.strip() else "") + "\n" for line in block.split("\n")[:-1])


def _lines(indent: str, *lines: str) -> str:
    return "".join((indent + line if line else "") + "\n" for line in lines)


# ----------------------------------------------------------------------------------
# Edits: each one is anchored by a regex that must match exactly once.
# `build(match)` returns the text that replaces the whole match.
# `done` detects that this edit is already in the file.
# ----------------------------------------------------------------------------------
def _edit_raw_field(m):
    i = m.group("indent")
    return m.group(0) + "\n" + _lines(
        i,
        f"# {PATCH_TAG} (X, Y) rotation applied by the preprocessing: [x, y]_processed = T @ [x, y]_original",
        "xy_transform: np.ndarray = None",
    )


def _edit_raw_call(m):
    i = m.group("indent")
    return _lines(
        i,
        f"# {PATCH_TAG} 180-degree consistency: product on the +Y side of the start node.",
        "coordinates, has_flipped = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)",
    ) + m.group(0)


def _edit_raw_target(m):
    i = m.group("indent")
    return m.group(0) + "\n" + _lines(
        i,
        f"# {PATCH_TAG} rotate the deflection target like the coordinates",
        "if has_flipped:",
        "    deflection = deflection.copy()",
        "    deflection[['X','Y']] = -deflection[['X','Y']]",
    )


def _edit_raw_return(m):
    i = m.group("indent")
    head = m.group(0)[: m.start("indent") - m.start()]
    return head + _lines(
        i,
        "deflection=deflection,",
        f"# {PATCH_TAG}",
        "xy_transform=cls._get_xy_transform(has_permuted=has_permuted, has_flipped=has_flipped),",
    )


def _edit_raw_methods(m):
    return _indent_block(METHODS_BLOCK.format(tag=PATCH_TAG), m.group("indent")) + m.group(0)


def _edit_side_bug(m):
    return f"{m.group('indent')}deflection=deflection,  # {PATCH_TAG} was: filltime=deflection (no such argument)"


def _edit_dataset_field(m):
    i = m.group("indent")
    return m.group(0) + "\n" + _lines(
        i,
        f"# {PATCH_TAG} (X, Y) rotation applied by the preprocessing: [x, y]_processed = xy_transform @ [x, y]_original",
        "# Used to bring predicted deflections back to the original axes (see PhoneDeflectionPredictor.predict_to_df)",
        'xy_transform: Array[float, Shape["2, 2"]] = None',
    )


def _edit_dataset_return(m):
    i = m.group("indent")
    return _lines(
        i,
        "node_deflection=deflection,",
        "",
        f"# {PATCH_TAG}",
        "xy_transform=getattr(raw_data, 'xy_transform', None),",
    )


def _edit_predict_to_df(m):
    i = m.group("indent")
    tail = m.group(0)[m.start("tail") - m.start():]
    return _lines(
        i,
        f"# {PATCH_TAG} predictions are in the preprocessed axes: [x, y]_processed = T @ [x, y]_original.",
        "pred = np.array(self.predict(params=params,batch=batch))",
        "index = batch.node_raw_idx",
        "",
        "# Bring X, Y back to the original axes (T is a rotation, so T^-1 = T^T; in row form: v @ T).",
        "xy_transform = getattr(batch, 'xy_transform', None)",
        "if xy_transform is not None:",
        "    pred[:, :2] = pred[:, :2] @ np.asarray(xy_transform)",
        "",
    ) + tail


RAW_EDITS = [
    dict(name="field xy_transform",
         rx=r"^(?P<indent>[ \t]*)deflection\s*:\s*pd\.DataFrame\s*=\s*None[ \t]*\n",
         build=_edit_raw_field, done=r"^[ \t]*xy_transform\s*:\s*np\.ndarray"),
    dict(name="call _fix_y_direction",
         rx=r"^(?P<indent>[ \t]*)element_1d_process(?:or)?\.merge_with_coordinates\(\s*coord_df\s*=\s*coordinates\s*\)[ \t]*\n",
         build=_edit_raw_call, done=r"cls\._fix_y_direction\(",
         after=r"^[ \t]*coordinates\s*=\s*cls\._center_to_start_node\("),
    dict(name="deflection target flip",
         rx=r"^(?P<indent>[ \t]*)if has_permuted:[ \t]*\n(?:.*\n)*?[ \t]*deflection\s*=\s*deflection_flip[ \t]*\n",
         build=_edit_raw_target, done=r"^[ \t]*if has_flipped:"),
    dict(name="return xy_transform",
         rx=r"return cls\(\s*\n\s*coordinates\s*=\s*coordinates\s*,\s*\n\s*element_1d\s*=\s*element_1d_df\s*,(?:.*\n)*?(?P<indent>[ \t]*)deflection\s*=\s*deflection,?[ \t]*\n",
         build=_edit_raw_return, done=r"xy_transform\s*=\s*cls\._get_xy_transform\("),
    dict(name="methods _fix_y_direction / _get_xy_transform",
         rx=r"^(?P<indent>[ \t]*)@classmethod[ \t]*\n[ \t]*def _center_to_start_node\(",
         build=_edit_raw_methods, done=r"def _fix_y_direction\((?:.*\n)*?.*def _get_xy_transform\("),
]

EDITS = {
    "raw": RAW_EDITS,
    "raw_df": RAW_EDITS + [
        dict(name="side fix from_files (filltime= -> deflection=)",
             rx=r"^(?P<indent>[ \t]*)filltime\s*=\s*deflection\s*,",
             build=_edit_side_bug, done=None, optional=True),
    ],
    "dataset": [
        dict(name="field xy_transform",
             rx=r'^(?P<indent>[ \t]*)runner_coordinates\s*:.*=\s*None[ \t]*\n',
             build=_edit_dataset_field, done=r"^[ \t]*xy_transform\s*:"),
        dict(name="from_rawdata passes xy_transform",
             rx=r"^(?P<indent>[ \t]*)node_deflection\s*=\s*deflection\s*,?[ \t]*\n",
             build=_edit_dataset_return, done=r"xy_transform\s*=\s*(?:getattr\(\s*raw_data|raw_data\.xy_transform)"),
    ],
    "model": [
        dict(name="predict_to_df back-rotation (PhoneDeflectionPredictor)",
             rx=(r"^(?P<indent>[ \t]*)pred\s*=\s*self\.predict\(\s*params\s*=\s*params\s*,\s*batch\s*=\s*batch\s*\)[ \t]*\n"
                 r"[ \t]*index\s*=\s*batch\.node_raw_idx[ \t]*\n(?:[ \t]*\n)*"
                 r"(?P<tail>[ \t]*pred_df\s*=\s*pd\.DataFrame\(\s*data\s*=\s*pred\s*,\s*index\s*=\s*index\s*,\s*"
                 r"columns\s*=\s*\[\s*'X'\s*,\s*'Y'\s*,\s*'Z'\s*\]\s*\))"),
             build=_edit_predict_to_df, done=r"getattr\(\s*batch\s*,\s*'xy_transform'"),
    ],
}


# ----------------------------------------------------------------------------------
# Locate / patch
# ----------------------------------------------------------------------------------
def find_package(path: Path) -> Path:
    """Return the `injection_simulation` folder."""
    path = path.expanduser().resolve()
    if not path.is_dir():
        sys.exit(f"ERROR: expected a folder, got: {path}")
    if path.name == "injection_simulation" and (path / FILES["model"]).is_file():
        return path
    candidates = [p.parent.parent for p in path.rglob("model.py")
                  if p.parent.name == "src" and p.parent.parent.name == "injection_simulation"]
    if not candidates:
        sys.exit(f"ERROR: injection_simulation/src/model.py not found under {path}")
    if len(candidates) > 1:
        listing = "\n  ".join(str(c) for c in candidates)
        sys.exit(f"ERROR: several copies of injection_simulation found, pass the folder directly:\n  {listing}")
    return candidates[0]


def _refuse(reason: str) -> None:
    sys.exit(
        f"ERROR: {reason}\n"
        "The files differ from the shipped version. Nothing was changed.\n"
        "Please apply the change manually (see the patch instructions)."
    )


def _is_done(edit, source: str) -> bool:
    if edit.get("optional"):
        return not re.search(edit["rx"], source, M)
    return bool(re.search(edit["done"], source, M))


def patch_source(key: str, source: str) -> str:
    for edit in EDITS[key]:
        if _is_done(edit, source):
            continue
        matches = list(re.finditer(edit["rx"], source, M))
        if len(matches) != 1:
            _refuse(f"{FILES[key].name}: expected exactly 1 anchor for '{edit['name']}', found {len(matches)}.")
        m = matches[0]
        if "after" in edit:
            before = list(re.finditer(edit["after"], source[: m.start()], M))
            if len(before) != 1:
                _refuse(f"{FILES[key].name}: the call to _center_to_start_node was not found right before "
                        "merge_with_coordinates.")
        source = source[: m.start()] + edit["build"](m) + source[m.end():]
    return source


def apply_patch(package: Path, dry_run: bool) -> bool:
    """Return True if the files were (or would be) modified."""
    plan = {}
    states = []
    for key, rel in FILES.items():
        target = package / rel
        if not target.is_file():
            sys.exit(f"ERROR: file not found: {target}")
        raw = target.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"
        source = raw.replace("\r\n", "\n")
        states += [_is_done(e, source) for e in EDITS[key] if not e.get("optional")]
        plan[key] = (target, newline, source)

    if all(states):
        print("Already patched (the fix is present in all 4 files).")
        return False
    if any(states):
        _refuse("the fix is only partly present (some of the changes are missing).")

    patched = {}
    for key, (target, newline, source) in plan.items():
        new = patch_source(key, source)
        try:
            compile(new, str(target), "exec")
        except SyntaxError as e:
            sys.exit(f"ERROR: patched {target.name} would not compile ({e}). Nothing was changed.")
        patched[key] = new

    if dry_run:
        for key, (target, _, source) in plan.items():
            print(f"[dry-run] Would patch: {target}")
            diff = difflib.unified_diff(source.splitlines(), patched[key].splitlines(),
                                        fromfile="before", tofile="after", lineterm="", n=1)
            for line in list(diff)[2:]:
                print("    " + line)
        return True

    backups = {key: plan[key][0].with_name(plan[key][0].name + BACKUP_SUFFIX) for key in plan}
    existing = [str(b) for b in backups.values() if b.exists()]
    if existing:
        sys.exit("ERROR: backup already exists, remove or rename it first. Nothing was changed.\n  "
                 + "\n  ".join(existing))

    for key, (target, newline, _) in plan.items():
        shutil.copy2(target, backups[key])
    for key, (target, newline, _) in plan.items():
        target.write_bytes(patched[key].replace("\n", newline).encode("utf-8"))
        print(f"Patched: {target}")
        print(f"Backup:  {backups[key]}")
    return True


# ----------------------------------------------------------------------------------
# Self-check
# ----------------------------------------------------------------------------------
def import_modules(package: Path) -> dict:
    sys.path.insert(0, str(package.parent))
    return {key: importlib.import_module(name) for key, name in MODULES.items()}


def _rot(xy, k: int):
    """Rotate (n, 2) points / vectors by k quarter turns around the origin (exact)."""
    x, y = xy[:, 0], xy[:, 1]
    return [lambda: (x, y), lambda: (-y, x), lambda: (-x, -y), lambda: (y, -x)][k]()


def _synthetic_part(np, pd, center_y: float):
    """Bar-shaped product (20 x 60 mm) with an asymmetric bump, start node at the origin,
    and a deflection field attached to the part."""
    rng = np.random.default_rng(0)
    bar = np.column_stack([rng.uniform(-0.010, 0.010, 3000),
                           rng.uniform(center_y - 0.030, center_y + 0.030, 3000),
                           rng.uniform(-0.002, 0.000, 3000)])
    bump = np.column_stack([rng.uniform(-0.010, -0.004, 300),
                            rng.uniform(center_y + 0.020, center_y + 0.030, 300),
                            rng.uniform(0.000, 0.003, 300)])
    xyz = np.vstack([bar, bump])
    defl = np.column_stack([1e-5 * xyz[:, 1] / 0.03, -2e-5 * xyz[:, 0] / 0.01, 3e-5 * np.ones(len(xyz))])
    node_ids = np.arange(len(xyz)) + 1
    coordinates = pd.DataFrame(xyz, columns=["X", "Y", "Z"], index=pd.Index(node_ids, name="NodeIndex"))
    edges = pd.DataFrame(node_ids.reshape(-1, 4), columns=["Node1", "Node2", "Node3", "Node4"])
    return coordinates, edges, defl


def _check_raw_class(np, pd, cls, entry: str) -> list:
    errors = []
    name = cls.__module__.rsplit(".", 1)[-1]

    # Code order inside the loader
    src = inspect.getsource(getattr(cls, entry))
    i_center, i_fix, i_merge = (src.find("_center_to_start_node("), src.find("_fix_y_direction("),
                                src.find("merge_with_coordinates("))
    if not (hasattr(cls, "_fix_y_direction") and hasattr(cls, "_get_xy_transform")
            and 0 <= i_center < i_fix < i_merge):
        return [f"{name}: _fix_y_direction missing or not called between _center_to_start_node "
                "and merge_with_coordinates"]
    if not (src.find("deflection_flip") < src.find("has_flipped:") and "xy_transform=" in src):
        errors.append(f"{name}: deflection target flip or xy_transform missing in {entry}()")

    # Same part rotated by 0/90/180/270 degrees -> identical coordinates and deflection target,
    # and T brings the target back to the axes of each rotated input.
    coordinates, edges, defl = _synthetic_part(np, pd, center_y=0.040)
    coords_out, defl_out = [], []
    for k in range(4):
        c_in = coordinates.copy()
        c_in["X"], c_in["Y"] = _rot(coordinates[["X", "Y"]].values, k)
        d_in = defl.copy()
        d_in[:, 0], d_in[:, 1] = _rot(defl[:, :2], k)

        c, has_permuted = cls._check_xy(coordinates_df=c_in)
        c, has_flipped = cls._fix_y_direction(coordinates_df=c, edges_df=edges)
        T = cls._get_xy_transform(has_permuted=has_permuted, has_flipped=has_flipped)

        if np.abs(c[["X", "Y"]].values - c_in[["X", "Y"]].values @ T.T).max() > 1e-12:
            errors.append(f"{name}: xy_transform does not match the coordinate change ({k * 90} deg)")
        d = d_in.copy()
        d[:, :2] = d_in[:, :2] @ T.T                     # processed target
        back = d.copy()
        back[:, :2] = d[:, :2] @ T                       # what predict_to_df does
        if np.abs(back - d_in).max() > 1e-15:
            errors.append(f"{name}: back-rotation does not recover the input axes ({k * 90} deg)")
        coords_out.append(c[["X", "Y", "Z"]].values)
        defl_out.append(d)
    if max(np.abs(c - coords_out[0]).max() for c in coords_out[1:]) > 1e-12:
        errors.append(f"{name}: rotated copies give different coordinates after preprocessing")
    if max(np.abs(d - defl_out[0]).max() for d in defl_out[1:]) > 1e-15:
        errors.append(f"{name}: rotated copies give different deflection targets after preprocessing")

    # Part centred on the start node: unchanged, not flipped, with a warning
    coordinates, edges, _ = _synthetic_part(np, pd, center_y=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, has_flipped = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)
    if not caught or has_flipped or not np.array_equal(out.values, coordinates.values):
        errors.append(f"{name}: ambiguous part: expected unchanged coordinates and a warning")
    return errors


def self_check(package: Path) -> bool:
    try:
        import numpy as np
        import pandas as pd
        mods = import_modules(package)
    except Exception as e:  # noqa: BLE001
        print(f"Self-check SKIPPED: could not import the modules ({type(e).__name__}: {e}).")
        print("Run this script with the project's Python environment to verify the patch.")
        return False

    errors = []
    errors += _check_raw_class(np, pd, mods["raw"].RawDataForPhoneDeflection, "from_files")
    raw_df = mods["raw_df"].RawDataForPhoneDeflection
    errors += _check_raw_class(np, pd, raw_df, "_processing")
    if re.search(r"^[ \t]*filltime\s*=", inspect.getsource(raw_df.from_files), M):
        errors.append("RawDataForPhoneDeflection_df.from_files still passes filltime=")

    ds_cls = mods["dataset"].DataSetPhoneDeflection
    if "xy_transform" not in ds_cls._fields or "xy_transform" not in inspect.getsource(ds_cls.from_rawdata):
        errors.append("DataSetPhoneDeflection: xy_transform field missing or not filled in from_rawdata()")

    # predict_to_df: X / Y rotated back with the stored matrix, Z unchanged; no matrix -> unchanged
    predictor = mods["model"].PhoneDeflectionPredictor
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(50, 3))
    T = np.array([[0., -1.], [1., 0.]])
    fake_self = types.SimpleNamespace(predict=lambda params, batch: pred)
    out = predictor.predict_to_df(fake_self, params=None,
                                  batch=types.SimpleNamespace(node_raw_idx=np.arange(50), xy_transform=T))
    want = pred.copy()
    want[:, :2] = pred[:, :2] @ T
    plain = predictor.predict_to_df(fake_self, params=None,
                                    batch=types.SimpleNamespace(node_raw_idx=np.arange(50), xy_transform=None))
    if np.abs(out[["X", "Y", "Z"]].values - want).max() > 1e-12 or not np.allclose(plain.values, pred):
        errors.append("PhoneDeflectionPredictor.predict_to_df: X / Y are not rotated back correctly")

    for e in errors:
        print("  " + e)
    if errors:
        print("Self-check FAILED")
        return False
    print("Self-check PASSED: 0/90/180/270 degree rotations give identical inputs, "
          "deflection returned in original axes")
    return True


# ----------------------------------------------------------------------------------
# Optional: compare real sample folders (same part, different rotations)
# ----------------------------------------------------------------------------------
def compare_samples(package: Path, sample_dirs) -> bool:
    import numpy as np
    import pandas as pd
    dataset_cls = import_modules(package)["dataset"].DataSetPhoneDeflection

    loaded = {}
    for d in sample_dirs:
        d = Path(d).expanduser().resolve()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded[d] = dataset_cls.from_sample_dir(sample_dir=str(d),
                                                    load_deflection=(d / "deflection.csv").exists())
        for w in caught:
            if "Y direction kept unchanged" in str(w.message):
                print(f"  WARNING {d.name}: {w.message}")

    ok = True
    ref_dir, ref = next(iter(loaded.items()))
    print(f"Compare (reference: {ref_dir.name})")
    for d, ds in loaded.items():
        line = f"  {d.name}:"
        if d != ref_dir:
            if ds.node_coordinates.shape != ref.node_coordinates.shape or \
                    not np.array_equal(ds.node_raw_idx, ref.node_raw_idx):
                print(f"{line} different mesh (node numbering differs), cannot compare node by node")
                ok = False
                continue
            diff = float(np.abs(ds.node_coordinates - ref.node_coordinates).max())
            status = "OK" if diff < 1e-4 else "DIFFERENT"
            ok &= status == "OK"
            line += f" max coordinate difference {diff:.3g} -> {status}"
            if ds.node_deflection is not None and ref.node_deflection is not None:
                line += (f" | max deflection-target difference {np.abs(ds.node_deflection - ref.node_deflection).max():.3g}"
                         f" (max |deflection| {np.abs(ref.node_deflection).max():.3g})")
        if ds.node_deflection is not None:
            raw = pd.read_csv(d / "deflection.csv", index_col=0)
            raw.index = raw.index.str.replace("N", "").astype(int)
            back = np.array(ds.node_deflection, dtype=float)
            back[:, :2] = back[:, :2] @ np.asarray(ds.xy_transform)
            err = float(np.abs(back - raw.loc[ds.node_raw_idx, ["X", "Y", "Z"]].values).max())
            status = "OK" if err < 1e-12 else "FAILED"
            ok &= status == "OK"
            line += f" | back to original axes: {status}"
        print(line)
    return ok


# ----------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="PhoneDeflection: 180-degree consistency and original-axes output.")
    parser.add_argument("path", type=Path, help="project folder or the injection_simulation folder")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="show what would change, modify nothing")
    group.add_argument("--check-only", action="store_true", help="only run the self-check")
    parser.add_argument("--compare", nargs="+", metavar="SAMPLE_DIR",
                        help="sample folders of the same part in different rotations, to compare after the self-check")
    args = parser.parse_args()

    package = find_package(args.path)
    print(f"Target:  {package}")

    if not args.check_only:
        apply_patch(package, dry_run=args.dry_run)
        if args.dry_run:
            return

    ok = self_check(package)
    if ok and args.compare:
        if len(args.compare) < 2:
            sys.exit("ERROR: --compare needs at least 2 sample folders")
        ok = compare_samples(package, args.compare)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
