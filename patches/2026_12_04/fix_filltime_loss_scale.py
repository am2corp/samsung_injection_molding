#!/usr/bin/env python3
"""
Patch: fix the output scaling in the training loss of PhoneFilltimePredictor (model.py)
and make the scaler optional (`use_scaler`).

Problem
-------
`PhoneFilltimePredictor.loss_fn()` takes the raw network output from `_apply_fn()`
(no scaling), but `mse()` divides that raw output by `scaler` again. The scaler
then cancels out, so training teaches the network to output the fill time itself,
while `predict()` multiplies the output by `scaler` (0.1). A model trained this way
predicts values 10 times too small.

Fix
---
In `mse()`, only the ground truth is divided by the scaler; the raw prediction is
left unchanged. In addition, the predictor gets a `use_scaler` option, which applies
to BOTH training and prediction so that the two always use the same scale:

    ij.Model.phone.filltime.from_name(MODEL_NAME)                    # use_scaler=True (default)
    ij.Model.phone.filltime.from_name(MODEL_NAME, use_scaler=False)  # no scaler

    use_scaler=True  : the network learns filltime / 0.1, predict() multiplies by 0.1
    use_scaler=False : the network learns filltime directly, predict() does not scale

Always predict with the same `use_scaler` the parameters were trained with. The
choice is NOT stored in the parameter file.

Usage
-----
    python fix_filltime_loss_scale.py <path>              # apply the patch, then run the self-check
    python fix_filltime_loss_scale.py <path> --dry-run    # show what would change, modify nothing
    python fix_filltime_loss_scale.py <path> --check-only # only run the self-check

<path> can be the file model.py itself, or any folder that contains it
(e.g. the project root or the `injection_simulation` folder).

A file patched with the first version of this script (without `use_scaler`) is
upgraded automatically.

A backup of the original file is written next to it (*.bak_before_loss_scale_fix).
To revert: copy the backup over model.py.

Requires only the Python standard library to patch. The self-check imports the
patched module, so it needs the project environment (jax, numpy, ...).
"""

import argparse
import difflib
import importlib
import re
import shutil
import sys
from pathlib import Path

TARGET_NAME = "model.py"
PATCH_TAG = "[PATCH fix_filltime_loss_scale]"
V2_TAG = "[PATCH fix_filltime_loss_scale v2]"
BACKUP_SUFFIX = ".bak_before_loss_scale_fix"

# Only the body of this class is edited; other predictors have similar code.
CLASS_RE = re.compile(r"^class PhoneFilltimePredictor\(.*?(?=^class |\Z)", re.MULTILINE | re.DOTALL)

# (description, pattern, replacement, expected number of matches), whitespace-tolerant.
EDITS = [
    (
        "use_scaler option",
        re.compile(r"^    scaler[ \t]*=[ \t]*1e-1[ \t]*\n", re.MULTILINE),
        "    scaler=1e-1\n"
        f"    # {V2_TAG} Applies to both training and prediction. Predict with the\n"
        "    # same value the parameters were trained with.\n"
        "    use_scaler: bool = True\n"
        "\n"
        "    @property\n"
        "    def scale(self) -> float:\n"
        "        return self.scaler if self.use_scaler else 1.0\n",
        1,
    ),
    (
        "from_name() / from_path() arguments",
        re.compile(
            r"(?P<last_arg>\]\s*=\s*\"bytearray\"|params_path\s*:\s*tp\.Optional\[str\]\s*=\s*None)"
            r"[ \t]*,?[ \t]*\n    \)[ \t]*:[ \t]*\n"
        ),
        r"\g<last_arg>," "\n        use_scaler: bool = True\n    ):\n",
        2,
    ),
    (
        "from_name() / from_path() return value",
        re.compile(r"^(?P<line>            model=Model\(.*\)),?[ \t]*\n", re.MULTILINE),
        r"\g<line>," "\n            use_scaler=use_scaler,\n",
        2,
    ),
    (
        "_post_process() scaling",
        re.compile(
            r"^(?P<head>        (?P<var>product_predict|runner_predict)\s*=\s*(?P=var)\s*\*\s*)self\.scaler\b",
            re.MULTILINE,
        ),
        r"\g<head>self.scale",
        2,
    ),
    (
        "mse() prediction",
        re.compile(
            # Original lines, optionally commented out below the notes of the first patch version.
            r"^(?:        # \[PATCH fix_filltime_loss_scale\].*\n        # units:.*\n        # Previous.*\n)?"
            r"        (?:# )?runner_pred\s*=\s*runner_pred\s*\*\s*\(\s*1\s*/\s*self\.scaler\s*\)[ \t]*\n"
            r"        (?:# )?prod_pred\s*=\s*prod_pred\s*\*\s*\(\s*1\s*/\s*self\.scaler\s*\)[ \t]*\n",
            re.MULTILINE,
        ),
        f"        # {V2_TAG} pred is the raw network output (from _apply_fn), already in\n"
        "        # the scaled units: only the ground truth is divided by the scale.\n",
        1,
    ),
    (
        "mse() ground truth",
        re.compile(
            r"^(?P<head>        (?:runner|prod)_gt\s*=\s*gt\[[01]\]\.flatten\(\)\s*\*\s*\(\s*1\s*/\s*)self\.scaler\b",
            re.MULTILINE,
        ),
        r"\g<head>self.scale",
        2,
    ),
]

# The module path relative to the folder that must be on sys.path for imports to work.
MODULE_PARTS = ("injection_simulation", "src")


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
        if p.parent.name == "src" and p.parent.parent.name == "injection_simulation"
    ]
    if not candidates:
        sys.exit(f"ERROR: injection_simulation/src/{TARGET_NAME} not found under {path}")
    if len(candidates) > 1:
        listing = "\n  ".join(str(c) for c in candidates)
        sys.exit(f"ERROR: several copies of {TARGET_NAME} found, pass the file path directly:\n  {listing}")
    return candidates[0]


def patch_source(source: str) -> str:
    """Return the patched source. Exit with a clear message if the patch cannot be applied safely."""
    m = CLASS_RE.search(source)
    if m is None:
        sys.exit("ERROR: class PhoneFilltimePredictor not found. Nothing was changed.")

    body = m.group(0)
    for name, pattern, replacement, expected in EDITS:
        body, count = pattern.subn(replacement, body)
        if count != expected:
            sys.exit(
                f"ERROR: {name}: expected exactly {expected} occurrence(s) of the original code, found {count}.\n"
                "The file differs from the shipped version. Nothing was changed.\n"
                "Please apply the change manually (see the patch instructions)."
            )
    return source[: m.start()] + body + source[m.end():]


def apply_patch(target: Path, dry_run: bool) -> bool:
    """Return True if the file was (or would be) modified."""
    raw = target.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    source = raw.replace("\r\n", "\n")

    if V2_TAG in source:
        print(f"Already patched (the fix is present): {target}")
        return False

    upgrading = PATCH_TAG in source  # patched with the first version of this script
    patched = patch_source(source)

    try:
        compile(patched, str(target), "exec")
    except SyntaxError as e:
        sys.exit(f"ERROR: patched file would not compile ({e}). Nothing was changed.")

    if dry_run:
        print(f"[dry-run] Would {'upgrade' if upgrading else 'patch'}: {target}")
        sys.stdout.writelines(
            difflib.unified_diff(
                source.splitlines(keepends=True), patched.splitlines(keepends=True),
                "model.py (current)", "model.py (patched)",
            )
        )
        return True

    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.exists() and upgrading:
        print("Upgrading from the first patch version; the existing backup of the original file is kept.")
    elif backup.exists():
        sys.exit(f"ERROR: backup already exists ({backup}). Remove or rename it first. Nothing was changed.")
    else:
        shutil.copy2(target, backup)

    target.write_bytes(patched.replace("\n", newline).encode("utf-8"))
    print(f"{'Upgraded' if upgrading else 'Patched'}: {target}")
    print(f"Backup:  {backup}")
    return True


# ----------------------------------------------------------------------------------
# Self-check: for both values of use_scaler, the raw network output that gives zero loss
# must be turned back into the ground truth by the prediction step.
# ----------------------------------------------------------------------------------
def import_predictor_class(target: Path):
    parents = target.parents
    if (parents[1].name, parents[0].name) != MODULE_PARTS:
        raise ImportError(f"unexpected folder layout around {target}")
    sys.path.insert(0, str(parents[2]))
    sys.path.insert(1, str(parents[3]))
    module = importlib.import_module(".".join(MODULE_PARTS + (target.stem,)))
    return module.PhoneFilltimePredictor


def self_check(target: Path) -> bool:
    try:
        import numpy as np
        import jax.numpy as jnp

        cls = import_predictor_class(target)
    except Exception as e:  # noqa: BLE001
        print(f"Self-check SKIPPED: could not import the module ({type(e).__name__}: {e}).")
        print("Run this script with the project's Python environment to verify the patch.")
        return False

    if "use_scaler" not in cls._fields:
        print("Self-check FAILED: the patch is not applied (no use_scaler option)")
        return False

    rng = np.random.default_rng(0)
    gt = (
        jnp.asarray(rng.uniform(0.0, 0.5, size=(200, 1))),
        jnp.asarray(rng.uniform(0.3, 0.6, size=(3000, 1))),
    )
    no_edges = np.zeros(0, dtype=int)  # without edges, the runner smoothing changes nothing

    ok = cls(model=None).use_scaler is True  # the default must stay True
    for use_scaler, scale in ((True, cls.scaler), (False, 1.0)):
        predictor = cls(model=None, use_scaler=use_scaler)  # the network itself is not needed
        raw = (gt[0] / scale, gt[1] / scale)
        loss = float(predictor.mse(pred=raw, gt=gt))
        loss_off = float(predictor.mse(pred=(raw[0] * 10, raw[1] * 10), gt=gt))
        pred = predictor._post_process(
            runner_predict=raw[0], product_predict=raw[1],
            runner_senders=no_edges, runner_receivers=no_edges,
        )
        err = max(float(jnp.abs(p - g).max()) for p, g in zip(pred, gt))
        print(f"  use_scaler={use_scaler!s:5}: loss={loss:.6f}, prediction error={err:.6f}, loss if 10x off={loss_off:.3f}")
        ok = ok and loss < 1e-5 and err < 1e-5 and loss_off > 1e-2

    if ok:
        print("Self-check PASSED: training and prediction use the same scale, with and without the scaler")
    else:
        print("Self-check FAILED: training and prediction use different scales")
    return ok


# ----------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fix the output scaling in PhoneFilltimePredictor's training loss and add the use_scaler option."
    )
    parser.add_argument("path", type=Path, help=f"{TARGET_NAME} or a folder containing it")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="show what would change, modify nothing")
    group.add_argument("--check-only", action="store_true", help="only run the self-check")
    args = parser.parse_args()

    target = find_target(args.path)
    print(f"Target:  {target}")

    if not args.check_only:
        apply_patch(target, dry_run=args.dry_run)
        if args.dry_run:
            return

    ok = self_check(target)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
