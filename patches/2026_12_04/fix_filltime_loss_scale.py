#!/usr/bin/env python3
"""
Patch: fix the output scaling in the training loss of PhoneFilltimePredictor (model.py)

Problem
-------
`PhoneFilltimePredictor.loss_fn()` takes the raw network output from `_apply_fn()`
(no scaling), but `mse()` divides that raw output by `scaler` again. The scaler
then cancels out, so training teaches the network to output the fill time itself,
while `predict()` multiplies the output by `scaler` (0.1). A model trained this way
predicts values 10 times too small.

Fix
---
In `mse()`, only the ground truth is divided by `scaler`; the raw prediction is
left unchanged (it is already in normalised units). This matches the clamp-force
and deflection predictors. Inference (`predict()`) is not changed.

Usage
-----
    python fix_filltime_loss_scale.py <path>              # apply the patch, then run the self-check
    python fix_filltime_loss_scale.py <path> --dry-run    # show what would change, modify nothing
    python fix_filltime_loss_scale.py <path> --check-only # only run the self-check

<path> can be the file model.py itself, or any folder that contains it
(e.g. the project root or the `injection_simulation` folder).

A backup of the original file is written next to it (*.bak_before_loss_scale_fix).
To revert: copy the backup over model.py.

Requires only the Python standard library to patch. The self-check imports the
patched module, so it needs the project environment (jax, numpy, ...).
"""

import argparse
import importlib
import re
import shutil
import sys
from pathlib import Path

TARGET_NAME = "model.py"
PATCH_TAG = "[PATCH fix_filltime_loss_scale]"
BACKUP_SUFFIX = ".bak_before_loss_scale_fix"

# The 2 original lines in PhoneFilltimePredictor.mse(), matched by content (whitespace-tolerant).
OLD_BLOCK_RE = re.compile(
    r"^(?P<indent>[ \t]*)runner_pred\s*=\s*runner_pred\s*\*\s*\(\s*1\s*/\s*self\.scaler\s*\)[ \t]*\n"
    r"[ \t]*prod_pred\s*=\s*prod_pred\s*\*\s*\(\s*1\s*/\s*self\.scaler\s*\)[ \t]*\n",
    re.MULTILINE,
)

NEW_BLOCK = [
    "# {tag} pred is the raw network output (from _apply_fn), already in normalised",
    "# units: only the ground truth is divided by the scaler.",
    "# Previous (wrong) logic, kept for reference:",
    "# runner_pred = runner_pred * (1/self.scaler)",
    "# prod_pred = prod_pred * (1/self.scaler)",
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
    matches = list(OLD_BLOCK_RE.finditer(source))
    if len(matches) != 1:
        sys.exit(
            f"ERROR: expected exactly 1 occurrence of the original code block, found {len(matches)}.\n"
            "The file differs from the shipped version. Nothing was changed.\n"
            "Please apply the change manually (see the patch instructions)."
        )

    m = matches[0]
    indent = m.group("indent")
    new_block = "".join(f"{indent}{line.format(tag=PATCH_TAG)}\n" for line in NEW_BLOCK)
    return source[: m.start()] + new_block + source[m.end():]


def apply_patch(target: Path, dry_run: bool) -> bool:
    """Return True if the file was (or would be) modified."""
    raw = target.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    source = raw.replace("\r\n", "\n")

    if PATCH_TAG in source:
        print(f"Already patched (the fix is present): {target}")
        return False

    patched = patch_source(source)

    try:
        compile(patched, str(target), "exec")
    except SyntaxError as e:
        sys.exit(f"ERROR: patched file would not compile ({e}). Nothing was changed.")

    if dry_run:
        print(f"[dry-run] Would patch: {target}")
        print("[dry-run] The 2 lines in PhoneFilltimePredictor.mse() become:")
        for line in NEW_BLOCK:
            print("    " + line.format(tag=PATCH_TAG))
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
# Self-check: a raw output equal to gt / scaler is exactly what predict() turns back
# into gt, so its loss must be 0. A raw output equal to gt (10x too small after
# predict()) must give a large loss.
# ----------------------------------------------------------------------------------
def import_predictor_class(target: Path):
    parents = target.parents
    if tuple(p.name for p in reversed(parents[:2])) != MODULE_PARTS:
        raise ImportError(f"unexpected folder layout around {target}")
    sys.path.insert(0, str(parents[2]))
    sys.path.insert(1, str(parents[3]))
    module = importlib.import_module(".".join(MODULE_PARTS + (target.stem,)))
    return module.PhoneFilltimePredictor


def self_check(target: Path) -> bool:
    import numpy as np

    try:
        cls = import_predictor_class(target)
    except Exception as e:  # noqa: BLE001
        print(f"Self-check SKIPPED: could not import the module ({type(e).__name__}: {e}).")
        print("Run this script with the project's Python environment to verify the patch.")
        return False

    predictor = cls(model=None)  # mse() does not use the network
    s = predictor.scaler

    rng = np.random.default_rng(0)
    gt = (rng.uniform(0.0, 0.5, size=(200, 1)), rng.uniform(0.3, 0.6, size=(3000, 1)))

    loss_right = float(predictor.mse(pred=(gt[0] / s, gt[1] / s), gt=gt))
    loss_wrong = float(predictor.mse(pred=gt, gt=gt))

    print(f"  loss for raw output = gt / scaler (correct after predict()): {loss_right:.6f}")
    print(f"  loss for raw output = gt          (10x too small)          : {loss_wrong:.6f}")

    if loss_right < 1e-6 and loss_wrong > 1e-2:
        print("Self-check PASSED: the loss trains the network to the scale predict() expects")
        return True
    print("Self-check FAILED: the loss and predict() use different scales")
    return False


# ----------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Fix the output scaling in PhoneFilltimePredictor's training loss.")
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
