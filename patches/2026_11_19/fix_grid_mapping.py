#!/usr/bin/env python3
"""
Patch: fix product -> grid mapping in DataSetPhoneFillTimeFull.subsample_product_nodes()

Problem
-------
In `subsample_product_nodes`, the subsampled node list `idx_sub` puts the linker
(gate) nodes first, so it is NOT sorted. The product->grid links were built with
`np.searchsorted` on a sorted selection, which mixes two different orderings.
As a result, product nodes (including the gate nodes) are linked to the wrong
grid cells, and the prediction depends on the mesh node numbering.

Fix
---
Each subsampled node k is linked directly to the grid cell of idx_sub[k]:

    sub_product_id_senders = np.arange(len(idx_sub))
    sub_grid_id_receivers  = self.grid_id_receivers[_pos]   # _pos = position of idx_sub in product_id_senders

Usage
-----
    python fix_grid_mapping.py <path>              # apply the patch, then run the self-check
    python fix_grid_mapping.py <path> --dry-run    # show what would change, modify nothing
    python fix_grid_mapping.py <path> --check-only # only run the self-check

<path> can be the file DataSetPhoneFilltimeFull.py itself, or any folder that
contains it (e.g. the project root or the `injection_simulation` folder).

A backup of the original file is written next to it (*.bak_before_grid_fix).
To revert: copy the backup over DataSetPhoneFilltimeFull.py.

Requires only the Python standard library to patch. The self-check imports the
patched module, so it needs the project environment (numpy, scipy, ...).
"""

import argparse
import importlib
import re
import shutil
import sys
from pathlib import Path

TARGET_NAME = "DataSetPhoneFilltimeFull.py"
PATCH_TAG = "[PATCH fix_grid_mapping]"
BACKUP_SUFFIX = ".bak_before_grid_fix"

# The 4 original lines, matched by content (whitespace-tolerant), at the start of a line.
OLD_BLOCK_RE = re.compile(
    r"^(?P<indent>[ \t]*)_prod_senders_select\s*=\s*np\.isin\(\s*self\.product_id_senders\s*,\s*idx_sub\s*\)[ \t]*\n"
    r"[ \t]*prod_id_senders_select_sub\s*=\s*self\.product_id_senders\[\s*_prod_senders_select\s*\][ \t]*\n"
    r"[ \t]*sub_product_id_senders\s*=\s*np\.searchsorted\(\s*prod_id_senders_select_sub\s*,\s*idx_sub\s*\)[ \t]*\n"
    r"[ \t]*sub_grid_id_receivers\s*=\s*self\.grid_id_receivers\[\s*_prod_senders_select\s*\][ \t]*\n",
    re.MULTILINE,
)

# The fixed logic, active (not commented): the file already contains the fix, e.g. applied by hand.
FIXED_RE = re.compile(r"^[ \t]*sub_product_id_senders\s*=\s*np\.arange\(\s*len\(\s*idx_sub\s*\)\s*\)", re.MULTILINE)

NEW_BLOCK = [
    "# {tag} idx_sub is NOT sorted (linkers first): link local node k <-> grid of idx_sub[k].",
    "# Previous (wrong) logic, kept for reference:",
    "# _prod_senders_select = np.isin(self.product_id_senders,idx_sub)",
    "# prod_id_senders_select_sub = self.product_id_senders[_prod_senders_select]",
    "# sub_product_id_senders= np.searchsorted(prod_id_senders_select_sub,idx_sub)",
    "# sub_grid_id_receivers = self.grid_id_receivers[_prod_senders_select]",
    "_sorter = np.argsort(self.product_id_senders)",
    "_pos = _sorter[np.searchsorted(self.product_id_senders, idx_sub, sorter=_sorter)]",
    "assert np.array_equal(self.product_id_senders[_pos], idx_sub), \"Each product node must have exactly one grid link\"",
    "sub_product_id_senders = np.arange(len(idx_sub))",
    "sub_grid_id_receivers = self.grid_id_receivers[_pos]",
]

# The module path relative to the folder that must be on sys.path for imports to work.
MODULE_PARTS = ("injection_simulation", "src", "pkg_module_tuple", "DataSet", "PhoneFillTime")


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
        if p.parent.name == "PhoneFillTime" and p.parent.parent.name == "DataSet"
    ]
    if not candidates:
        sys.exit(f"ERROR: {TARGET_NAME} not found under {path}")
    if len(candidates) > 1:
        listing = "\n  ".join(str(c) for c in candidates)
        sys.exit(f"ERROR: several copies of {TARGET_NAME} found, pass the file path directly:\n  {listing}")
    return candidates[0]


def patch_source(source: str) -> str:
    """Return the patched source. Exit with a clear message if the patch cannot be applied safely."""
    if PATCH_TAG in source:
        return source  # already patched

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

    if PATCH_TAG in source or (FIXED_RE.search(source) and not OLD_BLOCK_RE.search(source)):
        print(f"Already patched (the fix is present): {target}")
        return False

    patched = patch_source(source)

    try:
        compile(patched, str(target), "exec")
    except SyntaxError as e:
        sys.exit(f"ERROR: patched file would not compile ({e}). Nothing was changed.")

    if dry_run:
        print(f"[dry-run] Would patch: {target}")
        print("[dry-run] New code block:")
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
# Self-check: run subsample_product_nodes() on a synthetic mesh where the gates are NOT
# the lowest product indices (the case that triggered the bug) and verify every
# subsampled node is linked to its own grid cell.
# ----------------------------------------------------------------------------------
def import_dataset_class(target: Path):
    parents = target.parents
    if tuple(p.name for p in reversed(parents[:5])) != MODULE_PARTS:
        raise ImportError(f"unexpected folder layout around {target}")
    sys.path.insert(0, str(parents[5]))
    module = importlib.import_module(".".join(MODULE_PARTS + (target.stem,)))
    return module.DataSetPhoneFillTimeFull


def self_check(target: Path) -> bool:
    import numpy as np

    try:
        cls = import_dataset_class(target)
    except Exception as e:  # noqa: BLE001
        print(f"Self-check SKIPPED: could not import the module ({type(e).__name__}: {e}).")
        print("Run this script with the project's Python environment to verify the patch.")
        return False

    n_nodes, n_sub, n_grid = 500, 120, 1800
    total_wrong = 0

    for seed in range(5):
        rng = np.random.default_rng(seed)
        np.random.seed(seed)  # subsample_product_nodes uses np.random

        # Gates spread over low, middle and high indices
        linker_idx = np.sort(rng.choice(n_nodes, size=6, replace=False))
        linker_idx[-1] = n_nodes - 1

        grid_of_node = rng.integers(0, n_grid, size=n_nodes)
        raw_idx = np.arange(n_nodes) * 7 + 1000

        fields = dict.fromkeys(cls._fields)
        fields.update(
            product_coordinates=rng.random((n_nodes, 3)),
            product_distance=rng.random(n_nodes),
            product_linker_features=rng.random((n_nodes, 2)),
            product_raw_idx=raw_idx,
            grid_coordinates=rng.random((n_grid, 3)),
            grid_density=np.bincount(grid_of_node, minlength=n_grid),
            product_id_senders=np.arange(n_nodes),
            grid_id_receivers=grid_of_node,
            linker_run_prod_idx=np.stack([np.arange(6), linker_idx], axis=-1),
        )
        sub = cls(**fields).subsample_product_nodes(n_prodcut_nodes=n_sub, k_nn_edges=5)

        senders = np.asarray(sub.product_id_senders)
        receivers = np.asarray(sub.grid_id_receivers)
        if len(senders) != n_sub or len(np.unique(senders)) != n_sub:
            print(f"  seed {seed}: each subsampled node should have exactly one grid link")
            total_wrong += n_sub
            continue

        got = np.empty(n_sub, dtype=int)
        got[senders] = receivers
        node_of_local = (np.asarray(sub.product_raw_idx) - 1000) // 7
        want = grid_of_node[node_of_local]
        total_wrong += int((got != want).sum())

    if total_wrong == 0:
        print("Self-check PASSED: wrong grid links: 0")
        return True
    print(f"Self-check FAILED: wrong grid links: {total_wrong} / {5 * n_sub}")
    return False


# ----------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Fix product->grid mapping in subsample_product_nodes().")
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
