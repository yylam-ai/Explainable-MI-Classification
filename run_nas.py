#!/usr/bin/env python3
"""Run selected NAS searches on an existing run's verified fold-local features."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common import (ROOT, file_digest, fold_identity, load_config, split_audit,
                    split_fold_frames, write_json)
from devices import training_device
from inputs import build_catalog
from nas import search
from paths import load_catalog
from progress import is_complete
from stages import (load_features, required_searches, update_status,
                    validate_prerequisites)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True, help="Existing detector training run")
    parser.add_argument("--kinds", nargs="+", choices=("gnn",), default=["gnn"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--check", action="store_true", help="Verify inputs and prerequisites without training or writing")
    args = parser.parse_args(argv)
    if len(set(args.folds)) != len(args.folds) or len(set(args.kinds)) != len(args.kinds):
        parser.error("Specify each fold and search kind once")
    output = args.resume.resolve()
    config = load_config(output / "config.json")
    available = set(required_searches(config).values())
    if not set(args.kinds) <= available:
        parser.error(f"Requested search is not configured in this run; available: {sorted(available)}")
    if config["threads"] < 1 or config["workers"] < 0:
        parser.error("threads must be positive and workers nonnegative")
    if config["nas"]["max_trials"] is not None and config["nas"]["max_trials"] < 1:
        parser.error("nas.max_trials must be positive or null")
    torch.set_num_threads(config["threads"])
    for relative, digest in json.loads((output / "source_hashes.json").read_text()).items():
        if file_digest(ROOT / relative) != digest:
            raise ValueError(f"Source changed since run: {relative}")
    if file_digest(output / "splits.csv") != file_digest(config["split_csv"]):
        raise ValueError("Saved/current split differs from the original run")
    subjects = pd.read_csv(output / "splits.csv")
    split_audit(subjects)
    if build_catalog(subjects, config) != load_catalog(output):
        raise ValueError("Resume inputs differ from original run")
    validate_prerequisites(output, args.folds, config, "nas")
    # Check every selected fold before starting any expensive candidate fitting.
    for fold in args.folds:
        identity = fold_identity(subjects, fold, output / "splits.csv")
        folder = output / f"fold_{fold}"
        if json.loads((folder / "fold_manifest.json").read_text()) != identity:
            raise ValueError(f"Fold identity changed: {folder}")
        features, _, _ = load_features(folder, identity)
        del features
        for kind in args.kinds:
            done = is_complete(folder / "nas" / kind, fold=fold, kind=kind)
            print(f"Fold {fold} NAS {kind}: {'complete; will skip' if done else 'pending/resumable'}; "
                  f"features and detector hashes verified; device={training_device(config, 'nas', kind)}",
                  flush=True)
    if args.check:
        print("Checks passed. No training started.", flush=True)
        return output
    try:
        for fold in args.folds:
            folder = output / f"fold_{fold}"
            identity = fold_identity(subjects, fold, output / "splits.csv")
            frames = split_fold_frames(subjects, fold)
            features, scaler, manifest = load_features(folder, identity)
            for kind in args.kinds:
                location = folder / "nas" / kind
                if is_complete(location, fold=fold, kind=kind):
                    print(f"Fold {fold} NAS {kind} already complete; skipping", flush=True)
                    continue
                write_json(location / "launcher.json", dict(
                    source=str(Path(__file__).relative_to(ROOT)), sha256=file_digest(__file__),
                    fold=fold, kind=kind))
                search(kind, frames, features, scaler, manifest, config, location,
                       training_device(config, "nas", kind))
                update_status(output, config)
            del features
    finally:
        update_status(output, config)
    return output


if __name__ == "__main__":
    main()
