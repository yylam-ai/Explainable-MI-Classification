"""Re-evaluate saved detector checkpoints on their frozen test subjects."""
import argparse
import json
from pathlib import Path
from common import VIEWS, choose_device, file_digest, write_json, load_config
from paths import load_catalog
from inputs import build_catalog
from detector import FrameDataset, make_detector, epoch
import pandas as pd
import torch
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.run / "config.json", for_training=False)
    torch.set_num_threads(config["threads"])
    subjects = pd.read_csv(args.run / "splits.csv")
    catalog = build_catalog(subjects, config)
    if catalog != load_catalog(args.run):
        raise ValueError("Source videos/annotations differ from training run")
    device = choose_device(args.device)
    rows = []
    for fold in args.folds:
        for view in VIEWS:
            path = args.run / f"fold_{fold}/detectors/{view}/best_model.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            manifest = checkpoint["fold_manifest"]
            if manifest["fold"] != fold or checkpoint["view"] != view:
                raise ValueError("Detector checkpoint identity mismatch")
            if manifest["data_csv_sha256"] != file_digest(args.run / "splits.csv"):
                raise ValueError("Detector split identity mismatch")
            settings = checkpoint["input_settings"]
            model = make_detector(settings, device, initialize=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            test = FrameDataset(catalog[view], manifest["subjects"]["test"], settings)
            loader = DataLoader(test, batch_size=settings["batch_size"], num_workers=config["workers"])
            metrics = epoch(model, loader, device)
            rows.append(dict(fold=fold, view=view, epoch=checkpoint["epoch"], **metrics))
            print(rows[-1], flush=True)
    # Separate report; never modify original training results or weights.
    write_json(args.run / "detector_reevaluation.json", rows)


if __name__ == "__main__":
    main()
