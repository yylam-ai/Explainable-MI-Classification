"""Render reproducible held-out test examples from completed fold detectors."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

PIPELINE = Path(__file__).resolve().parent.parent
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
from paths import load_catalog
import numpy as np
import pandas as pd
import torch
from common import VIEWS, choose_device, file_digest, write_json
from detector import FrameDataset, make_detector
from inputs import annotation_points, read_cycle
from progress import is_complete


def draw_case(axis, case):
    image = case["image"]
    axis.imshow(image, cmap="gray", origin="upper")
    reference, predicted = case["reference"], case["predicted"]
    for first, second in zip(reference, predicted):
        axis.plot([first[0], second[0]], [first[1], second[1]], color="#eeeeee", alpha=.55, lw=.55)
    axis.plot(reference[:, 0], reference[:, 1], color="#4cf88a", lw=.85, alpha=.85)
    axis.plot(predicted[:, 0], predicted[:, 1], color="#ff5bda", lw=.85, alpha=.85)
    axis.scatter(reference[:, 0], reference[:, 1], marker="o", s=16, facecolors="none",
                 edgecolors="#4cf88a", linewidths=.8, label="Reference")
    axis.scatter(predicted[:, 0], predicted[:, 1], marker="x", s=14, color="#ff5bda",
                 linewidths=.8, label="Prediction")
    axis.set_xlim(-.5, 223.5)
    axis.set_ylim(223.5, -.5)
    axis.set_title(f"Fold {case['fold']} | {case['subject']} | frame {case['frame']}\n"
                   f"Mean point error: {case['mean_error_pixels']:.2f} px | "
                   f"best epoch: {case['best_epoch']}", fontsize=10)
    axis.axis("off")


def render(cases, metrics, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    for view in VIEWS:
        chosen = [case for case in cases if case["view"] == view]
        rows = (len(chosen) + 2) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(10, 4.3 * rows), squeeze=False)
        for axis, case in zip(axes.ravel(), chosen):
            draw_case(axis, case)
            single, single_axis = plt.subplots(figsize=(6, 6))
            draw_case(single_axis, case)
            single_axis.legend(loc="lower center", fontsize=9)
            single.tight_layout()
            single.savefig(output / f"fold_{case['fold']}_{view}_{case['subject']}_frame_{case['frame']:03d}.png", dpi=160)
            plt.close(single)
        for axis in axes.ravel()[len(chosen):]:
            axis.axis("off")
        text_axis = axes.ravel()[-1]
        if len(chosen) < len(axes.ravel()):
            frame = metrics[metrics.view == view]
            text = [f"{view}: test results", "", "All errors are pixels on 224 x 224 images.", ""]
            text += [f"Fold {int(row.fold)}: {row.test_mean_error_pixels:.2f} px, {int(row.test_frames)} annotated frames"
                     for row in frame.itertuples()]
            text += ["", f"Mean across folds: {frame.test_mean_error_pixels.mean():.2f} px", "",
                     "Example selection:", "First test subject alphabetically per fold;",
                     "middle annotated frame. No error-based selection.", "",
                     "Green circles: reference points", "Magenta crosses: predicted points", "Grey lines: corresponding point errors"]
            text_axis.text(.02, .96, "\n".join(text), transform=text_axis.transAxes, va="top", fontsize=10, linespacing=1.5)
        handles = [Line2D([0], [0], color="#28b95d", marker="o", markerfacecolor="none", label="Reference"),
                   Line2D([0], [0], color="#db2aaf", marker="x", label="Prediction")]
        fig.suptitle(f"{view} | Held-out test keypoint detection\n"
                     "Each example uses its own fold's best-validation detector", fontsize=14)
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11)
        fig.tight_layout(rect=(0, .04, 1, .95))
        fig.savefig(output / f"{view}_test_samples.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", default="cpu", help="Device for verifying selected cached predictions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    config = json.loads((run / "config.json").read_text())
    torch.set_num_threads(config["threads"])
    device = choose_device(args.device)
    subjects = pd.read_csv(run / "splits.csv")
    catalog = load_catalog(run)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(__file__).resolve().parent / "results" / run.name / f"samples_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    cases, all_frames, metrics, verification = [], [], [], []
    for fold in args.folds:
        folder = run / f"fold_{fold}"
        feature_dir = folder / "features"
        if not is_complete(feature_dir, fold=fold):
            raise ValueError(f"Missing completed prediction cache: {feature_dir}")
        feature_manifest = json.loads((feature_dir / "fold_manifest.json").read_text())
        with (feature_dir / "predicted_keypoints.pkl").open("rb") as stream:
            cached = pickle.load(stream)
        for view in VIEWS:
            location = folder / "detectors" / view
            if not is_complete(location, fold=fold, view=view):
                raise ValueError(f"Incomplete detector: {location}")
            weight = location / "best_model.pt"
            digest = file_digest(weight)
            if feature_manifest["detector_weights"][view]["sha256"] != digest:
                raise ValueError(f"Prediction cache uses different detector weights: {weight}")
            saved = torch.load(weight, map_location="cpu", weights_only=True)
            manifest, settings = saved["fold_manifest"], saved["input_settings"]
            test_ids = sorted(manifest["subjects"]["test"])
            expected = set(subjects.loc[subjects[f"split_fold_{fold - 1}"] == "test", "SubjectID"])
            if set(test_ids) != expected or saved["view"] != view:
                raise ValueError("Saved checkpoint test membership/view differs from the requested fold")
            test_rows = []
            annotation_maps = {}
            for sid in test_ids:
                item = catalog[view][sid]
                if file_digest(item["annotation"]) != item["annotation_sha256"]:
                    raise ValueError(f"Test annotation changed: {item['annotation']}")
                annotations = annotation_points(item["annotation"], settings["annotation_stride"],
                                                settings["annotation_coordinates"])
                annotation_maps[sid] = annotations
                for index, reference in annotations.items():
                    predicted = cached[view][sid][index]
                    errors = np.linalg.norm(predicted - reference, axis=1)
                    test_rows.append(dict(fold=fold, view=view, subject=sid, frame=index,
                                          mean_error_pixels=float(errors.mean()), max_error_pixels=float(errors.max()),
                                          best_epoch=saved["epoch"]))
            result = json.loads((location / "results.json").read_text())
            mean = float(np.mean([row["mean_error_pixels"] for row in test_rows]))
            recorded = result["test"]["keypoint_error_pixels_224"]
            if len(test_rows) != result["test"]["frames"] or abs(mean - recorded) > .001:
                raise ValueError(f"Cached test metrics disagree with saved evaluation: fold {fold} {view}")
            metrics.append(dict(fold=fold, view=view, best_epoch=saved["epoch"], test_frames=len(test_rows),
                                test_mean_error_pixels=recorded, cached_test_mean_error_pixels=mean,
                                val_mean_error_pixels=result["validation"]["keypoint_error_pixels_224"]))
            all_frames.extend(test_rows)
            sid = test_ids[0]
            assert sid not in manifest["subjects"]["train"] and sid not in manifest["subjects"]["val"]
            indices = sorted(annotation_maps[sid])
            index = indices[len(indices) // 2]
            item = catalog[view][sid]
            if file_digest(item["video"]) != item["video_sha256"]:
                raise ValueError(f"Source test video changed: {item['video']}")
            dataset = FrameDataset(catalog[view], [sid], settings)
            record_index = next(i for i, record in enumerate(dataset.records) if record[1] == index)
            tensor = dataset[record_index][0].unsqueeze(0).to(device)
            model = make_detector(settings, device, initialize=False)
            model.load_state_dict(saved["model_state_dict"])
            model.eval()
            with torch.inference_mode():
                fresh = model(tensor).cpu().numpy()[0] * 224
            predicted = cached[view][sid][index]
            difference = float(np.max(np.abs(fresh - predicted)))
            if difference > .01:
                raise ValueError(f"Reloaded model does not reproduce cached example: {difference} pixels")
            reference = annotation_maps[sid][index]
            raw = read_cycle(item["video"])[index]
            image = np.clip(raw * 255 if raw.max() <= 1 else raw, 0, 255).astype(np.uint8)
            case = dict(fold=fold, view=view, subject=sid, frame=index, best_epoch=saved["epoch"],
                        mean_error_pixels=float(np.linalg.norm(predicted - reference, axis=1).mean()),
                        reference=reference, predicted=predicted, image=image,
                        checkpoint_sha256=digest, checkpoint=str(weight),
                        checkpoint_reload_max_difference_pixels=difference)
            cases.append(case)
            verification.append({key: value for key, value in case.items() if key not in ("reference", "predicted", "image")})
            print(f"Fold {fold} {view}: test mean {recorded:.3f}px; example {sid}, frame {index}, "
                  f"error {case['mean_error_pixels']:.3f}px; checkpoint reload delta {difference:.6f}px", flush=True)
            del model, saved
    table = pd.DataFrame(metrics)
    table.to_csv(output / "fold_test_metrics.csv", index=False)
    pd.DataFrame(all_frames).to_csv(output / "test_frame_errors.csv", index=False)
    table.groupby("view")["test_mean_error_pixels"].agg(["mean", "std"]).to_csv(output / "test_summary.csv")
    render(cases, table, output)
    write_json(output / "sample_manifest.json", dict(
        run=str(run), selection="first alphabetically listed test subject; middle annotated frame per fold/view",
        metric="mean corresponding-keypoint Euclidean distance in 224-pixel image coordinates",
        test_membership_verified=True, cached_metrics_verified=True, checkpoint_reload_verified=True,
        inference_verification_device=str(device), samples=verification,
        frame_count=len(all_frames), script_sha256=file_digest(__file__)))
    print(f"Test sample results: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
