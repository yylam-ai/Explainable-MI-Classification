"""Fold/view detector fitting, validation checkpointing and frozen inference."""
import random
from functools import lru_cache
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from common import cpu_state, save_weights, seed_all, write_json
from inputs import read_cycle, annotation_points
from detector_model import CNN_GCN
from progress import capture_rng, restore_rng, save_progress, load_progress, complete
from devices import device_metadata


@lru_cache(maxsize=4096)
def resized_frame(path, frame, size):
    """Bounded uint8 cache avoids repeatedly unpickling full videos when shuffling."""
    values = read_cycle(path)[frame]
    values = values * 255 if values.max() <= 1 else values
    image = np.repeat(np.clip(values, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR_EXACT)


def augment(image, xy, probability):
    """Native equivalent of strongkeep's flip/affine/brightness recipe.

    Preserve the original flip's reversed contour order. No validation augmentation.
    The no-op branch corresponds to strongkeep's full-size crop alternative.
    """
    if random.random() >= probability:
        return image, xy
    size = image.shape[0]
    if random.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1])
        xy = xy[::-1].copy()
        xy[:, 0] = size - xy[:, 0]
    if random.random() < 0.5:
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), random.uniform(-45, 45),
                                       random.uniform(0.7, 1.3))
        matrix[:, 2] += np.array([random.uniform(-.15, .15), random.uniform(-.15, .15)]) * size
        image = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT)
        xy = np.column_stack([xy, np.ones(len(xy))]) @ matrix.T
    if random.random() < 0.5:
        image = np.clip(image.astype(float) * random.uniform(.8, 1.2) +
                        random.uniform(-.2, .2) * 255, 0, 255).astype(np.uint8)
    return image, xy


class FrameDataset(Dataset):
    def __init__(self, catalog, subjects, settings, annotated=True, training=False):
        self.catalog, self.settings, self.training = catalog, settings, training
        self.records = []
        for sid in subjects:
            item = catalog[sid]
            if annotated:
                points = annotation_points(item["annotation"], settings["annotation_stride"],
                                           settings["annotation_coordinates"])
                self.records.extend((sid, frame, xy) for frame, xy in points.items())
            else:
                self.records.extend((sid, frame, None) for frame in range(item["start"], item["end"] + 1))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sid, frame, xy = self.records[index]
        # Existing processed data is grayscale, in either [0,1] or [0,255].
        size = self.settings["input_size"]
        image = resized_frame(self.catalog[sid]["video"], frame, size)
        target = np.zeros((48, 2), dtype=np.float32) if xy is None else xy.copy() * (size / 224)
        if self.training:
            image, target = augment(image, target, self.settings["augmentation_probability"])
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255
        return tensor.sub(.5).div(.5), torch.tensor(target / size, dtype=torch.float32), sid, frame


def make_detector(settings, device, initialize=True):
    return CNN_GCN(kpt_channels=2, gcn_channels=[16, 32, 32, 48], backbone="mobilenet2",
                   num_kpts=48, is_gpu=device.type != "cpu", device=device,
                   pretrained=settings["pretrained"] and initialize).to(device)


def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    squared, error, count = 0., 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for image, target, _, _ in loader:
            image, target = image.to(device), target.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            prediction = model(image)
            loss = nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite detector loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            squared += loss.item() * len(image)
            error += torch.linalg.vector_norm(prediction - target, dim=-1).mean(1).sum().item() * 224
            count += len(image)
    if not count:
        raise ValueError("Empty detector loader")
    return dict(mse=squared / count, keypoint_error_pixels_224=error / count, frames=count)


def train_detector(catalog, frames, identity, config, view, output, device):
    output.mkdir(parents=True, exist_ok=True)
    settings = config["detector"]
    seed = config["seed"] + identity["fold"] - 1
    progress_path = output / "training_state.pt"
    progress_identity = dict(fold_manifest=identity, view=view, settings=settings, seed=seed,
                             training_device=str(device))
    saved = load_progress(progress_path, progress_identity)
    seed_all(seed)
    loaders = {split: DataLoader(FrameDataset(catalog, frames[split].SubjectID, settings,
                                               training=split == "train"),
                                 batch_size=settings["batch_size"], shuffle=split == "train",
                                 num_workers=config["workers"])
               for split in ("train", "val")}
    model = make_detector(settings, device, initialize=saved is None)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    best_error, stale, history = float("inf"), 0, []
    start = 1
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        best_error, stale, history = saved["best_error"], saved["stale"], saved["history"]
        start = saved["epoch"] + 1
        restore_rng(saved["rng"])
        print(f"Resuming detector fold {identity['fold']} {view} at epoch {start}", flush=True)
    for number in range(start, settings["epochs"] + 1):
        if stale >= settings["patience"]:
            break
        train = epoch(model, loaders["train"], device, optimizer)
        validation = epoch(model, loaders["val"], device)
        score = validation["keypoint_error_pixels_224"]
        history.append(dict(epoch=number, train_mse=train["mse"], **validation))
        if score < best_error:
            best_error, stale = score, 0
            save_weights(output / "best_model.pt", dict(
                **device_metadata(config, "detector"),
                model_state_dict=cpu_state(model), model_name="CNNGCN", view=view,
                model_config=dict(kpt_channels=2, gcn_channels=[16, 32, 32, 48],
                                  backbone="mobilenet2", num_kpts=48),
                input_settings=settings, epoch=number, validation=validation,
                fold_manifest=identity, seed=seed, selection_metric="minimum_val_keypoint_error_pixels_224"))
        else:
            stale += 1
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        save_progress(progress_path, progress_identity, epoch=number,
                      model_state_dict=cpu_state(model), optimizer_state_dict=optimizer.state_dict(),
                      best_error=best_error, stale=stale, history=history, rng=capture_rng())
        print(f"Detector fold {identity['fold']} {view} epoch {number}: val error {score:.4f}px", flush=True)
        if stale >= settings["patience"]:
            break
    checkpoint = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Test annotations are evaluated only after the checkpoint is fixed.
    test_loader = DataLoader(FrameDataset(catalog, frames["test"].SubjectID, settings),
                             batch_size=settings["batch_size"], num_workers=config["workers"])
    test_metrics = epoch(model, test_loader, device)
    result = dict(view=view, fold=identity["fold"], best_epoch=checkpoint["epoch"],
                  **device_metadata(config, "detector"),
                  validation=checkpoint["validation"], test=test_metrics,
                  checkpoint="best_model.pt", metric_aggregation="mean_over_annotated_frames")
    write_json(output / "results.json", result)
    write_json(output / "fold_manifest.json", identity)
    complete(output, dict(fold=identity["fold"], view=view),
             ["best_model.pt", "history.csv", "results.json", "fold_manifest.json"])
    progress_path.unlink(missing_ok=True)
    return model, result


def predict(model, catalog, subjects, config, device):
    """Predict in numeric frame order; retain frame IDs rather than renumbering."""
    loader = DataLoader(FrameDataset(catalog, subjects, config["detector"], annotated=False),
                        batch_size=config["detector"]["batch_size"], num_workers=config["workers"])
    output = {sid: {} for sid in subjects}
    model.eval()
    with torch.no_grad():
        for images, _, ids, indices in loader:
            predictions = model(images.to(device)).cpu().numpy() * 224
            if not np.isfinite(predictions).all():
                raise ValueError("Non-finite predicted keypoints")
            for sid, index, xy in zip(ids, indices.tolist(), predictions):
                output[sid][int(index)] = xy
    return output
