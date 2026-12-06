"""Match the device selection used by each original training entry point."""
import importlib
import torch
from common import choose_device

CLASSIFIER_MODULES = {
    "cnn": "train_time_series.cnn",
    "gnn": "train_time_series.gnn",
    "nasgnn": "train_time_series.nasgnn",
    "nasgnn_mean_pool": "train_time_series.nasgnn",
    "minirocket": "train_time_series.minirocket",
    "multirocket": "train_time_series.multirocket",
}


def device_source(stage, name=None):
    if stage == "detector":
        return "GNN-echo/echo-segmentation/train.py"
    if stage == "nas" and name == "gnn":
        return f"dpnas/main_{name}_temporal.py"
    if stage == "classifier":
        return CLASSIFIER_MODULES[name].replace(".", "/") + ".py"
    raise ValueError(f"Unknown training stage/device source: {stage}, {name}")


def training_device(config, stage, name=None):
    """auto follows the original script; an explicit device remains an override."""
    requested = config.get("device", "auto")
    if requested != "auto":
        return choose_device(requested)
    if stage == "classifier":
        return torch.device(importlib.import_module(CLASSIFIER_MODULES[name]).DEVICE)
    if stage == "nas" and name == "gnn":
        # dpnas/main_gnn_temporal.py deliberately has no MPS branch.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if stage == "detector":
        # The detector prioritizes MPS, then CUDA, then CPU.
        return torch.device("mps" if torch.backends.mps.is_available() else
                            "cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown training stage/device: {stage}, {name}")


def device_metadata(config, stage, name=None):
    return dict(training_device=str(training_device(config, stage, name)),
                device_policy="original_script" if config.get("device", "auto") == "auto" else "explicit_override",
                device_source=device_source(stage, name))
