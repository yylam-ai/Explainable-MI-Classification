"""Atomic progress checkpoints and completion records for independently run stages."""
from pathlib import Path
import json
import random
import numpy as np
import torch
from common import file_digest, plain, save_weights, write_json


def capture_rng():
    numpy = np.random.get_state()
    state = dict(python=random.getstate(), numpy=dict(
        generator=numpy[0], keys=numpy[1].tolist(), position=numpy[2],
        has_gauss=numpy[3], cached_gaussian=numpy[4]), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy["generator"], np.asarray(numpy["keys"], dtype=np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())


def save_progress(path, identity, **state):
    save_weights(path, dict(progress_version=1, identity=plain(identity), **state))


def load_progress(path, identity):
    path = Path(path)
    if not path.exists():
        return None
    # Progress is a trusted local artifact, including sklearn/Rocket or NAS tables.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("progress_version") != 1 or state.get("identity") != plain(identity):
        raise ValueError(f"Progress identity differs from the requested training: {path}")
    return state


def complete(output, metadata, files):
    output = Path(output)
    write_json(output / "completion.json", dict(
        **metadata, artifacts={name: file_digest(output / name) for name in files}))


def is_complete(output, **expected):
    output = Path(output)
    marker = output / "completion.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"Completion identity mismatch for {key}: {marker}")
    if not saved.get("artifacts"):
        raise ValueError(f"Completion record lacks artifact hashes: {marker}")
    for name, digest in saved["artifacts"].items():
        path = output / name
        if not path.is_file() or file_digest(path) != digest:
            raise ValueError(f"Completed artifact is missing or changed: {path}")
    return True
