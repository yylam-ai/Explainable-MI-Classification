"""Use the existing processed cycles and dense annotations without making splits."""
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import pandas as pd
from common import VIEWS, file_digest


@lru_cache(maxsize=4)
def read_cycle(path):
    # Trusted local project dictionaries produced by DataPrep/00_preprocess_raw_data.py.
    values = np.load(path, allow_pickle=True).item()["X"]
    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]  # saved layout is [1,T,H,W]
    if values.ndim != 3 or values.shape[1:] != (224, 224):
        raise ValueError(f"Expected [T,224,224] cycle in {path}, found {values.shape}")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid cycle: {path}")
    return values


def annotation_points(path, stride=2, coordinates="rc"):
    annotations = np.load(path, allow_pickle=True).item()
    output = {}
    for offset, points in annotations.items():
        index = int(offset) * stride
        xy = np.asarray(points, dtype=np.float32)
        if xy.shape != (48, 2) or not np.isfinite(xy).all():
            raise ValueError(f"Expected 48 finite points: {path}, offset {offset}")
        if coordinates == "rc":
            xy = xy[:, ::-1].copy()
        elif coordinates != "xy":
            raise ValueError("annotation_coordinates must be rc or xy")
        if index in output or index < 0:
            raise ValueError(f"Invalid/duplicate frame index in {path}")
        output[index] = xy
    if not output:
        raise ValueError(f"No annotations in {path}")
    return dict(sorted(output.items()))


def build_catalog(subjects, config, check_arrays=True):
    root = Path(config["data_root"])
    catalog = {view: {} for view in VIEWS}
    for view in VIEWS:
        label_path = root / f"{view}_label.csv"
        labels = pd.read_csv(label_path)
        labels["SubjectID"] = labels.ECHO.map(
            lambda s: re.search(r"ES\d+", s).group(0))
        if labels.SubjectID.duplicated().any():
            raise ValueError(f"Ambiguous subject/echo mapping in {label_path}")
        labels = labels.set_index("SubjectID")
        for sid in subjects.SubjectID:
            row = labels.loc[sid]
            echo = row.ECHO
            video = root / view / "processed_data" / f"{echo}.npy"
            annotation = root / view / "annotations_48_multi_kp_snake" / f"{echo}_points.npy"
            if not video.is_file() or not annotation.is_file():
                raise FileNotFoundError(f"Missing cycle/annotation for {view} {sid}: {video}, {annotation}")
            # processed_data already contains the cropped cardiac cycle. Label CSV
            # bounds refer to the source movie; applying them again drops frames.
            expected_length = int(row.End_of_Cycle) - int(row.Reference_Frame) + 1
            item = dict(echo=echo, video=str(video), annotation=str(annotation),
                        label_csv_sha256=file_digest(label_path), start=0, end=expected_length - 1,
                        source_start=int(row.Reference_Frame), source_end=int(row.End_of_Cycle),
                        source_index_base=config.get("source_frame_index_base", 0 if (labels.Reference_Frame == 0).any() else 1))
            if check_arrays:
                cycle = read_cycle(str(video))
                points = annotation_points(annotation, config["detector"]["annotation_stride"],
                                           config["detector"]["annotation_coordinates"])
                if expected_length != len(cycle):
                    raise ValueError(f"Cycle bounds differ from local label CSV: {view} {sid}")
                recorded_length = subjects.loc[subjects.SubjectID == sid, f"{view}_Num_Frames"].item()
                if recorded_length != len(cycle):
                    raise ValueError(f"Cycle length differs from saved split metadata: {view} {sid}")
                if max(points) >= len(cycle):
                    raise ValueError(f"Annotation stride places a frame outside {view} {sid}")
                item.update(frames=len(cycle), annotated_frames=len(points),
                            video_sha256=file_digest(video), annotation_sha256=file_digest(annotation))
            catalog[view][sid] = item
    # The split's subject labels must still agree with the existing view-level OR rule.
    label_maps = {}
    for view in VIEWS:
        table = pd.read_csv(root / f"{view}_label.csv")
        label_maps[view] = dict(zip(table.ECHO, table.MI))
    for row in subjects.itertuples():
        expected = int(any(label_maps[v][catalog[v][row.SubjectID]["echo"]] for v in VIEWS))
        if row.MI_Label != expected:
            raise ValueError(f"MI label mismatch for {row.SubjectID}")
    return catalog
