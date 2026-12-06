"""Non-plotting adaptation of the existing polynomial segmentation pipeline."""
import pickle
import numpy as np
from common import HERE, PART_KEYS, VIEWS, file_digest, write_json
from feature_geometry import calculate_part_level_features_for_cycle, feature_definition
from sklearn.preprocessing import StandardScaler
from progress import complete
from contour_sampling import sample_polynomial_segments, segmentation_definition


def segment_keypoints(xy):
    """Split the ordered base-to-base contour at its apex, then fit cubic walls."""
    xy = np.asarray(xy)
    if xy.shape != (48, 2) or not np.isfinite(xy).all():
        raise ValueError("Segmentation requires 48 finite (x,y) keypoints")
    apex_index = int(np.argmin(xy[:, 1]))
    apex = xy[apex_index]
    # Both walls include the shared apex exactly once. Their point counts need
    # not match: equal spacing along the full contour does not center the apex.
    first, second = xy[:apex_index + 1], xy[apex_index:]
    left, right = (first, second) if first[:, 0].mean() < second[:, 0].mean() else (second, first)
    parts = {}
    for side, points in (("left", left), ("right", right)):
        y = points[:, 1]
        if np.ptp(y) < 1e-6 or len(np.unique(y)) < 4:
            raise ValueError(f"Degenerate predicted {side} contour")
        polynomial = np.poly1d(np.polyfit(y, points[:, 0], 3))
        top, bottom = apex[1], points[:, 1].max()
        for index, sampled in enumerate(sample_polynomial_segments(polynomial, top, bottom), 1):
            parts[f"{side}_part_{index}"] = sampled
    return parts


def build_features(predictions):
    raw, segmented = {v: {} for v in VIEWS}, {v: {} for v in VIEWS}
    for view in VIEWS:
        for sid, frame_map in predictions[view].items():
            indices = sorted(frame_map)
            if not indices or indices != list(range(indices[0], indices[-1] + 1)):
                raise ValueError(f"Missing or unordered cycle frames: {view} {sid}")
            try:
                cycle = [segment_keypoints(frame_map[i]) for i in indices]
            except ValueError as error:
                raise ValueError(f"{view} {sid}: {error}") from error
            segmented[view][sid] = dict(zip(indices, cycle))
            raw[view][sid] = calculate_part_level_features_for_cycle(cycle)
    return raw, segmented


def fit_scaler(raw, training_ids):
    # Exactly the six parts used by the existing NAS-GNN loader.
    scaler = StandardScaler().fit(np.vstack([
        raw[v][sid][part] for sid in training_ids for v in VIEWS for part in PART_KEYS]))
    scaled = {v: {sid: {part: scaler.transform(values) for part, values in parts.items()}
                  for sid, parts in subjects.items()} for v, subjects in raw.items()}
    stats = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                 var=scaler.var_.tolist(), n_features_in=int(scaler.n_features_in_),
                 n_samples_seen=int(scaler.n_samples_seen_), fit_subjects=list(training_ids),
                 fit_parts=PART_KEYS, fit="training_subjects_only", feature_definition=feature_definition())
    return scaled, stats


def save_features(predictions, frames, identity, output, detector_weights):
    output.mkdir(parents=True, exist_ok=True)
    raw, segmented = build_features(predictions)
    scaled, scaler = fit_scaler(raw, frames["train"].SubjectID.tolist())
    for name, value in (("predicted_keypoints.pkl", predictions),
                        ("segmented_keypoints.pkl", segmented),
                        ("temporal_geometric_part_features.pkl", raw),
                        ("scaled_features.pkl", scaled)):
        temporary = output / (name + ".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(output / name)
    write_json(output / "scaler.json", scaler)
    manifest = dict(identity, feature_pickle_sha256=file_digest(output / "temporal_geometric_part_features.pkl"),
                    scaled_features_sha256=file_digest(output / "scaled_features.pkl"),
                    detector_weights={v: dict(path=str(p), sha256=file_digest(p))
                                      for v, p in detector_weights.items()},
                    feature_mode="all", use_temporal_summary=True, num_node_features=27,
                    feature_definition=feature_definition(),
                    segmentation_definition=segmentation_definition(),
                    segmentation_source_sha256=file_digest(HERE / "contour_sampling.py"),
                    feature_formula_source="feature_geometry.py",
                    feature_formula_source_sha256=file_digest(HERE / "feature_geometry.py"))
    write_json(output / "fold_manifest.json", manifest)
    complete(output, dict(fold=identity["fold"], feature_definition_version=feature_definition()["version"]), ["predicted_keypoints.pkl", "segmented_keypoints.pkl",
             "temporal_geometric_part_features.pkl", "scaled_features.pkl", "scaler.json", "fold_manifest.json"])
    return scaled, scaler, manifest
