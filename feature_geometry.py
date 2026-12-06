"""Part-centroid features with landmark regions matching apex-to-base segmentation.

Adapted from segmentation/02_sync_view_temporal_motion_all_frames.py. Part 1 is
the apical cap, part 2 apical, part 3 mid-cavity and part 4 basal on both sides.
The three global geometry channels remain proxies calculated from centroids.
"""
import numpy as np
from contour_sampling import segmentation_definition

FEATURE_DEFINITION_VERSION = "anatomical_apex_split_arc_length_v4"
FEATURE_NAMES = [
    "centroid_x", "centroid_y", "velocity_x", "velocity_y",
    "acceleration_x", "acceleration_y", "lv_triangle_area_proxy",
    "basal_cross_cavity_distance", "mid_cavity_cross_cavity_distance",
]

ORDERED_PART_KEYS = [
    'left_part_1', 'left_part_2', 'left_part_3', 'left_part_4',
    'right_part_4', 'right_part_3', 'right_part_2', 'right_part_1' # Reversed for continuous loop
]

NUM_PARTS = len(ORDERED_PART_KEYS)

PART_MAP = {name: i for i, name in enumerate(ORDERED_PART_KEYS)}

PART_BASE_LEFT = 'left_part_4'

PART_BASE_RIGHT = 'right_part_4'

PART_APICAL_LEFT = 'left_part_1'

PART_APICAL_RIGHT = 'right_part_1'

PART_MID_LEFT = 'left_part_3'

PART_MID_RIGHT = 'right_part_3'


def feature_definition():
    """JSON-compatible feature semantics stored with features/scalers/models."""
    return dict(
        version=FEATURE_DEFINITION_VERSION, feature_names=list(FEATURE_NAMES),
        part_regions={"1": "apical_cap", "2": "apical", "3": "mid_cavity", "4": "basal"},
        basal_parts=[PART_BASE_LEFT, PART_BASE_RIGHT],
        apical_parts=[PART_APICAL_LEFT, PART_APICAL_RIGHT],
        apical_proxy="mean_of_left_and_right_apical_cap_centroids",
        mid_cavity_parts=[PART_MID_LEFT, PART_MID_RIGHT],
        geometry_units=["pixel_squared", "pixel", "pixel"],
        side_convention="image_left_and_right",
        segmentation=segmentation_definition(),
    )


def require_current_definition(manifest, scaler=None):
    expected = feature_definition()
    if manifest.get("feature_definition") != expected:
        raise ValueError(f"Feature definition differs from {FEATURE_DEFINITION_VERSION}. "
                         "Regenerate features and the training scaler in a new run, "
                         "then rerun NAS and classifier training.")
    if scaler is not None and scaler.get("feature_definition") != expected:
        raise ValueError("Scaler feature definition differs from the corrected feature definitions.")

def calculate_kinematics(trajectory: np.ndarray) -> np.ndarray:
    """Calculates velocity and acceleration for a single trajectory."""
    num_frames, _ = trajectory.shape
    if num_frames < 3:
        return np.zeros((num_frames, 4))
    velocity = np.diff(trajectory, n=1, axis=0)
    velocity_padded = np.pad(velocity, ((1, 0), (0, 0)), 'constant', constant_values=0)
    acceleration = np.diff(trajectory, n=2, axis=0)
    acceleration_padded = np.pad(acceleration, ((2, 0), (0, 0)), 'constant', constant_values=0)
    return np.concatenate([velocity_padded, acceleration_padded], axis=1)

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two points."""
    return np.linalg.norm(p1 - p2)

def calculate_triangle_area(p1, p2, p3):
    """Calculates the area of a triangle defined by three points."""
    return 0.5 * np.abs(p1[0]*(p2[1]-p3[1]) + p2[0]*(p3[1]-p1[1]) + p3[0]*(p1[1]-p2[1]))

def calculate_part_level_features_for_cycle(keypoints_by_part_over_time: list) -> dict:
    """
    Calculates features at the part-level and returns them in a dictionary.

    Args:
        keypoints_by_part_over_time: A list of dictionaries, where each dictionary
                                     holds the keypoints for all parts in a single frame.

    Returns:
        A dictionary where keys are part names (e.g., 'left_part_1') and values
        are numpy arrays of shape (num_frames, num_features).
    """
    num_frames = len(keypoints_by_part_over_time)
    if num_frames == 0:
        # Return a dictionary with empty arrays if there's no data
        return {part_name: np.empty((0, 9)) for part_name in ORDERED_PART_KEYS}

    # 1. Calculate part centroids for every frame into a structured array
    part_centroids_over_time = np.zeros((num_frames, NUM_PARTS, 2))
    for f in range(num_frames):
        frame_data = keypoints_by_part_over_time[f]
        for i, part_name in enumerate(ORDERED_PART_KEYS):
            part_centroids_over_time[f, i, :] = np.mean(frame_data[part_name], axis=0)

    # 2. Calculate Kinematic Features for each part's centroid trajectory
    kinematic_features_by_part = np.zeros((num_frames, NUM_PARTS, 4))
    for i in range(NUM_PARTS):
        trajectory = part_centroids_over_time[:, i, :]
        kinematic_features_by_part[:, i, :] = calculate_kinematics(trajectory)

    # 3. Calculate Geometric Features (calculated per frame and broadcast)
    geometric_features = np.zeros((num_frames, NUM_PARTS, 3))
    idx_base_left = PART_MAP[PART_BASE_LEFT]
    idx_base_right = PART_MAP[PART_BASE_RIGHT]
    idx_apical_left = PART_MAP[PART_APICAL_LEFT]
    idx_apical_right = PART_MAP[PART_APICAL_RIGHT]
    idx_mid_left = PART_MAP[PART_MID_LEFT]
    idx_mid_right = PART_MAP[PART_MID_RIGHT]

    for f in range(num_frames):
        centroids_this_frame = part_centroids_over_time[f, :, :]
        # A symmetric apical-region representative, not an exact apex point.
        apical_proxy = 0.5 * (centroids_this_frame[idx_apical_left] +
                              centroids_this_frame[idx_apical_right])
        lv_area_proxy = calculate_triangle_area(
            centroids_this_frame[idx_base_left], apical_proxy, centroids_this_frame[idx_base_right]
        )
        basal_cross_cavity_distance = calculate_distance(
            centroids_this_frame[idx_base_left], centroids_this_frame[idx_base_right]
        )
        mid_cavity_cross_cavity_distance = calculate_distance(
            centroids_this_frame[idx_mid_left], centroids_this_frame[idx_mid_right]
        )
        geometric_features[f, :, 0] = lv_area_proxy
        geometric_features[f, :, 1] = basal_cross_cavity_distance
        geometric_features[f, :, 2] = mid_cavity_cross_cavity_distance

    # 4. Combine all features into a single array first for efficiency
    # Keep nine channels: centroid/kinematics followed by area, basal and mid-cavity proxies.
    all_features_array = np.concatenate([
        part_centroids_over_time,   # 2 features
        kinematic_features_by_part, # 4 features
        geometric_features          # 3 features
    ], axis=2)

    # 5. *** NEW: Restructure the final array into a dictionary keyed by part name ***
    output_dict = {}
    for i, part_name in enumerate(ORDERED_PART_KEYS):
        # Slice the features for the current part: shape (num_frames, num_features)
        output_dict[part_name] = all_features_array[:, i, :]

    return output_dict
