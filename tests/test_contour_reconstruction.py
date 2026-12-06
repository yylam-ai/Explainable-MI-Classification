"""Check anatomical wall separation independently of the 48-point midpoint."""
import copy
import unittest

import numpy as np

from feature_geometry import feature_definition, require_current_definition
from features import segment_keypoints


def asymmetric_contour(apex_index):
    """Known cubic walls with unequal point counts and one shared apex."""
    left_y = np.linspace(160., 20., apex_index + 1)
    right_y = np.linspace(20., 160., 48 - apex_index)

    def left_x(y):
        d = np.asarray(y) - 20.
        return 110. - (.6 * d - .003 * d**2 + 1e-5 * d**3)

    def right_x(y):
        d = np.asarray(y) - 20.
        return 110. + (.35 * d + .001 * d**2 + 2e-6 * d**3)

    left = np.column_stack([left_x(left_y), left_y])
    right = np.column_stack([right_x(right_y), right_y])
    return np.vstack([left, right[1:]]), left_x, right_x


class ContourReconstructionTests(unittest.TestCase):
    def test_asymmetric_cubic_walls_are_recovered_in_either_contour_direction(self):
        for apex_index in (17, 27):
            xy, left_x, right_x = asymmetric_contour(apex_index)
            for reverse in (False, True):
                with self.subTest(apex_index=apex_index, reverse=reverse):
                    parts = segment_keypoints(xy[::-1] if reverse else xy)
                    self.assertEqual(len(parts), 8)
                    for side, curve in (("left", left_x), ("right", right_x)):
                        for i in range(1, 5):
                            points = parts[f"{side}_part_{i}"]
                            self.assertEqual(points.shape, (20, 2))
                            np.testing.assert_allclose(points[:, 0], curve(points[:, 1]), atol=1e-8)
                            self.assertTrue(np.all(np.diff(points[:, 1]) > 0))
                        self.assertAlmostEqual(parts[f"{side}_part_1"][0, 1], 20.)
                        self.assertAlmostEqual(parts[f"{side}_part_4"][-1, 1], 160.)

    def test_noisy_apex_has_single_sample_weight_in_each_wall_fit(self):
        apex_index = 19
        xy, _, _ = asymmetric_contour(apex_index)
        xy[apex_index, 0] += 8.
        parts = segment_keypoints(xy)
        for side, wall in (("left", xy[:apex_index + 1]), ("right", xy[apex_index:])):
            # Polynomial.fit uses a scaled coordinate domain and an independent
            # least-squares path; repeating the noisy apex would change this fit.
            expected = np.polynomial.Polynomial.fit(wall[:, 1], wall[:, 0], 3)
            for i in range(1, 5):
                points = parts[f"{side}_part_{i}"]
                np.testing.assert_allclose(points[:, 0], expected(points[:, 1]), atol=1e-8)

    def test_apex_split_with_insufficient_wall_samples_is_rejected(self):
        for apex_index in (0, 2, 45, 47):
            with self.subTest(apex_index=apex_index):
                xy, _, _ = asymmetric_contour(apex_index)
                with self.assertRaisesRegex(ValueError, "Degenerate predicted .* contour"):
                    segment_keypoints(xy)

    def test_previous_feature_definitions_are_rejected(self):
        current = feature_definition()
        previous = copy.deepcopy(current)
        previous["version"] = "anatomical_arc_length_v3"
        previous["segmentation"] = dict(version="arc_length_boundaries_and_points_v1")
        require_current_definition({"feature_definition": current}, {"feature_definition": current})
        with self.assertRaisesRegex(ValueError, "Regenerate features"):
            require_current_definition({"feature_definition": previous})
        with self.assertRaisesRegex(ValueError, "Scaler feature definition differs"):
            require_current_definition({"feature_definition": current}, {"feature_definition": previous})


if __name__ == "__main__":
    unittest.main()
