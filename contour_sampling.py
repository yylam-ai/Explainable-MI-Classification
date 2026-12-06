"""Arc-length placement of segment boundaries and interior contour points."""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

SEGMENT_PROPORTIONS = (1 / 7, 2 / 7, 2 / 7, 2 / 7)
POINTS_PER_SEGMENT = 20
ARC_RELATIVE_TOLERANCE = 1e-8


def segmentation_definition():
    return dict(version="apex_split_arc_length_v2", curve="cubic_x_of_y",
                wall_partition="ordered_contour_split_at_minimum_y_apex",
                shared_apex="included_once_per_wall", wall_labels="ascending_mean_x",
                segment_proportions=list(SEGMENT_PROPORTIONS),
                cumulative_boundaries=[0., 1 / 7, 3 / 7, 5 / 7, 1.],
                points_per_segment=POINTS_PER_SEGMENT, point_spacing="uniform_arc_length_within_segment",
                segment_order=["apical_cap", "apical", "mid_cavity", "basal"],
                relative_arc_tolerance=ARC_RELATIVE_TOLERANCE)


def sample_polynomial_segments(polynomial, top, bottom):
    """Invert cumulative arc length for every sample on one fitted contour side.

    A dense adaptive integral avoids repeating full quadrature inside every root
    solve. Independent quadrature checks its total. All four segments use one
    cumulative length map, including shared endpoints; no failed-root fallback
    can silently collapse a segment to the base.
    """
    if not np.isfinite(polynomial.coefficients).all():
        raise ValueError("Contour polynomial must have finite coefficients")
    if not np.isfinite([top, bottom]).all() or bottom - top <= 1e-9:
        raise ValueError("Contour must have a positive finite apex-to-base extent")
    derivative = polynomial.deriv()

    def speed(y):
        return np.sqrt(1 + derivative(y) ** 2)

    solution = solve_ivp(lambda y, _: [float(speed(y))], (top, bottom), [0.],
                         rtol=1e-11, atol=1e-11, dense_output=True,
                         max_step=(bottom - top) / 32)
    if not solution.success:
        raise ValueError(f"Contour arc integration failed: {solution.message}")
    total = float(solution.y[0, -1])
    reference, _ = quad(speed, top, bottom, epsabs=1e-10, epsrel=1e-11)
    if not np.isfinite(total) or total <= 1e-9 or abs(total - reference) > ARC_RELATIVE_TOLERANCE * reference:
        raise ValueError("Contour cumulative arc integral failed its independent length check")
    bounds = np.array([0., 1 / 7, 3 / 7, 5 / 7, 1.])
    # 77 unique points: 4*20 minus the three exactly shared boundaries.
    fractions = np.concatenate([np.linspace(bounds[i], bounds[i + 1], POINTS_PER_SEGMENT)[:-1]
                                for i in range(4)] + [np.array([1.])])
    yy = np.empty(len(fractions))
    yy[0], yy[-1] = top, bottom
    xtol = max(1e-13, (bottom - top) * 1e-13)
    for index in range(1, len(fractions) - 1):
        target = fractions[index] * total
        yy[index] = brentq(lambda y: float(solution.sol(y)[0]) - target,
                           yy[index - 1], bottom, xtol=xtol, rtol=1e-13)
    points = np.column_stack([polynomial(yy), yy])
    if not np.isfinite(points).all() or not np.all(np.diff(yy) > 0):
        raise ValueError("Arc-length sampling produced non-finite or repeated contour points")
    stride = POINTS_PER_SEGMENT - 1
    return [points[i * stride:i * stride + POINTS_PER_SEGMENT].copy() for i in range(4)]
