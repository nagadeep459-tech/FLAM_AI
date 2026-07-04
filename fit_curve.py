"""
Parametric curve parameter recovery.

Curve model:
    x(t) = t*cos(theta) - exp(M*|t|)*sin(0.3t)*sin(theta) + X
    y(t) = 42 + t*sin(theta) + exp(M*|t|)*sin(0.3t)*cos(theta)

Unknowns: theta (degrees), M, X
Given: a cloud of (x, y) points sampled from the curve for t in (6, 60),
       WITHOUT the corresponding t values or point ordering.

Approach
--------
Because each point's t is unknown and points are unordered, this can't be
solved as a direct paired regression. Instead we use a Chamfer / nearest-
point-on-curve loss:

  1. For a candidate (theta, M, X), densely sample the curve over t in [6, 60].
  2. For every data point, find the distance to the nearest sampled curve
     point (via a KD-tree for speed).
  3. Sum of squared nearest-neighbor distances = loss to minimize.

This loss is minimized globally with differential evolution (bounded by the
problem's given ranges) and then polished locally with Nelder-Mead.

Usage
-----
    python fit_curve.py [path_to_csv]

Defaults to ./xy_data.csv if no path is given.
"""

import sys
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import cKDTree

# ---- Bounds from the assignment ----
THETA_BOUNDS = (0.001, 49.999)   # degrees, 0 < theta < 50
M_BOUNDS = (-0.0499, 0.0499)     # -0.05 < M < 0.05
X_BOUNDS = (0.001, 99.999)       # 0 < X < 100
T_MIN, T_MAX = 6, 60


def curve_xy(theta_deg: float, M: float, X: float, t: np.ndarray) -> np.ndarray:
    """Evaluate the parametric curve at an array of t values."""
    theta = np.deg2rad(theta_deg)
    expo_term = np.exp(M * np.abs(t)) * np.sin(0.3 * t)
    x = t * np.cos(theta) - expo_term * np.sin(theta) + X
    y = 42 + t * np.sin(theta) + expo_term * np.cos(theta)
    return np.column_stack([x, y])


def make_loss(data_pts: np.ndarray, t_grid: np.ndarray):
    """Return a loss function that maps (theta, M, X) -> Chamfer loss."""

    def loss(params):
        theta, M, X = params
        curve_pts = curve_xy(theta, M, X, t_grid)
        tree = cKDTree(curve_pts)
        dists, _ = tree.query(data_pts, k=1)
        return np.sum(dists ** 2)

    return loss


def fit(data_pts: np.ndarray, n_grid_coarse: int = 4000, n_grid_fine: int = 20000):
    bounds = [THETA_BOUNDS, M_BOUNDS, X_BOUNDS]

    # Stage 1: coarse grid + global search (differential evolution) to avoid
    # local minima from the oscillatory sin(0.3t) term.
    t_grid_coarse = np.linspace(T_MIN, T_MAX, n_grid_coarse)
    loss_coarse = make_loss(data_pts, t_grid_coarse)

    result = differential_evolution(
        loss_coarse, bounds, seed=42, maxiter=300, popsize=30,
        tol=1e-10, polish=True,
    )

    # Stage 2: local polish on a finer curve sampling for extra precision.
    t_grid_fine = np.linspace(T_MIN, T_MAX, n_grid_fine)
    loss_fine = make_loss(data_pts, t_grid_fine)
    refined = minimize(
        loss_fine, result.x, method="Nelder-Mead", bounds=bounds,
        options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000},
    )

    return refined.x, refined.fun, t_grid_fine


def evaluate(data_pts: np.ndarray, params, t_grid: np.ndarray):
    theta, M, X = params
    curve_pts = curve_xy(theta, M, X, t_grid)
    tree = cKDTree(curve_pts)
    dists, _ = tree.query(data_pts, k=1)
    return dists


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "xy_data.csv"
    df = pd.read_csv(csv_path)
    data_pts = df[["x", "y"]].values

    (theta, M, X), fun, t_grid = fit(data_pts)
    dists = evaluate(data_pts, (theta, M, X), t_grid)

    print("Fitted parameters:")
    print(f"  theta = {theta:.6f} deg  ({np.deg2rad(theta):.6f} rad)")
    print(f"  M     = {M:.6f}")
    print(f"  X     = {X:.6f}")
    print()
    print(f"Nearest-point distance -> mean: {dists.mean():.6f}, max: {dists.max():.6f}")

    # Snap-to-nice-value check: the raw optimizer output is usually extremely
    # close to round numbers (the data was generated from exact params).
    rounded = (round(theta, 2), round(M, 3), round(X, 2))
    print(f"\nRounded candidate: theta={rounded[0]}, M={rounded[1]}, X={rounded[2]}")
    dists_rounded = evaluate(data_pts, rounded, t_grid)
    print(f"Rounded params -> mean dist: {dists_rounded.mean():.6f}, max dist: {dists_rounded.max():.6f}")


if __name__ == "__main__":
    main()
