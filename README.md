# Parametric Curve Parameter Recovery

Recovers the unknowns `theta`, `M`, `X` of the parametric curve

```
x(t) = t*cos(theta) - e^(M|t|)*sin(0.3t)*sin(theta) + X
y(t) = 42 + t*sin(theta) + e^(M|t|)*sin(0.3t)*cos(theta)
```

for `t` in `(6, 60)`, given a cloud of `(x, y)` points sampled from the curve
in `xy_data.csv` (1500 points, unordered, with **no `t` values provided**).

## Result

| Parameter | Value |
|---|---|
| theta | 30° (0.5236 rad) |
| M | 0.03 |
| X | 55 |

Mean nearest-point distance between the data and the fitted curve: **0.0008**
Max nearest-point distance: **0.0023**

These are effectively zero relative to the data's scale (x, y range roughly
50-110), i.e. an exact fit — the residual is numerical/sampling noise, not
model error.

**Desmos LaTeX** (matching the assignment's submission format):
```
\left(t*\cos(0.5236)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(0.5236)+55,42+t*\sin(0.5236)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(0.5236)\right)
```

## Approach

The data only gives `(x, y)` — not the `t` that produced each point, and the
points aren't in curve order. That rules out a direct paired regression
(`curve_fit` against `t_i -> (x_i, y_i)`), since there's no `t_i` to regress
against.

Instead this uses a **Chamfer / nearest-point-on-curve loss**:

1. For a candidate `(theta, M, X)`, densely sample the curve over
   `t in [6, 60]` (several thousand points).
2. For every data point, find the distance to its nearest point on that
   sampled curve, using a KD-tree for speed (`scipy.spatial.cKDTree`).
3. Sum the squared nearest-neighbor distances -> this is the loss to
   minimize over `(theta, M, X)`.

This sidesteps the missing-`t` / unordered-points problem entirely: it
doesn't matter what order the points came in or what `t` each corresponds
to, only whether the candidate curve passes near every data point.

**Optimization in two stages:**

- **Global search** (`scipy.optimize.differential_evolution`) over the
  problem's given bounds (`0°<theta<50°`, `-0.05<M<0.05`, `0<X<100`) on a
  coarse curve sampling (4000 points). A global method is needed because the
  `sin(0.3t)` term makes the loss landscape non-convex with local minima.
- **Local polish** (`scipy.optimize.minimize`, Nelder-Mead) on a finer curve
  sampling (20000 points) starting from the global search result, for extra
  precision.

The optimizer converges to `theta≈29.9999°, M≈0.029999, X≈54.9999` — clearly
rounding to `30, 0.03, 55`. Re-evaluating the loss with those exact rounded
values gives an equal or lower residual than the raw optimizer output,
confirming they're the true generating parameters (the small residual is
sampling/floating-point noise, not a fitting gap).

## Files

- `fit_curve.py` — main fitting script (loads `xy_data.csv`, runs the
  two-stage optimization, prints results)
- `plot_fit.py` — overlays the fitted curve on the data points for visual
  verification, saves `fit_verification.png`
- `xy_data.csv` — provided data
- `requirements.txt` — dependencies

## Usage

```bash
pip install -r requirements.txt
python fit_curve.py            # prints fitted theta, M, X + residuals
python plot_fit.py             # saves fit_verification.png
```
