"""Generate a plot comparing the recovered curve against the raw data points."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fit_curve import curve_xy

THETA, M, X = 30.0, 0.03, 55.0

df = pd.read_csv("xy_data.csv")
t_grid = np.linspace(6, 60, 2000)
curve_pts = curve_xy(THETA, M, X, t_grid)

plt.figure(figsize=(8, 6))
plt.scatter(df["x"], df["y"], s=6, alpha=0.4, label="data points", color="tab:orange")
plt.plot(curve_pts[:, 0], curve_pts[:, 1], color="tab:blue", linewidth=1.5,
          label=f"fitted curve (theta=30deg, M=0.03, X=55)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Recovered parametric curve vs. data points")
plt.legend()
plt.tight_layout()
plt.savefig("fit_verification.png", dpi=150)
print("Saved fit_verification.png")
