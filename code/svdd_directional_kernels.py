"""
STA6107 Project II - Problem 2.2
SVDD for Directional Data on the Twitter Dataset

We solve the kernelized SVDD dual with four directional-data kernels:
    (a) von Mises-Fisher (vMF):  k(xi,xj) = exp(kappa * xi.T @ xj)
    (b) Geodesic (Laplacian):    k(xi,xj) = exp(-gamma * arccos(xi.T @ xj))
    (c) Heat (Diffusion):        k(xi,xj) = exp(-arccos^2(xi.T @ xj) / (4t))
    (d) Watson:                  k(xi,xj) = exp(kappa * (xi.T @ xj)^2)   [axial]

Dual problem (kernel version):
    max_alpha  sum_j alpha_j * k(xj,xj) - sum_{i,j} alpha_i alpha_j k(xi,xj)
    s.t.       sum_j alpha_j = 1,  0 <= alpha_j <= C

In CVXOPT QP form  min 1/2 a'Pa + q'a:
    P = 2K,  q = -diag(K),  A = 1^T,  b = 1,  G = [-I; I],  h = [0; C*1]

The twitter dataset has longitude/latitude columns.  We take the first 150
observations of class '1' (timezone == 1) as our target set, convert
(lon, lat) to unit vectors on the sphere, and run SVDD on those unit vectors.

No built-in SVM/SVDD functions are used.  We only use NumPy, pandas, and
CVXOPT (a generic QP solver).
"""

import numpy as np
import pandas as pd
from cvxopt import matrix, solvers

# Quiet CVXOPT's progress printout
solvers.options['show_progress'] = False

np.random.seed(42) # for reproducibility

# ----------------------------------------------------------------------
# 1. Load twitter data and build the target set (first 150 of class 1)
# ----------------------------------------------------------------------
# Edit this path to point to your local copy of the file.
df = pd.read_csv("../data/twitter.csv")

print("twitter.csv columns:", list(df.columns))
print("twitter.csv shape:  ", df.shape)

# Keep only the continuous variables (longitude, latitude) and the class label
# The assignment says: "use the continuous variables and find 150
# observations of class '1' as our target set."
target = df.loc[df["timezone"] == 1, ["longitude", "latitude"]].head(150).copy()
print("Target set shape:", target.shape)
print(target.head())


# ----------------------------------------------------------------------
# 2. Map (longitude, latitude) -> unit vectors on the 2-sphere
#    This is the standard spherical embedding used in directional stats.
#    lon (lambda) and lat (phi) are in degrees.
#       x = cos(phi) * cos(lambda)
#       y = cos(phi) * sin(lambda)
#       z = sin(phi)
#    so that ||(x, y, z)|| = 1.
# ----------------------------------------------------------------------
def lonlat_to_unit(lon_deg, lat_deg):
    lam = np.deg2rad(lon_deg)
    phi = np.deg2rad(lat_deg)
    x = np.cos(phi) * np.cos(lam)
    y = np.cos(phi) * np.sin(lam)
    z = np.sin(phi)
    return np.column_stack([x, y, z])


X = lonlat_to_unit(target["longitude"].values, target["latitude"].values)

# Sanity check: each row should have norm ~1
norms = np.linalg.norm(X, axis=1)
print(f"Unit-vector norms: min={norms.min():.6f}, max={norms.max():.6f}")
print("First 3 unit vectors:\n", X[:3])
print("X shape:", X.shape)

N = X.shape[0]


# ----------------------------------------------------------------------
# 3. The four directional kernels (vectorized over the full Gram matrix)
#    Each function takes the N x N inner-product matrix IP = X @ X.T
#    and returns an N x N kernel matrix.
# ----------------------------------------------------------------------
def kernel_vmf(IP, kappa):
    """von Mises-Fisher kernel:  exp(kappa * <x_i, x_j>)"""
    return np.exp(kappa * IP)


def kernel_geodesic(IP, gamma):
    """Geodesic (Laplacian):  exp(-gamma * arccos(<x_i, x_j>))"""
    # Clip to avoid tiny floating-point values outside [-1, 1]
    IP_c = np.clip(IP, -1.0, 1.0)
    return np.exp(-gamma * np.arccos(IP_c))


def kernel_heat(IP, t):
    """Heat (Diffusion) kernel:  exp(-arccos^2(<x_i, x_j>) / (4t))"""
    IP_c = np.clip(IP, -1.0, 1.0)
    theta = np.arccos(IP_c)
    return np.exp(-(theta ** 2) / (4.0 * t))


def kernel_watson(IP, kappa):
    """Watson kernel (for axial data):  exp(kappa * <x_i, x_j>^2)"""
    return np.exp(kappa * (IP ** 2))


# ----------------------------------------------------------------------
# 4. SVDD dual solver (kernel version) using CVXOPT
# ----------------------------------------------------------------------
def svdd_dual(K, C):
    """
    Solve the SVDD dual QP given a precomputed kernel matrix K (N x N).

        min  1/2 alpha' (2K) alpha - diag(K)' alpha
        s.t. 1' alpha = 1
             0 <= alpha_j <= C

    Returns the optimal alpha and the classification of each point as:
        - 'inside'            (alpha_j ~ 0)
        - 'margin'            (0 < alpha_j < C)    -- on-margin SV
        - 'outlier' / 'bsv'   (alpha_j ~ C)        -- not-on-margin SV
    """
    n = K.shape[0]
    # Symmetrize and add a tiny ridge for numerical PSD safety
    K_sym = 0.5 * (K + K.T)
    P = matrix(2.0 * K_sym + 1e-10 * np.eye(n))
    q = matrix(-np.diag(K_sym).astype(float))
    G = matrix(np.vstack([-np.eye(n), np.eye(n)]))
    h = matrix(np.hstack([np.zeros(n), C * np.ones(n)]))
    A = matrix(np.ones((1, n)))
    b = matrix(1.0)

    sol = solvers.qp(P, q, G, h, A, b)
    alpha = np.array(sol["x"]).flatten()

    # Classify alphas using a small tolerance
    tol = 1e-5
    on_margin = (alpha > tol) & (alpha < C - tol)
    bounded   = alpha >= C - tol                    # bounded SVs (outliers)
    inside    = alpha <= tol

    return {
        "alpha":           alpha,
        "n_on_margin":     int(on_margin.sum()),
        "n_not_on_margin": int(bounded.sum()),
        "n_inside":        int(inside.sum()),
        "status":          sol["status"],
    }


# ----------------------------------------------------------------------
# 5. Run SVDD with all four kernels on the twitter target set
# ----------------------------------------------------------------------
IP = X @ X.T                   # N x N inner-product matrix
C  = 0.2                      # regularization constant

# Kernel hyperparameters (reasonable defaults; can be tuned)
KAPPA_VMF    = 10.0
GAMMA_GEO    = 2.0
T_HEAT       = 0.1
KAPPA_WATSON = 5.0

kernels = [
    ("(a) vMF",      kernel_vmf(IP, KAPPA_VMF)),
    ("(b) Geodesic", kernel_geodesic(IP, GAMMA_GEO)),
    ("(c) Heat",     kernel_heat(IP, T_HEAT)),
    ("(d) Watson",   kernel_watson(IP, KAPPA_WATSON)),
]

print("\n" + "=" * 60)
print("SVDD on twitter dataset (first 150 observations of class 1)")
print(f"N = {N},  C = {C}")
print("=" * 60)

for name, K in kernels:
    print(f"\n--- Kernel {name} ---")
    res = svdd_dual(K, C=C)
    a = res["alpha"]
    print(f"status: {res['status']}")
    print(f"alpha: min={a.min():.8f}, max={a.max():.8f}, "
          f"mean={a.mean():.8f}, sum={a.sum():.6f}")
    print(f"#support vectors ON margin     : {res['n_on_margin']}")
    print(f"#support vectors NOT on margin : {res['n_not_on_margin']}")
    print(f"#points inside (alpha ~ 0)     : {res['n_inside']}")
    # Print only the nonzero (support vector) alpha values with their indices
    tol = 1e-5
    sv_indices = np.where(a > tol)[0]
    print(f"\nNonzero alpha values ({len(sv_indices)} support vectors):")
    for idx in sv_indices:
        print(f"  SV index: {idx:>4d},  alpha = {a[idx]:.6f}")


# just some checking out of interest
print(a[[8, 58, 68, 90]])
sv_indices = np.where(a > 1e-5)[0]
print(target.iloc[sv_indices])

