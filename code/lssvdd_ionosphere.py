"""
STA6107 Project II - Problem 2.3
LS-SVDD for Directional Data on the Ionosphere Dataset

We solve the kernelized LS-SVDD closed-form solution with the four
directional-data kernels derived in Part 2.1:

    (a) von Mises-Fisher (vMF): k(xi,xj) = exp(kappa * xi.T @ xj)
    (b) Geodesic (Laplacian):    k(xi,xj) = exp(-gamma * arccos(xi.T @ xj))
    (c) Heat (Diffusion):        k(xi,xj) = exp(-arccos^2(xi.T @ xj) / (4t))
    (d) Watson:                  k(xi,xj) = exp(kappa * (xi.T @ xj)^2)

Closed-form solution (derived in the project report):
    H = K + 1/(2C) * I
    alpha = (1/2) * H^{-1} * (k + ((2 - e.T H^{-1} k) / (e.T H^{-1} e)) * e)
where k = diag(K) and e = ones(N).

We use only NumPy and pandas -- no built-in SVDD / SVM functions.

Training set = first 150 observations of class 'g' (good) in ionosphere.data.
Each observation has 34 continuous features, which we normalize to unit
length so they sit on the sphere S^33.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ----------------------------------------------------------------------
# 1. Load ionosphere dataset
# ----------------------------------------------------------------------
# Edit this path to point to your local copy of the file.
# 34 continuous features + class label (g/b)
col_names = [f"x{i}" for i in range(1, 35)] + ["class"]
iono = pd.read_csv("../data/ionosphere.data", header=None, names=col_names)
print("ionosphere shape:", iono.shape)
print("class counts:\n", iono["class"].value_counts())

# First 10 observations of class 'g' (good)
train_good = iono.loc[iono["class"] == "g"].head(10)
print("Training set shape:", train_good.shape)

X_raw = train_good.drop(columns=["class"]).values.astype(float)
print("X_raw shape:", X_raw.shape, "- each row has", X_raw.shape[1], "features")


# ----------------------------------------------------------------------
# 2. Normalize each observation to a unit vector on the sphere S^33.
#    Directional-data methods require ||x|| = 1.
# ----------------------------------------------------------------------
norms = np.sqrt(np.sum(X_raw ** 2, axis=1, keepdims=True))
# Guard against any zero-norm rows (shouldn't happen here but just to be safe)
norms[norms == 0] = 1.0
X = X_raw / norms

# Sanity check: all rows should have norm 1 
print(f"After normalization: min norm={np.linalg.norm(X, axis=1).min():.6f}, "
      f"max norm={np.linalg.norm(X, axis=1).max():.6f}")
print("X shape:", X.shape)

N = X.shape[0]


# ----------------------------------------------------------------------
# 3. The four directional kernels (same as Part 2.2)
# ----------------------------------------------------------------------
def kernel_vmf(IP, kappa):
    """von Mises-Fisher kernel:  exp(kappa * <x_i, x_j>)"""
    return np.exp(kappa * IP)


def kernel_geodesic(IP, gamma):
    """Geodesic (Laplacian):  exp(-gamma * arccos(<x_i, x_j>))"""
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
# 4. LS-SVDD closed-form solver (kernel version)
# ----------------------------------------------------------------------
def lssvdd_dual(K, C):
    """
    Solve the LS-SVDD dual system in closed form.

        H = K + 1/(2C) * I
        alpha = 1/2 * H^{-1} (k + ((2 - e^T H^{-1} k) / (e^T H^{-1} e)) * e)
    where k = diag(K), e = ones(N).

    Returns the alpha vector and the computed squared radius R^2.
    """
    n = K.shape[0]
    K_sym = 0.5 * (K + K.T)          # numerical symmetrization
    k_diag = np.diag(K_sym)
    e = np.ones(n)

    H = K_sym + (1.0 / (2.0 * C)) * np.eye(n)
    H_inv_k = np.linalg.solve(H, k_diag)
    H_inv_e = np.linalg.solve(H, e)

    # Scalar c = (2 - e^T H^{-1} k) / (e^T H^{-1} e)
    num = 2.0 - e @ H_inv_k
    den = e @ H_inv_e
    c_scalar = num / den

    # alpha = 1/2 (H^{-1} k + c * H^{-1} e)
    alpha = 0.5 * (H_inv_k + c_scalar * H_inv_e)

    # Compute squared radius as the mean over all points 
    # R^2_j = K_jj - 2 sum_i alpha_i K_ij + alpha^T K alpha
    aKa = alpha @ K_sym @ alpha
    R2_all = k_diag - 2.0 * (K_sym @ alpha) + aKa
    R2 = float(np.mean(R2_all))

    return {
        "alpha":    alpha,
        "R2":       R2,
        "sum_alpha": float(alpha.sum()),
    }


# ----------------------------------------------------------------------
# 5. Run LS-SVDD with all four kernels on the ionosphere dataset
# ----------------------------------------------------------------------
IP = X @ X.T
C  = 1.0

# Kernel hyperparameters
KAPPA_VMF    = 1.0
GAMMA_GEO    = 2.0
T_HEAT       = 0.5
KAPPA_WATSON = 1.0

kernels = [
    ("(a) vMF",      kernel_vmf(IP, KAPPA_VMF)),
    ("(b) Geodesic", kernel_geodesic(IP, GAMMA_GEO)),
    ("(c) Heat",     kernel_heat(IP, T_HEAT)),
    ("(d) Watson",   kernel_watson(IP, KAPPA_WATSON)),
]

print("\n" + "=" * 60)
print("LS-SVDD on ionosphere dataset (first 10 'good' observations)")
print(f"N = {N},  C = {C}")
print("=" * 60)

for name, K in kernels:
    print(f"\n--- Kernel {name} ---")
    res = lssvdd_dual(K, C=C)
    a = res["alpha"]
    print(f"alpha: min={a.min():.6f}, max={a.max():.6f}, "
          f"mean={a.mean():.6f}, sum={res['sum_alpha']:.6f}")
    print(f"R^2 (mean over training pts): {res['R2']:.6f}")
    print(f"\nAll alpha values ({len(a)} observations):")
    for idx in range(len(a)):
        print(f"  Obs index: {idx:>4d},  alpha = {a[idx]:.6f}")
