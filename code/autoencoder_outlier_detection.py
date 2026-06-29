"""Problem 3: Autoencoder for Outlier Detection
Stats Computing II Project II
Katrina Stephenson"""
import torch
import pandas as pd

# load data
df = pd.read_csv("../data/firewall_log.csv")

# inspect
print(df.head(10))
columns = list(df.columns)
print("log2.csv shape:", df.shape)
print("log2.csv columns:", columns)

# subset the target set (first 20 of class "allow")
target = df.loc[df["Action"] == "allow"].head(20)

# create data matrix X (drop the "Action" column and last two columns, convert torch tensor)
X_np = target.drop(columns=["Action", "pkts_sent", "pkts_received"]).values.astype(float)
X_raw = torch.tensor(X_np, dtype=torch.float32)


# check
print("X_raw shape:", X_raw.shape)

# standardize the data
X_mean = X_raw.mean(dim=0, keepdim=True)    # (1 x d)
X_std = X_raw.std(dim=0, unbiased=False, keepdim=True)  # (1 x d)
X_scaled = (X_raw - X_mean) / (X_std + 1e-8)

# set dimensions and check
N, d = X_scaled.shape
print(f"d = {d}, N = {N}")

# bottleneck dimension
h = 5

torch.manual_seed(42)  # for reproducibility

# initialize weights and biases
# W_e is (h x d), b_e is (h x 1), W_d is (d x h), b_d is (d x 1)
W_e = torch.randn(h, d) * 0.1
b_e = torch.randn(h, 1)
W_d = torch.randn(d, h) * 0.1
b_d = torch.randn(d, 1)

# define the sigmoid activation function
def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

# define learning rate, epochs, convergence criteria
eta = 0.1
epochs = 50000
tol = 1e-6
prev_loss = float('inf')

# training loop
for epoch in range(epochs):
    # forward pass (matches derivation directly)
    a1 = W_e @ X_scaled.T + b_e          # (h x N)
    Z = sigmoid(a1)                      # (h x N)
    a2 = W_d @ Z + b_d                   # (d x N)
    X_hat = a2                           # identity activation on decoder

    # compute loss
    loss = (1.0 / (2.0 * N)) * ((X_scaled.T - X_hat) ** 2).sum()

    # backpropagation
    delta2 = (1.0 / N) * (X_hat - X_scaled.T)           # (d x N)
    delta1 = (W_d.T @ delta2) * Z * (1 - Z)             # (h x N)

    # compute gradients
    dW_d = delta2 @ Z.T                                  # (d x h)
    db_d = delta2.sum(dim=1, keepdim=True)               # (d x 1)
    dW_e = delta1 @ X_scaled                              # (h x d)
    db_e = delta1.sum(dim=1, keepdim=True)               # (h x 1)

    # parameter updates with GD
    W_d = W_d - eta * dW_d
    b_d = b_d - eta * db_d
    W_e = W_e - eta * dW_e
    b_e = b_e - eta * db_e

    if abs(prev_loss - loss.item()) < tol:
        print(f"Converged at epoch {epoch}, Loss: {loss:.6f}")
        break
    prev_loss = loss.item()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:>7d}, Loss: {loss:.6f}")

print(f"Final loss: {loss:.6f}")

torch.set_printoptions(precision=4, linewidth=120)
print(f"\nEncoder weights W_e ({W_e.shape[0]} x {W_e.shape[1]}):")
print(W_e)
print(f"\nEncoder biases b_e ({b_e.shape[0]} x 1):")
print(b_e)
print(f"\nDecoder weights W_d ({W_d.shape[0]} x {W_d.shape[1]}):")
print(W_d)
print(f"\nDecoder biases b_d ({b_d.shape[0]} x 1):")
print(b_d)


# Part 3: See if observation is a target or outlier

x_test = torch.tensor([[50064, 80, 16215, 80, 186, 64, 122, 4, 25]], dtype=torch.float32)
x_test_scaled = (x_test - X_mean) / (X_std + 1e-8)  # (1 x d)

# forward pass through trained autoencoder
a1_test = W_e @ x_test_scaled.T + b_e     # (h x 1)
z_hidden = sigmoid(a1_test)                # (h x 1)
a2_test = W_d @ z_hidden + b_d             # (d x 1)
x_hat_test = a2_test

# reconstruction error for the test observation
RE_test = (1.0 / 2.0) * ((x_test_scaled.T - x_hat_test) ** 2).sum()

# RE for each training observation
RE_train = (1.0 / 2.0) * ((X_scaled.T - X_hat) ** 2).sum(dim=0)  
print(f"\nTest observation RE: {RE_test:.6f}")


# Use SD method to determine if test observation is an outlier
MRE = RE_train.mean()
SD_RE = RE_train.std()
threshold_sd = MRE + 3 * SD_RE

print(f"\n--- SD Method ---")
print(f"Mean RE: {MRE:.6f}")
print(f"SD RE: {SD_RE:.6f}")
print(f"Threshold (MRE + 3*SD): {threshold_sd:.6f}")
print(f"Test observation RE: {RE_test:.6f}")

if RE_test > threshold_sd:
    print("Conclusion: OUTLIER")
else:
    print("Conclusion: TARGET")

# Percentile method: compute 95th percentile of training REs and compare to test RE
threshold = torch.quantile(RE_train, 0.95)

print(f"\n--- Percentile Method ---")
print(f"95th percentile threshold: {threshold:.6f}")
print(f"Test observation RE: {RE_test:.6f}")

if RE_test > threshold:
    print("Conclusion: OUTLIER")
else:
    print("Conclusion: TARGET")

# trying the Bootstrap method
n_boot = 1000
boot_re = torch.zeros(n_boot * N)
for i in range(n_boot):
    idx = torch.randint(0, N, (N,))
    boot_re[i*N:(i+1)*N] = RE_train[idx]

threshold_boot = torch.quantile(boot_re, 0.95)

print(f"\n--- Bootstrap Method ---")
print(f"Test observation RE: {RE_test:.6f}")
print(f"Bootstrap 95th percentile threshold: {threshold_boot:.6f}")

if RE_test > threshold_boot:
    print("Conclusion: OUTLIER")
else:
    print("Conclusion: TARGET")
