import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. Generate synthetic dataset
# -----------------------------
np.random.seed(42)  # reproducibility

n_samples = 500
n1 = int(0.6 * n_samples)  # 60% from N(0,1)
n2 = n_samples - n1        # 40% from N(5,1)

data1 = np.random.normal(0, 1, n1)
data2 = np.random.normal(5, 1, n2)
data = np.concatenate([data1, data2])

# -----------------------------
# 2. Parzen Density Estimator (manual Gaussian)
# -----------------------------
def parzen_density_estimate_manual(x_points, data, h):
    n = len(data)
    densities = np.zeros_like(x_points, dtype=float)
    for xi in data:
        # Gaussian kernel formula (manual)
        densities += (1 / (np.sqrt(2 * np.pi) * h)) * np.exp(-0.5 * ((x_points - xi) / h) ** 2)
    return densities / n

# -----------------------------
# 3. Visualization
# -----------------------------
x_grid = np.linspace(-5, 10, 1000)
bandwidths = [0.1, 0.5, 1.0]

plt.figure(figsize=(10, 6))

# Histogram of data
plt.hist(data, bins=30, density=True, alpha=0.4, color="gray", label="Histogram")

# Estimated densities for different h
for h in bandwidths:
    density = parzen_density_estimate_manual(x_grid, data, h)
    print(f"\nParzen density values for h = {h} (first 10 points):")
    print("x\tDensity")
    for xi, di in zip(x_grid[:10], density[:10]):  # show first 10 values only
        print(f"{xi:.3f}\t{di:.5f}")
    plt.plot(x_grid, density, label=f"h = {h}")


plt.title("Parzen Window Density Estimation (Gaussian Kernel - Manual Formula)")
plt.xlabel("x")
plt.ylabel("Density")
plt.legend()
plt.show()
