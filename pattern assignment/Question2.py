import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, pi


data_classA = np.array([
    0.80, 0.91, 0.93, 0.95, 1.32, 1.53, 1.57, 1.63, 1.67, 1.74,
    2.01, 2.18, 2.27, 2.31, 2.40, 2.61, 2.64, 2.64, 2.67, 2.85,
    2.96, 2.97, 3.17, 3.17, 3.38, 3.67, 3.73, 3.83, 3.99, 4.06,
    4.10, 4.12, 4.18, 4.20, 4.23, 4.27, 4.27, 4.39, 4.40, 4.46,
    4.47, 4.61, 4.64, 4.89, 4.96, 5.12, 5.15, 5.33, 5.33, 5.47,
    5.64, 5.85, 5.99, 6.29, 6.42, 6.53, 6.70, 6.78, 7.18, 7.22
])

data_classB = np.array([
    3.54, 3.88, 4.24, 4.30, 4.30, 4.70, 4.75, 4.97, 5.21, 5.42,
    5.60, 5.77, 5.87, 5.94, 5.95, 6.04, 6.05, 6.15, 6.19, 6.21,
    6.33, 6.41, 6.43, 6.49, 6.52, 6.58, 6.60, 6.63, 6.65, 6.75,
    6.90, 6.92, 7.03, 7.08, 7.18, 7.29, 7.33, 7.41, 7.41, 7.46,
    7.61, 7.67, 7.68, 7.68, 7.78, 7.96, 8.03, 8.12, 8.20, 8.22,
    8.33, 8.36, 8.44, 8.45, 8.49, 8.75, 8.76, 9.14, 9.20, 9.86
])


def triangular_k(x):
    x = np.array(x)
    calculated_value = np.zeros_like(x, dtype=float)
    kernel_mask = np.abs(x) <= 1
    calculated_value[kernel_mask] = 1 - np.abs(x[kernel_mask])
    return calculated_value

def gaussian_kernel(x):
    x = np.array(x)
    return (1 / sqrt(2 * pi)) * np.exp(-0.5 * x**2)

def find_density(samples, datas, kernel_function, kernel_width):
    n = len(samples)
    estimated_density = np.zeros_like(datas, dtype=float)
    for i, data in enumerate(datas):
        x = (data - samples) / kernel_width
        estimated_density[i] = np.sum(kernel_function(x))
    estimated_density /= (n * kernel_width)
    return estimated_density


def plot_density(ax, datas, density, title, color='blue'):
    ax.plot(datas, density, color=color, linewidth=2)
    ax.fill_between(datas, density, color=color, alpha=0.25)  # ✅ Fill area under curve
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("x")
    ax.set_ylabel("Estimated Density")
    ax.grid(True, linestyle='--', alpha=0.5)



datas = np.linspace(0, 10, 500)

class_a_tringle = find_density(data_classA, datas, triangular_k, 1)
class_b_tringle= find_density(data_classB, datas, triangular_k, 1)
class_a_gauss = find_density(data_classA, datas, gaussian_kernel, 1)
class_b_gauss = find_density(data_classB, datas, gaussian_kernel, 1)


fig, axes = plt.subplots(2, 2, figsize=(10, 8))

plot_density(axes[0, 0], datas, class_a_tringle, "Class A - Triangular Kernel", color='red')
plot_density(axes[0, 1], datas, class_a_gauss, "Class A - Gaussian Kernel", color='green')
plot_density(axes[1, 0], datas, class_b_tringle, "Class B - Triangular Kernel", color='blue')
plot_density(axes[1, 1], datas, class_b_gauss, "Class B - Gaussian Kernel", color='purple')

plt.suptitle("Estimated Probability Density Functions for Example 4.2", fontsize=13, y=1.03)
plt.tight_layout()
plt.show()
