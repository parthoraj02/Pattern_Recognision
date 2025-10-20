import numpy as np
import matplotlib.pyplot as plt

np.random.seed(2)
n=1000
d1 = np.random.normal(0, 1, 600)
d2 = np.random.normal(5, 1, 400)
data = np.concatenate([d1, d2])

def find_probab(x, data, h):
    n = len(data)
    karnel= np.zeros_like(x, dtype=float)
    for xi in data:
        karnel += (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - xi) / h) ** 2)
    return karnel / (n*h)


d_min = np.min(data)
d_max = np.max(data)

#print(d_max,d_min)
x = np.linspace(d_min -0.5, d_max + 0.5, 500)
h_values=[0.2,0.5,1]


plt.figure(figsize=(10, 6))
plt.hist(data, bins=30, density=True, alpha=0.4, color="blue", label="Histogram")

for h in h_values:
    prob = find_probab(x, data, h)
    plt.plot(x, prob, label=f"h = {h}")

plt.title("Parzen  density estimation with Gaussian karnel")
plt.xlabel("x")
plt.ylabel("Density")
plt.legend()
plt.show()