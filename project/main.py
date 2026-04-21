import matplotlib.pyplot as plt
import numpy as np

# Data from your table
optimizers = ['Adam', 'SGD', 'Adagrad', 'Nadam', 'RMSprop']
learning_rates = [0.001, 0.0001, 0.01]

# Scores: [Precision, Recall, F1, Accuracy] (here we use Accuracy for simplicity)
accuracy = {
    'Adam': [98.26, 55.27, 51.95],
    'SGD': [15.15, 12.25, 17.20],
    'Adagrad': [15.65, 13.16, 40.00],
    'Nadam': [98.29, 55.75, 84.08],
    'RMSprop': [95.66, 48.09, 10.10]
}

# Set up the figure
fig, ax = plt.subplots(figsize=(12, 6))

# Width of each bar
bar_width = 0.2

# Positions of the bars on x-axis
x = np.arange(len(optimizers))

# Plot bars for each learning rate
for i, lr in enumerate(learning_rates):
    acc_values = [accuracy[opt][i] for opt in optimizers]
    ax.bar(x + i*bar_width, acc_values, width=bar_width, label=f'LR={lr}')

# Labels and title
ax.set_xlabel('Optimizer', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Optimizer vs Learning Rate Accuracy Comparison', fontsize=14)
ax.set_xticks(x + bar_width)
ax.set_xticklabels(optimizers)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()
