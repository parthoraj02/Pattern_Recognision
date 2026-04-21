import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(999)

students_per_section = 60
average_A, std_A = 22, 3
average_B, std_B = 14, 3

marks_section_A = np.random.normal(average_A, std_A, students_per_section)
marks_section_B = np.random.normal(average_B, std_B, students_per_section)

marks_section_A = np.clip(marks_section_A, 0, 30)
marks_section_B = np.clip(marks_section_B, 0, 30)

data_A = pd.DataFrame({'Section': ['A']*students_per_section, 'Marks': np.round(marks_section_A, 3)})
data_B = pd.DataFrame({'Section': ['B']*students_per_section, 'Marks': np.round(marks_section_B, 3)})

dataset = pd.concat([data_A, data_B], ignore_index=True)
dataset.to_csv("marks_of_bothSections.csv", index=False)

mean_A = dataset[dataset['Section'] == 'A']['Marks'].mean()
std_A = dataset[dataset['Section'] == 'A']['Marks'].std()
mean_B = dataset[dataset['Section'] == 'B']['Marks'].mean()
std_B = dataset[dataset['Section'] == 'B']['Marks'].std()

print(f"Section A: Mean = {mean_A:.2f}, Std = {std_A:.2f}")
print(f"Section B: Mean = {mean_B:.2f}, Std = {std_B:.2f}")


bins = np.linspace(0, 30, 7)  
plt.figure(figsize=(9,5))
plt.hist(marks_section_A, bins=bins, alpha=0.6, color='#FF6B6B', label='Section A', edgecolor='black')
plt.hist(marks_section_B, bins=bins, alpha=0.6, color='#4ECDC4', label='Section B', edgecolor='black')
plt.axvline(22.5, linestyle='-', color='navy', linewidth=2, label='x = 22.5')
plt.xlabel('Marks', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Score Distribution by Section (6 intervals)', fontsize=14, weight='bold')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
