import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from scipy.stats import ttest_rel
from statsmodels.stats.contingency_tables import mcnemar


# ------------------------------
# 1. Data Preparation
# ------------------------------
def load_and_prepare():
    # Dataset contains categorical strings and '?' for missing values
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/breast-cancer.csv"
    cols = ["class", "age", "menopause", "tumor_size", "inv_nodes",
            "node_caps", "deg_malig", "breast", "breast_quad", "irradiat"]

    # Load and treat '?' as NaN
    df = pd.read_csv(url, names=cols, na_values='?')

    # Drop rows with missing values (approx 9 rows)
    df = df.dropna()

    # Features (X) and Target (y)
    # Target is 'class': recurrence-events vs no-recurrence-events
    X_raw = df.drop("class", axis=1)
    y_raw = df["class"]

    # One-Hot Encode categorical features
    X = pd.get_dummies(X_raw, drop_first=True)

    # Encode Target: 0 for 'no-recurrence', 1 for 'recurrence'
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"Successfully loaded data. Shape: {X.shape}")
    print(f"Target classes: {le.classes_}")
    return X, pd.Series(y)


# ------------------------------
# 2. Noise Injection
# ------------------------------
def inject_noise(labels, ratio=0.05):
    noisy = labels.copy()
    n_flip = int(len(labels) * ratio)
    # Randomly select indices to flip
    idx = np.random.choice(labels.index, n_flip, replace=False)
    # Flip binary labels (1-0=1, 1-1=0)
    noisy.loc[idx] = 1 - noisy.loc[idx]
    return noisy


# ------------------------------
# 3. Model Building & Training
# ------------------------------
# Load data
X, y = load_and_prepare()
y_noisy = inject_noise(y, ratio=0.05)

# Stratified Split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y_noisy, test_size=0.3, random_state=42, stratify=y_noisy
)

# Pipelines (Scaling is vital for KNN and Logistic Regression)
model_lr = make_pipeline(StandardScaler(), LogisticRegression(solver='lbfgs'))
model_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

# Fit
model_lr.fit(X_tr, y_tr)
model_knn.fit(X_tr, y_tr)

# Predict
pred_lr = model_lr.predict(X_te)
pred_knn = model_knn.predict(X_te)

# ------------------------------
# 4. Statistical Testing
# ------------------------------

# A. Cross-Validation (10-Fold)
cv_lr = cross_val_score(model_lr, X, y_noisy, cv=10)
cv_knn = cross_val_score(model_knn, X, y_noisy, cv=10)

# B. Paired T-Test on CV scores
t_stat, p_ttest = ttest_rel(cv_lr, cv_knn)

# C. McNemar's Test (On the test set results)
# Contingency table:
# [[Both Correct,             LR Correct/KNN Wrong],
#  [KNN Correct/LR Wrong,     Both Wrong]]
correct_lr = (pred_lr == y_te)
correct_knn = (pred_knn == y_te)

table = [
    [np.sum(correct_lr & correct_knn), np.sum(correct_lr & ~correct_knn)],
    [np.sum(~correct_lr & correct_knn), np.sum(~correct_lr & ~correct_knn)]
]
mc_result = mcnemar(table, exact=True)

# ------------------------------
# 5. Results & Visualization
# ------------------------------
print("\n" + "=" * 30)
print("       FINAL RESULTS")
print("=" * 30)
print(f"LR Test Accuracy:  {accuracy_score(y_te, pred_lr):.4f}")
print(f"KNN Test Accuracy: {accuracy_score(y_te, pred_knn):.4f}")
print("-" * 30)
print(f"Paired t-test p-value: {p_ttest:.4f}")
print(f"McNemar Test p-value:  {mc_result.pvalue:.4f}")
print("=" * 30)

# Plots
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# 1. Boxplot (Updated parameter for Matplotlib 3.9+)
ax[0].boxplot([cv_lr, cv_knn], tick_labels=['Logistic Regression', 'KNN'])
ax[0].set_title('Cross-Validation Accuracy Comparison')
ax[0].set_ylabel('Accuracy Score')
ax[0].grid(axis='y', linestyle='--', alpha=0.6)

# 2. Confusion Matrix (Logistic Regression)
sns.heatmap(confusion_matrix(y_te, pred_lr), annot=True, fmt='d', cmap='Blues', ax=ax[1])
ax[1].set_title('LR Confusion Matrix')
ax[1].set_xlabel('Predicted')
ax[1].set_ylabel('Actual')

plt.tight_layout()
plt.show()