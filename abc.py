import numpy as np
import sys


def load(file_path):
    X, y, labels = [], [], []
    start = False

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue

            # Capture class labels
            if line.lower().startswith('@attribute') and 'class' in line.lower():
                if '{' in line:
                    labels = [l.strip() for l in line.split('{')[1].replace('}', '').split(',')]

            # Detect @data
            elif line.lower().startswith('@data'):
                start = True
                continue

            # Read data rows
            elif start:
                values = line.split(',')
                X.append([float(v) for v in values[:-1]])
                y.append(values[-1])

    return np.array(X), np.array(y), labels


# --------------------------------------
# 2️⃣ Euclidean Distance
# --------------------------------------
def distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


# --------------------------------------
# 3️⃣ Check numeric type
# --------------------------------------
def is_numeric(arr):
    return np.all([v.replace('.', '', 1).isdigit() for v in arr])


# --------------------------------------
# 4️⃣ kNN core function
# --------------------------------------
def knn(X_train, y_train, x_test, k, class_labels):
    distances = np.array([distance(x_test, x) for x in X_train])
    n_ind = np.argsort(distances)[:k]
    n_class = y_train[n_ind]

    # Regression
    if is_numeric(n_class):
        n_class = n_class.astype(float)
        return np.mean(n_class)

    # Classification
    unique, counts = np.unique(n_class, return_counts=True)
    max_vote = np.max(counts)
    candidates = unique[counts == max_vote]

    # Tie-breaker (ARFF order)
    if len(candidates) > 1 and class_labels:
        for label in class_labels:
            if label in candidates:
                return label
    return candidates[0]


# --------------------------------------
# 5️⃣ Leave-One-Out Cross Validation (LOOCV)
# --------------------------------------
def loocv_best_k(X, y, k_list, class_labels):
    best_k, best_err = None, float('inf')

    for k in k_list:
        total_err = 0
        for i in range(len(X)):
            X_train = np.delete(X, i, axis=0)
            y_train = np.delete(y, i)
            x_val = X[i]
            y_val = y[i]

            y_pred = knn(X_train, y_train, x_val, k, class_labels)

            if is_numeric(y):
                total_err += abs(float(y_pred) - float(y_val))
            else:
                if y_pred != y_val:
                    total_err += 1

        avg_err = total_err / len(X)
        if avg_err < best_err:
            best_err = avg_err
            best_k = k

    return best_k


# --------------------------------------
# 6️⃣ Classification test
# --------------------------------------
def run_classification(X_train, y_train, X_test, y_test, k, class_labels):
    correct = 0
    for i in range(len(X_test)):
        pred = knn(X_train, y_train, X_test[i], k, class_labels)
        actual = y_test[i]
        print(pred, actual)
        if pred == actual:
            correct += 1
    print(f"Correctly classified: {correct} / {len(X_test)}")


# --------------------------------------
# 7️⃣ Regression test
# --------------------------------------
def run_regression(X_train, y_train, X_test, y_test, k, class_labels):
    total_err = 0
    for i in range(len(X_test)):
        pred = knn(X_train, y_train, X_test[i], k, class_labels)
        actual = float(y_test[i])
        print(f"{pred:.4f} {actual}")
        total_err += abs(pred - actual)

    mae = total_err / len(X_test)
    print(f"Mean Absolute Error: {mae:.4f} / Total: {len(X_test)}")


# --------------------------------------
# 8️⃣ Detect Task Type
# --------------------------------------
def detect_task(y_train):
    return "regression" if is_numeric(y_train) else "classification"


# --------------------------------------
# 9️⃣ Main Function
# --------------------------------------
def main():
    if len(sys.argv) != 6:
        print("Usage: python3 kNN-select.py <train-set-file> <test-set-file> <k1> <k2> <k3>")
        sys.exit(1)

    train_file, test_file = sys.argv[1], sys.argv[2]
    k_list = [int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])]

    X_train, y_train, class_labels = load(train_file)
    X_test, y_test, _ = load(test_file)

    task = detect_task(y_train)

    best_k = loocv_best_k(X_train, y_train, k_list, class_labels)
    print(best_k)  # print chosen k first

    if task == "classification":
        run_classification(X_train, y_train, X_test, y_test, best_k, class_labels)
    else:
        run_regression(X_train, y_train, X_test, y_test, best_k, class_labels)


# --------------------------------------
# 🔟 Entry Point
# --------------------------------------
if __name__ == "__main__":
    main()
