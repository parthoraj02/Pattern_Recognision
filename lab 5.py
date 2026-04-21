# ===========================================================
# kNN-select.py — Select best k using Leave-One-Out Cross Validation
# Command format:
#     python3 kNN-select.py <train-set-file> <test-set-file> <k1> <k2> <k3>
# ===========================================================

import numpy as np
import sys

# -------------------------------
# 1️⃣ Simple ARFF reader
# -------------------------------
def load_arff(file_path):
    X, y = [], []
    labels = []
    data_started = False

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if line.lower().startswith('@attribute') and 'class' in line.lower():
                parts = line.split('{')
                if len(parts) > 1:
                    labels = parts[1].replace('}', '').split(',')
                    labels = [l.strip() for l in labels]
            if line.lower().startswith('@data'):
                data_started = True
                continue
            if data_started:
                parts = line.split(',')
                X.append(list(map(float, parts[:-1])))
                y.append(parts[-1])
    return np.array(X), np.array(y), labels


# -------------------------------
# 2️⃣ Euclidean distance
# -------------------------------
def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


# -------------------------------
# 3️⃣ kNN prediction
# -------------------------------
def knn_predict_one(X_train, y_train, x_test, k, class_labels):
    distances = np.array([euclidean(x_test, x) for x in X_train])
    nearest_idx = np.argsort(distances)[:k]
    nearest_labels = y_train[nearest_idx]

    if np.all([v.replace('.', '', 1).isdigit() for v in nearest_labels]):
        nearest_labels = nearest_labels.astype(float)
        return np.mean(nearest_labels)

    unique, counts = np.unique(nearest_labels, return_counts=True)
    max_vote = np.max(counts)
    winners = unique[counts == max_vote]
    if len(winners) > 1 and class_labels:
        for label in class_labels:
            if label in winners:
                return label
    return winners[0]


# -------------------------------
# 4️⃣ LOOCV for best k
# -------------------------------
def loocv_best_k(X, y, k_list, class_labels):
    best_k, best_err = None, float('inf')
    for k in k_list:
        total_err = 0
        for i in range(len(X)):
            X_train = np.delete(X, i, axis=0)
            y_train = np.delete(y, i)
            x_val = X[i]
            y_val = y[i]
            y_pred = knn_predict_one(X_train, y_train, x_val, k, class_labels)
            if y_val.replace('.', '', 1).isdigit():
                total_err += abs(float(y_pred) - float(y_val))
            else:
                if y_pred != y_val:
                    total_err += 1
        avg_err = total_err / len(X)
        if avg_err < best_err:
            best_err = avg_err
            best_k = k
    return best_k


# -------------------------------
# 5️⃣ MAIN
# -------------------------------
def main():
    if len(sys.argv) != 6:
        print("Usage: python3 kNN-select.py <train-set-file> <test-set-file> <k1> <k2> <k3>")
        sys.exit(1)

    train_file, test_file = sys.argv[1], sys.argv[2]
    k_list = [int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])]

    X_train, y_train, class_labels = load_arff(train_file)
    X_test, y_test, _ = load_arff(test_file)

    task = "regression" if np.all([v.replace('.', '', 1).isdigit() for v in y_train]) else "classification"

    best_k = loocv_best_k(X_train, y_train, k_list, class_labels)
    print(best_k)  # print chosen k first

    if task == "classification":
        correct = 0
        for i in range(len(X_test)):
            pred = knn_predict_one(X_train, y_train, X_test[i], best_k, class_labels)
            actual = y_test[i]
            print(pred, actual)
            if pred == actual:
                correct += 1
        print(f"Correctly classified: {correct} / {len(X_test)}")

    else:
        total_err = 0
        for i in range(len(X_test)):
            pred = knn_predict_one(X_train, y_train, X_test[i], best_k, class_labels)
            actual = float(y_test[i])
            print(f"{pred:.4f} {actual}")
            total_err += abs(pred - actual)
        mae = total_err / len(X_test)
        print(f"Mean Absolute Error: {mae:.4f} / Total: {len(X_test)}")


if __name__ == "__main__":
    main()
