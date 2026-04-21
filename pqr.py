import numpy as np
import sys

def load(file_path):
    X, y, labels = [], [], []
    start = False  # Flag to indicate if we reached the @data section

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue

            # Capture class labels from @attribute line
            if line.lower().startswith('@attribute') and 'class' in line.lower():
                if '{' in line:
                    labels = [l.strip() for l in line.split('{')[1].replace('}', '').split(',')]

            # Start reading data
            elif line.lower().startswith('@data'):
                start = True
                continue

            # Read the actual data
            elif start:
                values = line.split(',')
                X.append([float(v) for v in values[:-1]])
                y.append(values[-1])

    return np.array(X), np.array(y), labels



def distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


# -------------------------------
# 3️⃣ kNN prediction
# -------------------------------
def knn(X_train, y_train, x_test, k, class_labels):
    distances = np.array([distance(x_test, x) for x in X_train])
    n_ind = np.argsort(distances)[:k]  # renamed from nearest_idx
    n_class = y_train[n_ind]           # renamed from nearest_labels

    # Regression case
    if np.all([v.replace('.', '', 1).isdigit() for v in n_class]):
        n_class = n_class.astype(float)
        return np.mean(n_class)


    unique, counts = np.unique(n_class, return_counts=True)
    max_vote = np.max(counts)
    find = unique[counts == max_vote]  # renamed from winners

    # Tie-breaker: order in ARFF
    if len(find) > 1 and class_labels:
        for label in class_labels:
            if label in find:
                return label
    return find[0]


def main():
    if len(sys.argv) != 4:
        print("Usage: python3 kNN.py <train-set-file> <test-set-file> <k>")
        sys.exit(1)

    train_file, test_file, k = sys.argv[1], sys.argv[2], int(sys.argv[3])

    X_train, y_train, class_labels = load(train_file)
    X_test, y_test, _ = load(test_file)

    # Detect task
    task = "reg" if np.all([v.replace('.', '', 1).isdigit() for v in y_train]) else "find_class"

    print(k)  # first line must show k

    if task == "find_class":
        correct = 0
        for i in range(len(X_test)):
            pred = knn(X_train, y_train, X_test[i], k, class_labels)
            actual = y_test[i]
            print(pred, actual)
            if pred == actual:
                correct += 1
        print(f"Correctly classified: {correct} / {len(X_test)}")

    else:
        total_err = 0
        for i in range(len(X_test)):
            pred = knn(X_train, y_train, X_test[i], k, class_labels)
            actual = float(y_test[i])
            print(f"{pred:.4f} {actual}")
            total_err += abs(pred - actual)
        mae = total_err / len(X_test)
        print(f"Mean Absolute Error: {mae:.4f} / Total: {len(X_test)}")


if __name__ == "__main__":
    main()