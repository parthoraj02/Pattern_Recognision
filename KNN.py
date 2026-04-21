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


            if line.lower().startswith('@attribute') and 'class' in line.lower():
                if '{' in line:
                    labels = [l.strip() for l in line.split('{')[1].replace('}', '').split(',')]


            elif line.lower().startswith('@data'):
                start = True
                continue


            elif start:
                values = line.split(',')
                X.append([float(v) for v in values[:-1]])
                y.append(values[-1])

    return np.array(X), np.array(y), labels



def distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def knn(X_train, y_train, x_test, k, class_labels):
    distances = np.array([distance(x_test, x) for x in X_train])
    n_ind = np.argsort(distances)[:k]
    n_class = y_train[n_ind]


    if np.all([v.replace('.', '', 1).isdigit() for v in n_class]):
        n_class = n_class.astype(float)
        return np.mean(n_class)


    uniq_classs, counts = np.unique(n_class, return_counts=True)
    max = np.max(counts)
    find = uniq_classs[counts == max]


    if len(find) > 1 and class_labels:
        for label in class_labels:
            if label in find:
                return label
    return find[0]



def classification(X_train, y_train, X_test, y_test, k, class_labels):
    correct = 0
    for i in range(len(X_test)):
        pred = knn(X_train, y_train, X_test[i], k, class_labels)
        actual = y_test[i]
        print(pred, actual)
        if pred == actual:
            correct += 1
    acc=correct/len(X_test)
    print(f"Correctly classified: {correct} / {len(X_test)}")
    print(f"accuracy :{acc}")


def regression(X_train, y_train, X_test, y_test, k, class_labels):
    total_err = 0
    for i in range(len(X_test)):
        pred = knn(X_train, y_train, X_test[i], k, class_labels)
        actual = float(y_test[i])
        print(f"{pred:.4f} {actual}")
        total_err += abs(pred - actual)
    mae = total_err / len(X_test)
    print(f"Mean Absolute Error: {mae:.4f} / Total: {len(X_test)}")

def find_task(y_train):
    return "regression"  if np.all([v.replace('.', '', 1).isdigit() for v in y_train]) else "classification"


def main():
    if len(sys.argv) != 4:
        print("Usage: python3 kNN.py <train-set-file> <test-set-file> <k>")
        sys.exit(1)

    train_file, test_file, k = sys.argv[1], sys.argv[2], int(sys.argv[3])

    X_train, y_train, class_labels = load(train_file)
    X_test, y_test, _ = load(test_file)

    task = find_task(y_train)
    print(k)

    if task == "classification":
        classification(X_train, y_train, X_test, y_test, k, class_labels)
    else:
        regression(X_train, y_train, X_test, y_test, k, class_labels)



if __name__ == "__main__":
    main()
