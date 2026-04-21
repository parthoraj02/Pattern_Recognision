import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix as p_confusion_matrix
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



def classification(X_train, y_train, X_test, y_test, class_labels, k_list):
    results = []
    for k in k_list:
        correct = 0
        for i in range(len(X_test)):
            pred = knn(X_train, y_train, X_test[i], k, class_labels)
            if pred == y_test[i]:
                correct += 1
        acc = correct / len(X_test)
        results.append(acc)
    return results



def regression(X_train, y_train, X_test, y_test, class_labels, k_list):
    results = []
    for k in k_list:
        total_err = 0
        for i in range(len(X_test)):
            pred = knn(X_train, y_train, X_test[i], k, class_labels)
            total_err += abs(pred - float(y_test[i]))
        mae = total_err / len(X_test)
        results.append(mae)
    return results



def plot_result(k_list, values, task, dataset_name):
    plt.figure(figsize=(8, 5))
    plt.plot(k_list, values, marker='o')
    plt.xlabel("k")
    if task == "classification":
        plt.ylabel("Test Accuracy")
        plt.title(f"{dataset_name}: Test Accuracy vs k")
    else:
        plt.ylabel("Mean Absolute Error")
        plt.title(f"{dataset_name}: Mean Absolute Error vs k")
    plt.grid(True)
    plt.show()



def confus_matrix(X_train, y_train, X_test, y_test, class_labels, k):
    preds = [knn(X_train, y_train, X_test[i], k, class_labels) for i in range(len(X_test))]
    cm = p_confusion_matrix(y_test, preds, labels=class_labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_labels, yticklabels=class_labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix (k={k})")
    plt.show()



def find_task(y_train):
    return "regression" if np.all([v.replace('.', '', 1).isdigit() for v in y_train]) else "classification"



def main():
    if len(sys.argv) != 3:
        print("Usage: python3 part2_knn.py <train-set-file> <test-set-file>")
        sys.exit(1)

    train_file, test_file = sys.argv[1], sys.argv[2]


    X_train, y_train, class_labels = load(train_file)
    X_test, y_test, _ = load(test_file)


    dataset_name = train_file.split('_')[0].capitalize()
    task = find_task(y_train)
    print(f"Detected dataset: {dataset_name}")
    print(f"Detected task: {task}")


    if task == "classification":
        k_list = [1, 5, 10, 20, 30]
        results = classification(X_train, y_train, X_test, y_test, class_labels, k_list)
    else:
        k_list = [1, 2, 3, 5, 10]
        results = regression(X_train, y_train, X_test, y_test, class_labels, k_list)


    plot_result(k_list, results, task, dataset_name)

    if task == "classification":
        confus_matrix(X_train, y_train, X_test, y_test, class_labels, k=1)
        confus_matrix(X_train, y_train, X_test, y_test, class_labels, k=30)


if __name__ == "__main__":
    main()
