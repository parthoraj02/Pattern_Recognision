import numpy as np
import csv
import matplotlib.pyplot as plt

def load_dataset(file_path):
    features, labels = [], []
    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            features.append(list(map(float, row[:-1])))
            labels.append(row[-1])
    return np.array(features), np.array(labels)


def find_distance(a, b):

    d = a - b
    squr_d = d ** 2
    sum_squr = np.sum(squr_d)
    distance = np.sqrt(sum_squr)
    #print("Euclidean distance:", distance)
    return distance


def find_onetest(X_train, y_train, x_test, k):
    distances = []
    for i in X_train:
        distances.append(find_distance(x_test, i))
    distances = np.array(distances)

    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = y_train[nearest_indices]
    unique_labels, counts = np.unique(nearest_labels, return_counts=True)
    max_label = unique_labels[np.argmax(counts)]
    return max_label


def find_alltest(x_train, y_train, X_test, k):
    all_predic = []
    for x_test in X_test:
        pred_label = find_onetest(x_train, y_train, x_test, k)
        all_predic.append(pred_label)
    return np.array(all_predic)


def accuracy_score(y_true, y_pred):
    correct = 0
    total_samples = len(y_true)
    for i in range(total_samples):
        if y_true[i] == y_pred[i]:
            correct += 1
    accuracy_percent = (correct / total_samples) * 100
    return accuracy_percent

if __name__ == "__main__":

    X, y = load_dataset("/home/partho/Documents/4_2 term/iris.csv")


    np.random.seed(25)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]


    train_ratio = 0.7
    split = int(len(X) * train_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    k_values = [1, 3, 5, 7, 9]
    accuracies = []

    for k in k_values:
        predictions = find_alltest(X_train, y_train, X_test, k)
        acc = accuracy_score(y_test, predictions)
        accuracies.append(acc)
        print(f"k = {k} → Accuracy = {acc:.2f}%")

    
    plt.scatter(k_values, accuracies, color="blue", s=50)
    plt.title("k-NN Classification Accuracy on Iris Dataset")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("Accuracy (%)")
    plt.grid(True)
    plt.show()
