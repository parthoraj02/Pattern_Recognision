import csv
import math
import random

def load_dataset(filename):
    dataset = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            if not row:
                continue
            features = list(map(float, row[1:-1]))
            label = row[-1]
            dataset.append((features, label))
    return dataset

def train_test(dataset, train_ratio):
    random.shuffle(dataset)
    train_size = int(len(dataset) * train_ratio)
    return dataset[:train_size], dataset[train_size:]

def calc_mean(values):
    total = 0.0
    for v in values:
        total += v
    return total / len(values)

def calc_stdev(values):
    mu = calc_mean(values)
    total = 0.0
    for v in values:
        total += (v - mu) ** 2
    variance = total / (len(values) - 1)   # variance
    return math.sqrt(variance)


#summarization

def summarize_dataset(dataset):
    summaries = {}
    separated = {}

    for features, label in dataset:
        if label not in separated:
            separated[label] = []
        separated[label].append(features)

    for label in separated:
        instances = separated[label]
        n_features = len(instances[0])
        feature_stats = []


        for col in range(n_features):
            col_values = []
            for row in instances:
                col_values.append(row[col])

            mu = calc_mean(col_values)
            sd = calc_stdev(col_values)
            feature_stats.append((mu, sd))

        summaries[label] = feature_stats

    return summaries, separated





def gaussian_prob(x, mean, stdev):


    if stdev == 0:  # division by zero এড়ানোর জন্য
        return 1.0 if x == mean else 0.0

    #  (x - mu)^2
    numerator = (x - mean) ** 2
    denominator = 2 * (stdev ** 2)
    exponent = math.exp(-(numerator / denominator))
    prob = (1 / (math.sqrt(2 * math.pi) * stdev)) * exponent


    return prob


# Class Prob
def class_prob(summaries, input_features, class_priors):

    probabilities = {}
    for label, feature_summaries in summaries.items():
        print(f"\n===== Class: {label} =====")
        prob = class_priors[label]
        print(f"Start with Prior P({label}) = {prob:.4f}")

        for i in range(len(feature_summaries)):
            mean, stdev = feature_summaries[i]
            x = input_features[i]

            p = gaussian_prob(x, mean, stdev)
            prob *= p

            print(f"After Feature {i + 1}: Multiply => prob = {prob:.12e}")

        probabilities[label] = prob
        print(f"Combined likelihood for {label} = {prob:.12e}")
    return probabilities


def predict(summaries, input_features, class_priors):

    probabilities = class_prob(summaries, input_features, class_priors)

    #total_prob = sum(probabilities.values())
    total_prob = 0.0
    for label in probabilities:
        total_prob += probabilities[label]

    print("Total probability (evidence) =", total_prob)


    normalized = {}
    for label in probabilities:
        if total_prob == 0:
            normalized[label] = 0.0
        else:
            normalized[label] = probabilities[label] / total_prob

    for label in normalized:
        print(f"P({label}|x) = {normalized[label]:.4f}")

    predicted_class = max(normalized, key=normalized.get)

    print("\n=== Normalized Posterior Probabilities ===")
    for lab, val in normalized.items():
        print(f"P({lab}|x) = {val:.4f}")

    print(f"\nFinal Prediction: {predicted_class}")

    return predicted_class, normalized


# Evaluate

def evaluate(train, test):
    summaries, separated = summarize_dataset(train)


    total_train = len(train)
    class_priors = {label: len(instances) / total_train for label, instances in separated.items()}

    correct = 0
    for features, true_label in test:
        predicted_label, probs = predict(summaries, features, class_priors)
        result = "Correct" if predicted_label == true_label else "Wrong"

        print(f"Test Sample: {features}")
        print(f"Predicted: {predicted_label}")
        print(f"Probabilities: {probs}")
        print(f"Result: {result}\n")

        if result == "Correct":
            correct += 1

    accuracy = (correct / len(test)) * 100
    print(f"Overall Accuracy: {accuracy:.2f}%")



if __name__ == "__main__":
    filename = "/home/partho/Documents/4_2 term/Iris.csv"
    dataset = load_dataset(filename)

    train_ratio = float(input("Enter training ratio : "))
    train, test = train_test(dataset, train_ratio)

    evaluate(train, test)
