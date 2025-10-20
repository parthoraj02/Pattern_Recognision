import csv

# Function to load dataset from CSV file
def load_dataset(filename):
    dataset = []
    with open(filename, 'r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)
        for row in csv_reader:
            if not row:  # skip empty rows
                continue
            # Convert first 4 values to float (features), keep last as string (label)
            features = list(map(float, row[:-1]))
            label = row[-1]
            dataset.append((features, label))
    return dataset

# Example usage
filename = "/home/partho/Documents/4_2 term/Iris.csv"  # make sure this file is in the same folder
data = load_dataset(filename)

# Print first 5 rows to check
for i in range(5):
    print(data[i])
