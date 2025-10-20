import csv
import math
import random
from fileinput import filename
from pyexpat import features
from statistics import variance


def load_dataset(filename):
    dataset=[]
    with open(filename,'r') as file:
        csv_reader= csv.reader(file)
        next(csv_reader)
        for row in csv_reader:
            if not row:
                continue
            features=list(map(float,row[:-1]))
            label=row[-1]
            dataset.append(features,label)

    return dataset
def split_data(dataset,train_ratio):
    random.shuffle(dataset)
    train_size=int (len(dataset)*train_ratio)
    return dataset[:train_size],dataset[train_size:]
def mean(numbers):
    return sum(numbers)/float(len(numbers))
def st_dev(numbers):
    avg=mean(numbers)
    variance= sum([(x - avg) ** 2 for x in numbers]) / float(len(numbers) - 1)
    return math.sqrt(variance)