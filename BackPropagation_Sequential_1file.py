import numpy as np
import matplotlib.pyplot as plt

def feedforward(X, W1, b1, W2, b2):
    net_h = np.dot(X, W1) + b1
    a_h = 1 / (1 + np.exp(-net_h))
    net_o = np.dot(a_h, W2) + b2
    a_o = 1 / (1 + np.exp(-net_o))
    return a_h, a_o

def error_calculation(y_true, a_o, a_h, W2):
    delta_o = (y_true - a_o) * a_o * (1 - a_o)
    delta_h = a_h * (1 - a_h) * np.dot(delta_o, W2.T)
    return delta_o, delta_h

def new_weights(X, a_h, delta_o, delta_h, W1, W2, b1, b2, rate):
    W2 += rate * np.dot(a_h.T, delta_o)
    b2 += rate * delta_o
    W1 += rate * np.dot(X.T, delta_h)
    b1 += rate * delta_h
    return W1, W2, b1, b2

def train_model_sgd(X, y, hidden_size=4, rate=0.5, epochs=200):
    np.random.seed(1)
    input_size = X.shape[1]
    output_size = 1

    W1 = np.random.uniform(0, 1, (input_size, hidden_size))
    W2 = np.random.uniform(0, 1, (hidden_size, output_size))
    b1 = np.zeros((1, hidden_size))
    b2 = np.zeros((1, output_size))

    for epoch in range(epochs):
        epoch_loss = 0
        for i in range(X.shape[0]):
            xi = X[i].reshape(1, -1)
            yi = y[i].reshape(1, -1)
            a_h, a_o = feedforward(xi, W1, b1, W2, b2)
            loss = np.mean((yi - a_o) ** 2)
            epoch_loss += loss
            d_o, d_h = error_calculation(yi, a_o, a_h, W2)
            W1, W2, b1, b2 = new_weights(xi, a_h, d_o, d_h, W1, W2, b1, b2, rate)
        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}: Loss = {epoch_loss / X.shape[0]:.5f}")
    return W1, W2, b1, b2

data = np.loadtxt("/home/partho/Downloads/train.csv", delimiter=",", skiprows=1)
X = data[:, :2]
y = data[:, 2].reshape(-1, 1)

np.random.seed(42)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)

split_idx = int(0.7 * X.shape[0])
train_idx = indices[:split_idx]
test_idx = indices[split_idx:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

hidden_size = 4
rate = 0.5
epochs = 200

W1, W2, b1, b2 = train_model_sgd(X_train, y_train, hidden_size, rate, epochs)

a_h_t, a_o_t = feedforward(X_test, W1, b1, W2, b2)
pred = (a_o_t > 0.5).astype(int)
accuracy = (np.sum(pred == y_test) / y_test.shape[0]) * 100
print(f"\nFinal Test Accuracy: {accuracy:.2f}%")

x_min, x_max = X_train[:,0].min()-0.2, X_train[:,0].max()+0.2
y_min, y_max = X_train[:,1].min()-0.2, X_train[:,1].max()+0.2
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                     np.arange(y_min, y_max, 0.01))
grid = np.c_[xx.ravel(), yy.ravel()]

a_h_g, a_o_g = feedforward(grid, W1, b1, W2, b2)
Z = a_o_g.reshape(xx.shape)

plt.contourf(xx, yy, Z, levels=[0,0.5,1], cmap="RdBu", alpha=0.4)
plt.scatter(X_train[:,0], X_train[:,1], c=y_train.ravel(), cmap="bwr", edgecolors='k')
plt.title("Decision Boundary")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()