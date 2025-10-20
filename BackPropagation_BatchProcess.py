import numpy as np
import matplotlib.pyplot as plt

def activation_fun(x):
    return 1 / (1 + np.exp(-x))

def forward(X, w_ih, bias_h, w_ho, b_output):
    x_h = np.dot(X, w_ih) + bias_h
    a_hidden = activation_fun(x_h)
    x_out = np.dot(a_hidden, w_ho) + b_output
    a_output = activation_fun(x_out)
    return a_hidden, a_output

def calculate_error(y_true, a_output, a_hidden, w_ho):
    delta_output = a_output * (1 - a_output) * (y_true - a_output)
    delta_hidden = a_hidden * (1 - a_hidden) * np.dot(delta_output, w_ho.T)
    return delta_output, delta_hidden

def update_weights(X, a_hidden, delta_output, delta_hidden,
                   w_ih, w_ho, bias_h, b_output, c):
    w_ho = w_ho + c * np.dot(a_hidden.T, delta_output)
    b_output = b_output + c * np.sum(delta_output, axis=0, keepdims=True)
    w_ih = w_ih + c * np.dot(X.T, delta_hidden)
    bias_h = bias_h + c * np.sum(delta_hidden, axis=0, keepdims=True)
    return w_ih, w_ho, bias_h, b_output

def train(X, y, hidden_size=4, c=0.5, epochs=100):
    np.random.seed(1)
    input_size = X.shape[1]
    output_size = 1
    w_ih = np.random.uniform(-1, 1, (input_size, hidden_size))
    w_ho = np.random.uniform(-1, 1, (hidden_size, output_size))
    bias_h = np.zeros((1, hidden_size))
    b_output = np.zeros((1, output_size))

    for epoch in range(epochs):
        a_h, a_o = forward(X, w_ih, bias_h, w_ho, b_output)
        loss = np.mean((y - a_o)**2)
        delta_o, delta_h = calculate_error(y, a_o, a_h, w_ho)
        w_ih, w_ho, bias_h, b_output = update_weights(
            X, a_h, delta_o, delta_h, w_ih, w_ho, bias_h, b_output, c
        )
        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}: Loss = {loss:.5f}")

    return w_ih, w_ho, bias_h, b_output

train_data = np.loadtxt("/home/partho/Downloads/train_data.csv", delimiter=",", skiprows=1)
test_data = np.loadtxt("/home/partho/Downloads/test_data.csv", delimiter=",", skiprows=1)

X_train = train_data[:, :2]
y_train = train_data[:, 2].reshape(-1, 1)

X_test = test_data[:, :2]
y_test = test_data[:, 2].reshape(-1, 1)

hidden_size = 4
learning_rate = 0.5
epochs = 200

w_ih, w_ho, b1, b2 = train(X_train, y_train, hidden_size, learning_rate, epochs)

ah_t, ao_t = forward(X_test, w_ih, b1, w_ho, b2)
pred = (ao_t > 0.5).astype(int)
correct_predictions = np.sum(pred == y_test)
total_samples = y_test.shape[0]
accuracy = (correct_predictions / total_samples) * 100
print(f"\nFinal Test Accuracy: {accuracy:.2f}%")

x_min, x_max = X_train[:,0].min()-0.2, X_train[:,0].max()+0.2
y_min, y_max = X_train[:,1].min()-0.2, X_train[:,1].max()+0.2
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                     np.arange(y_min, y_max, 0.01))
grid = np.c_[xx.ravel(), yy.ravel()]

a_h_g, a_o_g = forward(grid, w_ih, b1, w_ho, b2)
Z = a_o_g.reshape(xx.shape)

plt.contourf(xx, yy, Z, levels=[0,0.5,1], cmap="RdBu", alpha=0.4)
plt.scatter(X_train[:,0], X_train[:,1], c=y_train.ravel(), cmap="bwr", edgecolors='k')
plt.title("Decision Boundary")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()
