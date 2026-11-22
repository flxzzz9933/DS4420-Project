import numpy as np


class VanillaRNN:
    """One tanh recurrent layer and one linear output, trained with NumPy."""

    def __init__(self, input_size, hidden_size, seed=42):
        self.rng = np.random.default_rng(seed)
        self.parameters = {
            "Wx": self.rng.normal(0, 1 / np.sqrt(input_size), (input_size, hidden_size)),
            "Wh": self.rng.normal(0, 0.5 / np.sqrt(hidden_size), (hidden_size, hidden_size)),
            "bh": np.zeros(hidden_size),
            "Wy": self.rng.normal(0, 1 / np.sqrt(hidden_size), (hidden_size, 1)),
            "by": np.zeros(1),
        }

    def _forward(self, X):
        p = self.parameters
        batch_size, steps, _ = X.shape
        hidden = np.zeros((batch_size, steps + 1, p["bh"].size))
        for t in range(steps):
            hidden[:, t + 1] = np.tanh(
                X[:, t] @ p["Wx"] + hidden[:, t] @ p["Wh"] + p["bh"]
            )
        prediction = hidden[:, -1] @ p["Wy"] + p["by"]
        return prediction, hidden

    def predict(self, X):
        prediction, _ = self._forward(X)
        return prediction

    def _gradients(self, X, y):
        p = self.parameters
        prediction, hidden = self._forward(X)
        grad = {name: np.zeros_like(value) for name, value in p.items()}
        d_prediction = 2 * (prediction - y) / len(y)
        grad["Wy"] = hidden[:, -1].T @ d_prediction
        grad["by"] = d_prediction.sum(axis=0)
        d_hidden = d_prediction @ p["Wy"].T

        for t in range(X.shape[1] - 1, -1, -1):
            d_activation = d_hidden * (1 - hidden[:, t + 1] ** 2)
            grad["Wx"] += X[:, t].T @ d_activation
            grad["Wh"] += hidden[:, t].T @ d_activation
            grad["bh"] += d_activation.sum(axis=0)
            d_hidden = d_activation @ p["Wh"].T

        return grad

    def fit(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, lr=0.001):
        first = {name: np.zeros_like(p) for name, p in self.parameters.items()}
        second = {name: np.zeros_like(p) for name, p in self.parameters.items()}
        step = 0
        history = {"train": [], "val": []}
        best_loss = float("inf")
        best_parameters = None

        for _ in range(epochs):
            order = self.rng.permutation(len(X_train))
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                grad = self._gradients(X_train[batch], y_train[batch])
                step += 1

                # Adam updates each parameter using moving averages of its gradients.
                for name, value in self.parameters.items():
                    g = grad[name]
                    first[name] = 0.9 * first[name] + 0.1 * g
                    second[name] = 0.999 * second[name] + 0.001 * g**2
                    mean = first[name] / (1 - 0.9**step)
                    variance = second[name] / (1 - 0.999**step)
                    value -= lr * mean / (np.sqrt(variance) + 1e-8)

            train_loss = np.mean((self.predict(X_train) - y_train) ** 2)
            val_loss = np.mean((self.predict(X_val) - y_val) ** 2)
            history["train"].append(train_loss)
            history["val"].append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_parameters = {name: value.copy() for name, value in self.parameters.items()}

        self.parameters = best_parameters
        return history
