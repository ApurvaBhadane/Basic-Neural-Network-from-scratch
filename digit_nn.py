
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")  # works without a display; image is saved to a file
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
GLYPHS = {
    0: [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    1: ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    2: [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    3: ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    4: ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    5: ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    6: ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    7: ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    8: [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    9: [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
}
SIZE = 12  # image is SIZE x SIZE


def make_synthetic_digits(n, rng, noise=0.20, flip=0.02):
    """Render 5x7 digit glyphs on a 12x12 canvas with shift, noise, pixel flips."""
    X = np.zeros((n, SIZE, SIZE))
    y = rng.integers(0, 10, size=n)
    for i, d in enumerate(y):
        glyph = np.array([[c == "#" for c in row] for row in GLYPHS[d]], float)
        r = 2 + rng.integers(-2, 3)  # random vertical shift
        c = 3 + rng.integers(-2, 3)  # random horizontal shift
        X[i, r:r + 7, c:c + 5] = glyph * rng.uniform(0.7, 1.0)
    X += rng.normal(0, noise, X.shape)
    mask = rng.random(X.shape) < flip
    X[mask] = 1 - X[mask]
    X = np.clip(X, 0, 1)
    return X.reshape(n, -1), y


def load_mnist(path):
    d = np.load(path)
    xtr = d["x_train"].reshape(-1, 784) / 255.0
    xte = d["x_test"].reshape(-1, 784) / 255.0
    return xtr, d["y_train"], xte, d["y_test"], 28


# --------------------------------------------------------------------------
# 2. Neural network
# --------------------------------------------------------------------------
def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y, k=10):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1
    return out


class NeuralNetwork:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        # He initialisation (good match for ReLU)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.probs = softmax(self.z2)
        return self.probs

    @staticmethod
    def loss(probs, y):
        """Mean categorical cross-entropy."""
        return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))

    def backward(self, y, lr):
        n = len(y)
        dz2 = (self.probs - one_hot(y, self.probs.shape[1])) / n  # softmax+CE
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(self.z1)
        dW1 = self.X.T @ dz1
        db1 = dz1.sum(axis=0)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def predict(self, X):
        return self.forward(X).argmax(axis=1)


def accuracy(model, X, y):
    return float((model.predict(X) == y).mean())


# --------------------------------------------------------------------------
# 3. Training + visualisation
# --------------------------------------------------------------------------
def train(model, Xtr, ytr, Xte, yte, epochs, lr, batch, seed=1):
    rng = np.random.default_rng(seed)
    hist = {"loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), batch):
            b = idx[s:s + batch]
            model.forward(Xtr[b])
            model.backward(ytr[b], lr)
        tr_loss = model.loss(model.forward(Xtr), ytr)
        te_loss = model.loss(model.forward(Xte), yte)
        hist["loss"].append(tr_loss)
        hist["test_loss"].append(te_loss)
        hist["train_acc"].append(accuracy(model, Xtr, ytr))
        hist["test_acc"].append(accuracy(model, Xte, yte))
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"epoch {ep:3d} | loss {tr_loss:.4f} | test loss {te_loss:.4f} "
                  f"| train acc {hist['train_acc'][-1]:.3f} "
                  f"| test acc {hist['test_acc'][-1]:.3f}")
    return hist


def confusion_matrix(y_true, y_pred, k=10):
    m = np.zeros((k, k), int)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def visualise(model, hist, Xte, yte, side, out="results.png"):
    pred = model.predict(Xte)
    cm = confusion_matrix(yte, pred)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 6)

    ax = fig.add_subplot(gs[0:2, 0:2])
    ax.plot(hist["loss"], label="train")
    ax.plot(hist["test_loss"], label="test")
    ax.set(title="Cross-entropy loss", xlabel="epoch", ylabel="loss")
    ax.legend(); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[0:2, 2:4])
    ax.plot(hist["train_acc"], label="train")
    ax.plot(hist["test_acc"], label="test")
    ax.set(title="Accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1.02))
    ax.legend(); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[0:2, 4:6])
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(title="Confusion matrix", xlabel="predicted", ylabel="true",
           xticks=range(10), yticks=range(10))

    # sample predictions (green = correct, red = wrong)
    for k in range(6):
        ax = fig.add_subplot(gs[2, k])
        ax.imshow(Xte[k].reshape(side, side), cmap="gray")
        ok = pred[k] == yte[k]
        ax.set_title(f"pred {pred[k]} (true {yte[k]})", fontsize=9,
                     color="green" if ok else "red")
        ax.axis("off")

    fig.suptitle(f"NumPy neural network - final test accuracy "
                 f"{hist['test_acc'][-1]*100:.1f}%", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--mnist", type=str, default=None, help="path to mnist.npz")
    p.add_argument("--out", type=str, default="results.png")
    a = p.parse_args()

    if a.mnist:
        Xtr, ytr, Xte, yte, side = load_mnist(a.mnist)
        print("Using MNIST")
    else:
        rng = np.random.default_rng(42)
        Xtr, ytr = make_synthetic_digits(15000, rng)
        Xte, yte = make_synthetic_digits(1000, rng)
        side = SIZE
        print("Using synthetic digits (pass --mnist mnist.npz for real MNIST)")

    model = NeuralNetwork(Xtr.shape[1], a.hidden, 10)
    hist = train(model, Xtr, ytr, Xte, yte, a.epochs, a.lr, a.batch)
    print(f"\nFinal test accuracy: {hist['test_acc'][-1]*100:.2f}%")
    visualise(model, hist, Xte, yte, side, a.out)


if __name__ == "__main__":
    main()