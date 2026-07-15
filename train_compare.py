"""
Structural Intelligence Survey - Experimental Comparison
MLP vs CNN vs RNN on MNIST (PyTorch)

This script trains three classic architectures on MNIST and records:
- Test accuracy
- Number of trainable parameters
- Training time
- Per-epoch loss/accuracy curves (saved to results.json + PNGs)
"""

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
d = np.load("data/mnist.npz")

X_train = d["training_images"].reshape(-1, 28, 28).astype(np.float32)
y_train = d["training_labels"].reshape(-1, 10).argmax(axis=1).astype(np.int64)
X_val = d["validation_images"].reshape(-1, 28, 28).astype(np.float32)
y_val = d["validation_labels"].reshape(-1, 10).argmax(axis=1).astype(np.int64)
X_test = d["test_images"].reshape(-1, 28, 28).astype(np.float32)
y_test = d["test_labels"].reshape(-1, 10).argmax(axis=1).astype(np.int64)

print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)


def make_loader(X, y, batch_size=128, shuffle=True):
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val, shuffle=False)
test_loader = make_loader(X_test, y_test, shuffle=False)


# ---------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28->14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14->7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # (B,1,28,28)
        x = self.features(x)
        return self.classifier(x)


class RNNClassifier(nn.Module):
    """Treats each MNIST image as a sequence of 28 rows (28 timesteps, 28 features)."""

    def __init__(self, hidden_size=128):
        super().__init__()
        self.rnn = nn.LSTM(input_size=28, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 10)

    def forward(self, x):
        # x: (B, 28, 28) -> sequence of 28 rows
        out, (h_n, c_n) = self.rnn(x)
        last_hidden = h_n[-1]  # (B, hidden_size)
        return self.fc(last_hidden)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------
# 3. Training / evaluation loop
# ---------------------------------------------------------------
def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            loss_sum += loss.item() * xb.size(0)
            pred = out.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)
    return loss_sum / total, correct / total


def train_model(name, model, epochs=8, lr=1e-3):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    start = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss, running_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            running_n += xb.size(0)

        train_loss = running_loss / running_n
        val_loss, val_acc = evaluate(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"[{name}] epoch {epoch+1}/{epochs} "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    train_time = time.time() - start
    test_loss, test_acc = evaluate(model, test_loader)

    return {
        "name": name,
        "params": count_params(model),
        "train_time_sec": train_time,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "history": history,
    }


# ---------------------------------------------------------------
# 4. Run all three models
# ---------------------------------------------------------------
results = []
EPOCHS = 8

for name, model in [
    ("MLP", MLP()),
    ("CNN", CNN()),
    ("RNN (LSTM)", RNNClassifier()),
]:
    print(f"\n=== Training {name} ===")
    res = train_model(name, model, epochs=EPOCHS)
    results.append(res)

# ---------------------------------------------------------------
# 5. Save results
# ---------------------------------------------------------------
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== Summary ===")
for r in results:
    print(f"{r['name']:12s} | params={r['params']:>8,} | "
          f"train_time={r['train_time_sec']:.1f}s | test_acc={r['test_acc']:.4f}")
