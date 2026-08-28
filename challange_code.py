"""
CodeToAGI — Deep Learning Series
Episode 12 Challenge Solution
Compare SGD, SGD+Momentum, RMSProp, Adam, AdamW on the same task.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------
# 1. Data
# -------------------------------------------------
def get_data(n_samples=3000, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=2,
        class_sep=1.5,
        random_state=random_state,
    )
    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return (
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
    )


# -------------------------------------------------
# 2. Simple MLP (same architecture every time)
# -------------------------------------------------
class SimpleMLP(nn.Module):
    def __init__(self, in_features=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------
# 3. Training helper
# -------------------------------------------------
def train_with_optimizer(
    optimizer_name,
    model,
    X_train,
    y_train,
    epochs=80,
    lr=0.001,
    batch_size=64,
    seed=42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Re-initialize model weights for fair comparison
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    model.apply(init_weights)

    criterion = nn.BCEWithLogitsLoss()

    if optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name == "SGD+Momentum":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    elif optimizer_name == "RMSProp":
        optimizer = optim.RMSprop(model.parameters(), lr=lr, alpha=0.9)
    elif optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = []
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)

        avg_loss = epoch_loss / len(dataset)
        history.append(avg_loss)

        if (epoch + 1) % 20 == 0:
            print(f"  {optimizer_name:15s} | Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.5f}")

    return history


# -------------------------------------------------
# 4. Main
# -------------------------------------------------
def main():
    print("=" * 65)
    print("EP12 Challenge — Optimizer Comparison")
    print("Same model • Same data • Same LR=0.001 • Same seed")
    print("=" * 65)

    X_train, y_train, _, _ = get_data()

    optimizers = ["SGD", "SGD+Momentum", "RMSProp", "Adam", "AdamW"]
    all_histories = {}

    for name in optimizers:
        print(f"\nTraining with {name}...")
        model = SimpleMLP(in_features=20)
        history = train_with_optimizer(
            name, model, X_train, y_train,
            epochs=80, lr=0.001, seed=42
        )
        all_histories[name] = history

    # ---------- Plot ----------
    plt.figure(figsize=(11, 6))
    colors = {
        "SGD": "#ff5555",
        "SGD+Momentum": "#ffb86c",
        "RMSProp": "#bd93f9",
        "Adam": "#50fa7b",
        "AdamW": "#00BFFF",
    }

    for name, hist in all_histories.items():
        plt.plot(hist, label=name, color=colors[name], linewidth=2.2)

    plt.title("Optimizer Comparison — Loss Curves (identical setup)", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss (BCEWithLogits)")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig("ep12_optimizer_curves.png", dpi=150, bbox_inches="tight")
    print("\n✓ Plot saved → ep12_optimizer_curves.png")
    plt.show()

    # ---------- Summary ----------
    print("\n" + "=" * 65)
    print("Final losses after 80 epochs:")
    for name, hist in all_histories.items():
        print(f"  {name:15s}: {hist[-1]:.6f}")

    fastest = min(all_histories, key=lambda k: all_histories[k][20])  # early convergence
    best_final = min(all_histories, key=lambda k: all_histories[k][-1])
    print(f"\n→ Fastest early convergence : {fastest}")
    print(f"→ Best final loss           : {best_final}")
    print("=" * 65)


if __name__ == "__main__":
    main()
