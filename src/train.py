from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import LightCNN1D


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            preds = outputs.argmax(dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    acc = correct / total
    return acc


def train():
    # ===== 配置 =====
    batch_size = 64
    num_epochs = 10
    learning_rate = 1e-3
    num_workers = 0

    save_dir = Path("../results/models")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "best_model.pth"

    # ===== 设备 =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ===== 数据 =====
    train_loader, test_loader = get_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers
    )

    # ===== 模型 =====
    model = LightCNN1D(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_acc = 0.0

    # ===== 训练 =====
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(x)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader, device)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

        # 保存最优模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved to: {save_path}")

    print("-" * 50)
    print(f"Training finished. Best Test Acc: {best_acc:.4f}")


if __name__ == "__main__":
    train()