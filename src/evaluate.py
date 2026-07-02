from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from dataset import get_dataloaders
from model import LightCNN1D


CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]


def evaluate():
    # ===== 路径 =====
    model_path = Path("../results/models/best_model.pth")
    fig_dir = Path("../results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ===== 设备 =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ===== 数据 =====
    _, test_loader = get_dataloaders(batch_size=64, num_workers=0)

    # ===== 模型 =====
    model = LightCNN1D(num_classes=6).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ===== 指标 =====
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)
    cm = confusion_matrix(all_labels, all_preds)

    print("-" * 50)
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("-" * 50)
    print("Classification Report:")
    print(report)

    # ===== 混淆矩阵可视化 =====
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    save_path = fig_dir / "confusion_matrix.png"
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Confusion matrix saved to: {save_path}")


if __name__ == "__main__":
    evaluate()