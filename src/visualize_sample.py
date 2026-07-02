from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


DATA_ROOT = Path(r"D:\BaiduNetdiskDownload\pyfile\IMU_ONNX\data\UCI HAR Dataset")

CHANNEL_FILES = [
    "body_acc_x_{}.txt",
    "body_acc_y_{}.txt",
    "body_acc_z_{}.txt",
    "body_gyro_x_{}.txt",
    "body_gyro_y_{}.txt",
    "body_gyro_z_{}.txt",
]

CHANNEL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def load_split(split: str):
    inertial_dir = DATA_ROOT / split / "Inertial Signals"

    channel_data = []
    for pattern in CHANNEL_FILES:
        file_path = inertial_dir / pattern.format(split)
        data = np.loadtxt(file_path)
        channel_data.append(data)

    X = np.stack(channel_data, axis=0)   # [6, N, 128]
    X = np.transpose(X, (1, 0, 2))       # [N, 6, 128]

    y_path = DATA_ROOT / split / f"y_{split}.txt"
    y = np.loadtxt(y_path).astype(int) - 1

    return X, y


def load_activity_labels():
    label_path = DATA_ROOT / "activity_labels.txt"
    labels = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            idx, name = line.strip().split()
            labels[int(idx) - 1] = name
    return labels


def plot_sample(X, y, label_map, sample_idx=0):
    sample = X[sample_idx]   # [6, 128]
    label = y[sample_idx]

    fig, axes = plt.subplots(6, 1, figsize=(10, 12), sharex=True)
    fig.suptitle(f"Sample #{sample_idx} | Label: {label} ({label_map[label]})", fontsize=14)

    for i in range(6):
        axes[i].plot(sample[i])
        axes[i].set_ylabel(CHANNEL_NAMES[i])
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time step")
    plt.tight_layout()
    plt.show()


def main():
    X_train, y_train = load_split("train")
    label_map = load_activity_labels()

    plot_sample(X_train, y_train, label_map, sample_idx=0)


if __name__ == "__main__":
    main()