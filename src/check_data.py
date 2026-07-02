from pathlib import Path
import numpy as np


#数据集根目录
DATA_ROOT = Path(r"D:\BaiduNetdiskDownload\pyfile\IMU_ONNX\data\UCI HAR Dataset")


CHANNEL_FILES = [
    "body_acc_x_{}.txt",
    "body_acc_y_{}.txt",
    "body_acc_z_{}.txt",
    "body_gyro_x_{}.txt",
    "body_gyro_y_{}.txt",
    "body_gyro_z_{}.txt",
]


def load_split(split: str):
    """
    split: 'train' or 'test'
    return:
        X: shape [N, 6, 128]
        y: shape [N]
    """
    inertial_dir = DATA_ROOT / split / "Inertial Signals"

    channel_data = []
    for pattern in CHANNEL_FILES:
        file_path = inertial_dir / pattern.format(split)
        data = np.loadtxt(file_path)  # shape [N, 128]
        channel_data.append(data)

    # 当前 channel_data: list of 6 arrays, each [N, 128]
    # 堆叠后 shape -> [6, N, 128]
    X = np.stack(channel_data, axis=0)

    # 转成 [N, 6, 128]
    X = np.transpose(X, (1, 0, 2))

    y_path = DATA_ROOT / split / f"y_{split}.txt"
    y = np.loadtxt(y_path).astype(int)

    # UCI HAR 标签默认是 1~6，改成 0~5 更方便训练
    y = y - 1

    return X, y


def load_activity_labels():
    label_path = DATA_ROOT / "activity_labels.txt"
    labels = {}

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            idx, name = line.strip().split()
            labels[int(idx) - 1] = name  # 改成 0-based

    return labels


def main():
    print(f"DATA_ROOT = {DATA_ROOT.resolve()}")
    print("-" * 50)

    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    label_map = load_activity_labels()

    print("Train set:")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("\nTest set:")
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    print("\nBasic info:")
    print("dtype of X_train:", X_train.dtype)
    print("dtype of y_train:", y_train.dtype)
    print("num_classes:", len(np.unique(y_train)))
    print("class ids:", np.unique(y_train))

    print("\nActivity label map:")
    for k, v in label_map.items():
        print(f"{k}: {v}")

    print("\nSample check:")
    print("First sample shape:", X_train[0].shape)   # 应该是 (6, 128)
    print("First sample label:", y_train[0])
    print("First sample label name:", label_map[y_train[0]])

    print("\nPer-class counts in train:")
    unique, counts = np.unique(y_train, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"{u} ({label_map[u]}): {c}")


if __name__ == "__main__":
    main()