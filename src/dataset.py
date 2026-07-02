from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# 这里改成你的实际数据路径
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
        X: numpy array, shape [N, 6, 128], dtype float32
        y: numpy array, shape [N], dtype int64
    """
    inertial_dir = DATA_ROOT / split / "Inertial Signals"

    channel_data = []
    for pattern in CHANNEL_FILES:
        file_path = inertial_dir / pattern.format(split)
        data = np.loadtxt(file_path)  # [N, 128]
        channel_data.append(data)

    # [6, N, 128]
    X = np.stack(channel_data, axis=0)

    # -> [N, 6, 128]
    X = np.transpose(X, (1, 0, 2))

    y_path = DATA_ROOT / split / f"y_{split}.txt"
    y = np.loadtxt(y_path).astype(np.int64)

    # 标签从 1~6 改为 0~5
    y = y - 1

    # 转 dtype，便于 PyTorch 使用
    X = X.astype(np.float32)
    y = y.astype(np.int64)

    return X, y


class HARDSataset(Dataset):
    def __init__(self, split="train"):
        assert split in ["train", "test"], "split must be 'train' or 'test'"
        self.X, self.y = load_split(split)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])   # shape [6, 128]
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


def get_dataloaders(batch_size=64, num_workers=0):
    train_dataset = HARDSataset(split="train")
    test_dataset = HARDSataset(split="test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders(batch_size=64)

    x_batch, y_batch = next(iter(train_loader))

    print("Train batch:")
    print("x_batch shape:", x_batch.shape)   # [B, 6, 128]
    print("y_batch shape:", y_batch.shape)   # [B]
    print("x dtype:", x_batch.dtype)
    print("y dtype:", y_batch.dtype)

    print("\nTest loader size:", len(test_loader))