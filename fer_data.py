"""Download, split, and load FER-2013 for both model notebooks."""

import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = ROOT / "splits"


def download_data():
    """Fetch FER-2013 with kagglehub and copy train/ and test/ into data/."""
    import kagglehub
    src = Path(kagglehub.dataset_download("msambare/fer2013"))
    root = next(p.parent for p in src.rglob("train") if p.is_dir())
    for split in ["train", "test"]:
        shutil.copytree(root / split, DATA / split, dirs_exist_ok=True)


def make_splits(seed=42, val=0.15):
    """Official FER-2013 data/test is the test set. A stratified `val` fraction of
    data/train becomes validation. Writes splits/{train,val,test}.csv (paths relative to repo root)."""
    def scan(split):
        rows = [
            (image.relative_to(ROOT).as_posix(), folder.name)
            for folder in sorted((DATA / split).iterdir())
            if folder.is_dir()
            for image in sorted(folder.iterdir())
            if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        return pd.DataFrame(rows, columns=["path", "label"])
    train_all = scan("train")
    tr, va = train_test_split(train_all, test_size=val, stratify=train_all.label, random_state=seed)
    SPLITS.mkdir(exist_ok=True)
    for name, d in [("train", tr), ("val", va), ("test", scan("test"))]:
        d.to_csv(SPLITS / f"{name}.csv", index=False)
        print(f"{name}: {len(d)}\n{d.label.value_counts().to_string()}\n")


class ImageCSV(Dataset):
    def __init__(self, split, class_to_idx, tf):
        self.df, self.c2i, self.tf = pd.read_csv(SPLITS / f"{split}.csv"), class_to_idx, tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(ROOT / row.path) as image:
            return self.tf(image.convert("RGB")), self.c2i[row.label]


def loaders(size=224, mean=(0.5,) * 3, std=(0.5,) * 3, bs=32):
    """Returns (train, val, test DataLoaders, class names)."""
    classes = sorted(pd.read_csv(SPLITS / "train.csv").label.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    train_tf = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomRotation(10), *norm])  # edit augmentation here
    eval_tf = T.Compose([T.Resize((size, size)), *norm])
    train_dl = DataLoader(ImageCSV("train", c2i, train_tf), bs, shuffle=True)
    val_dl = DataLoader(ImageCSV("val", c2i, eval_tf), bs)
    test_dl = DataLoader(ImageCSV("test", c2i, eval_tf), bs)
    return train_dl, val_dl, test_dl, classes

if __name__ == "__main__":
    if not (DATA / "train").is_dir() or not (DATA / "test").is_dir():
        download_data()
    make_splits()
