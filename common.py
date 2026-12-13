"""Shared code for both models: data splits, loaders, training, evaluation."""
import copy, json, random, shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).parent
DATA, SPLITS, RESULTS = ROOT / "data", ROOT / "splits", ROOT / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------- data ----------
def download_data():
    """Fetch FER-2013 with kagglehub and copy train/ and test/ into data/."""
    import kagglehub
    src = Path(kagglehub.dataset_download("msambare/fer2013"))
    root = next(p.parent for p in src.rglob("train") if p.is_dir())
    for split in ["train", "test"]:
        shutil.copytree(root / split, DATA / split, dirs_exist_ok=True)


# ---------- splits ----------
def make_splits(seed=42, val=0.15):
    """Official FER-2013 data/test is the test set. A stratified `val` fraction of
    data/train becomes validation. Writes splits/{train,val,test}.csv (paths relative to repo root)."""
    def scan(split):
        rows = [(p.relative_to(ROOT).as_posix(), d.name) for d in sorted((DATA / split).iterdir()) if d.is_dir()
                for p in sorted(d.glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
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
        r = self.df.iloc[i]
        return self.tf(Image.open(ROOT / r.path).convert("RGB")), self.c2i[r.label]


def loaders(size=224, mean=(0.5,) * 3, std=(0.5,) * 3, bs=32):
    """Returns (train, val, test DataLoaders, class names)."""
    classes = sorted(pd.read_csv(SPLITS / "train.csv").label.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    train_tf = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomRotation(10), *norm])  # edit augmentation here
    eval_tf = T.Compose([T.Resize((size, size)), *norm])
    mk = lambda s, tf, sh: DataLoader(ImageCSV(s, c2i, tf), bs, shuffle=sh, num_workers=2)
    return mk("train", train_tf, True), mk("val", eval_tf, False), mk("test", eval_tf, False), classes


# ---------- training ----------
def fit(model, train_dl, val_dl, epochs=20, lr=1e-3):
    """Trains trainable params with Adam; restores the best-val-accuracy weights. Returns history."""
    model.to(DEVICE)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn, hist, best, best_state = nn.CrossEntropyLoss(), [], -1, None

    def run(dl, train):
        model.train(train)
        loss = correct = n = 0
        with torch.set_grad_enabled(train):
            for x, y in dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x); l = loss_fn(out, y)
                if train:
                    opt.zero_grad(); l.backward(); opt.step()
                loss += l.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        return loss / n, correct / n

    for ep in range(epochs):
        tl, ta = run(train_dl, True)
        vl, va = run(val_dl, False)
        hist.append(dict(train_loss=tl, val_loss=vl, train_acc=ta, val_acc=va))
        if va > best:
            best, best_state = va, copy.deepcopy(model.state_dict())
        print(f"epoch {ep + 1}/{epochs}  train_acc {ta:.3f}  val_acc {va:.3f}")
    model.load_state_dict(best_state)
    return hist


# ---------- evaluation ----------
@torch.no_grad()
def evaluate(model, test_dl, classes, hist, name):
    """Saves results/<name>_{metrics.json, confusion.png, curves.png, errors.png}."""
    RESULTS.mkdir(exist_ok=True)
    model.eval()
    ys, ps = [], []
    for x, y in test_dl:
        ps.append(model(x.to(DEVICE)).argmax(1).cpu()); ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()

    m = dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(m, indent=2))
    report = classification_report(y, p, target_names=classes)
    (RESULTS / f"{name}_report.txt").write_text(report)
    print(name, m); print(report)

    cm = confusion_matrix(y, p)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_confusion.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, k in zip(ax, ["loss", "acc"]):
        a.plot([h[f"train_{k}"] for h in hist], label="train"); a.plot([h[f"val_{k}"] for h in hist], label="val")
        a.set_title(k); a.legend()
    fig.savefig(RESULTS / f"{name}_curves.png", dpi=150); plt.close(fig)

    wrong = np.where(y != p)[0][:8]  # first 8 test errors
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for a in ax.flat:
        a.axis("off")
    for a, i in zip(ax.flat, wrong):
        a.imshow(Image.open(ROOT / test_dl.dataset.df.path.iloc[i]).convert("RGB"))
        a.set_title(f"true: {classes[y[i]]}\npred: {classes[p[i]]}", fontsize=9)
    fig.savefig(RESULTS / f"{name}_errors.png", dpi=150); plt.close(fig)
    return m


if __name__ == "__main__":  # `python common.py` = download data (if missing) + build splits
    if not (DATA / "train").exists():
        download_data()
    make_splits()
