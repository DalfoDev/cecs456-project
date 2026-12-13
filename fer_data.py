"""Download FER-2013 and prepare the shared, audited splits."""

import hashlib
import shutil
import struct
from itertools import combinations
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
SPLIT_NAMES = ("train", "val", "test")
SPLIT_SEED = 42
KAGGLE_DATASET = "msambare/fer2013/versions/1"


def download_data():
    """Fetch FER-2013 with kagglehub and copy train/ and test/ into data/."""
    import kagglehub

    src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    root = next(
        (path.parent for path in src.rglob("train")
         if path.is_dir() and (path.parent / "test").is_dir()),
        None,
    )
    if root is None:
        raise FileNotFoundError(f"No FER-2013 train/ and test/ folders found under {src}.")
    for split in ("train", "test"):
        shutil.copytree(root / split, DATA / split, dirs_exist_ok=True)


def image_hash(path):
    """Hash decoded grayscale pixels and dimensions, independent of file metadata."""
    with Image.open(path) as image:
        gray = image.convert("L")
        return hashlib.sha256(struct.pack(">II", *gray.size) + gray.tobytes()).hexdigest()


def scan(split):
    rows = [
        (image.relative_to(ROOT).as_posix(), folder.name, image_hash(image))
        for folder in sorted((DATA / split).iterdir())
        if folder.is_dir()
        for image in sorted(folder.iterdir())
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not rows:
        raise ValueError(f"No images found in {DATA / split}")
    return pd.DataFrame(rows, columns=["path", "label", "sha256"])


def duplicate_counts(splits):
    hashes = {name: set(frame["sha256"]) for name, frame in splits.items()}
    return {
        f"{left}/{right}": len(hashes[left] & hashes[right])
        for left, right in combinations(SPLIT_NAMES, 2)
    }


def verify_splits(splits):
    overlaps = duplicate_counts(splits)
    if any(overlaps.values()):
        raise ValueError(f"Cross-split duplicate hashes: {overlaps}. Rerun python fer_data.py.")
    return overlaps


def class_counts(splits):
    return pd.DataFrame(
        {name: frame["label"].value_counts() for name, frame in splits.items()}
    ).fillna(0).astype(int).sort_index()


def make_splits(seed=SPLIT_SEED, val=0.15):
    """Keep the official test set and stratify the cleaned training pool."""
    train_pool = scan("train")
    test = scan("test")
    in_test = train_pool["sha256"].isin(test["sha256"])
    print(
        f"Official train/test overlap: {train_pool.loc[in_test, 'sha256'].nunique()} "
        f"shared hashes. Removed {in_test.sum()} matching images from the training pool."
    )
    train_pool = train_pool.loc[~in_test]
    label_counts = train_pool.groupby("sha256")["label"].transform("nunique")
    consistent = train_pool.loc[label_counts == 1]
    unique = consistent.drop_duplicates("sha256")
    print(
        f"Removed {(label_counts > 1).sum()} training images with conflicting labels "
        f"and {len(consistent) - len(unique)} redundant training copies."
    )
    train, val_frame = train_test_split(
        unique, test_size=val, stratify=unique["label"], random_state=seed
    )
    splits = {"train": train, "val": val_frame, "test": test}
    print("Cross-split duplicate hashes:", verify_splits(splits))
    counts = class_counts(splits)
    if (counts["train"] == 0).any():
        raise ValueError("Every class in the split manifests must be represented in training.")
    SPLITS.mkdir(exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(SPLITS / f"{name}.csv", index=False)
    print(counts.to_string())
    print(f"Total images: {counts.sum().to_dict()}")


def read_splits():
    splits = {}
    for name in SPLIT_NAMES:
        path = SPLITS / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python fer_data.py.")
        frame = pd.read_csv(path, dtype={"sha256": str})
        if "sha256" not in frame or not frame["sha256"].str.fullmatch(
            r"[0-9a-f]{64}", na=False
        ).all():
            raise ValueError(f"{path} needs audited hashes. Run python fer_data.py.")
        splits[name] = frame
    verify_splits(splits)
    return splits


if __name__ == "__main__":
    if not (DATA / "train").is_dir() or not (DATA / "test").is_dir():
        download_data()
    make_splits()
