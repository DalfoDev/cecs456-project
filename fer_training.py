"""Shared preprocessing, training, and evaluation for the FER-2013 notebooks."""

import copy
import json
import os
import random
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from fer_data import ROOT, SPLIT_NAMES, class_counts, read_splits

RESULTS = ROOT / "results"
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
RUN_SEEDS = (42, 43, 44)
IMAGE_SIZE = 112
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TrainingStage:
    epochs: int
    learning_rate: float
    optimizer: type[torch.optim.Optimizer]
    head_only: bool = False
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    max_grad_norm: float | None = None
    lr_patience: int | None = None
    patience: int | None = None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class ImageCSV(Dataset):
    def __init__(self, frame, class_to_idx, transform):
        self.df = frame
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(ROOT / row.path) as image:
            pixels = self.transform(image.convert("L").convert("RGB"))
        return pixels, self.class_to_idx[row.label]


def loaders(splits, classes, batch_size, seed):
    class_to_idx = {name: index for index, name in enumerate(classes)}
    resize = T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BILINEAR)
    normalize = [T.ToTensor(), T.Normalize(MEAN, STD)]
    train_tf = T.Compose([
        resize,
        T.RandomHorizontalFlip(),
        T.RandomRotation(10, interpolation=T.InterpolationMode.BILINEAR),
        *normalize,
    ])
    eval_tf = T.Compose([resize, *normalize])
    return tuple(
        DataLoader(
            ImageCSV(splits[name], class_to_idx, train_tf if name == "train" else eval_tf),
            batch_size=batch_size,
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
        )
        for name in SPLIT_NAMES
    )


def macro_f1(y, predictions, n_classes):
    return f1_score(y, predictions, labels=range(n_classes), average="macro", zero_division=0)


def run_epoch(model, loader, loss_fn, optimizer=None, head_only=False, max_grad_norm=None):
    training = optimizer is not None
    model.train(training and not head_only)
    if training and head_only:
        model.fc.train()
    loss_total = loss_denominator = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if training:
                optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            denominator = loss_fn.weight[y].sum() if loss_fn.weight is not None else len(y)
            if training:
                (loss / denominator).backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            loss_total += loss.item()
            loss_denominator += float(denominator)
            targets.append(y.cpu())
            predictions.append(out.detach().argmax(1).cpu())
    return loss_total / loss_denominator, torch.cat(targets).numpy(), torch.cat(predictions).numpy()


def fit(model, train_dl, val_dl, weights, stages):
    eval_loss = nn.CrossEntropyLoss(reduction="sum")
    history = []
    best_f1, best_state = -1, None
    for stage in stages:
        train_loss = nn.CrossEntropyLoss(
            weight=weights, label_smoothing=stage.label_smoothing, reduction="sum"
        )
        head_only = stage.head_only
        model.requires_grad_(not head_only)
        if head_only:
            model.fc.requires_grad_(True)
        optimizer = stage.optimizer(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=stage.learning_rate,
            weight_decay=stage.weight_decay,
        )
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=stage.lr_patience
            )
            if stage.lr_patience is not None
            else None
        )
        stale_epochs = 0
        for epoch in range(1, stage.epochs + 1):
            tl, ty, tp = run_epoch(
                model, train_dl, train_loss, optimizer, head_only, stage.max_grad_norm
            )
            vl, vy, vp = run_epoch(model, val_dl, eval_loss)
            ta, va = accuracy_score(ty, tp), accuracy_score(vy, vp)
            vf = macro_f1(vy, vp, len(weights))
            history.append(dict(train_loss=tl, val_loss=vl, train_acc=ta, val_acc=va, val_f1=vf))
            if scheduler is not None:
                scheduler.step(vf)
            if vf > best_f1:
                best_f1, best_state = vf, copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
            stage_name = "head only" if head_only else "all layers"
            print(
                f"{stage_name}, epoch {epoch}/{stage.epochs}  train_acc {ta:.3f}  "
                f"val_acc {va:.3f}  val_macro_f1 {vf:.3f}"
            )
            if stage.patience is not None and stale_epochs >= stage.patience:
                print(f"Early stopping: no validation macro-F1 gain for {stage.patience} epochs.")
                break
        model.load_state_dict(best_state)
    return history


def save_examples(test_dl, classes, y, p, indices, path):
    """Save a 2x4 grid of test images titled with their true and predicted labels."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, indices):
        with Image.open(ROOT / test_dl.dataset.df.path.iloc[index]) as image:
            ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"true: {classes[y[index]]}\npred: {classes[p[index]]}", fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate(model, test_dl, classes, history, name, results_dir):
    _, y, p = run_epoch(model, test_dl, nn.CrossEntropyLoss(reduction="sum"))
    labels = range(len(classes))
    metrics = dict(accuracy=accuracy_score(y, p), macro_f1=macro_f1(y, p, len(classes)))
    (results_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(y, p, labels=labels, target_names=classes, zero_division=0)
    (results_dir / f"{name}_report.txt").write_text(report)
    print(name, metrics)
    print(report)

    cm = confusion_matrix(y, p, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, classes, rotation=90)
    ax.set_yticks(labels, classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(results_dir / f"{name}_confusion.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, series, title in zip(
        axes, [("train_loss", "val_loss"), ("train_acc", "val_acc"), ("val_f1",)],
        ["Cross-entropy", "Accuracy", "Macro-F1"],
    ):
        for key in series:
            label = "Train (weighted)" if key == "train_loss" else key.split("_")[0]
            ax.plot(range(1, len(history) + 1), [epoch[key] for epoch in history], label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / f"{name}_curves.png", dpi=150)
    plt.close(fig)

    wrong = np.flatnonzero(y != p)[:8]
    save_examples(test_dl, classes, y, p, wrong, results_dir / f"{name}_errors.png")

    # One correct example per class (first found), so every emotion is represented.
    right = np.flatnonzero(y == p)
    _, first = np.unique(y[right], return_index=True)
    right = right[np.sort(first)][:8]
    save_examples(test_dl, classes, y, p, right, results_dir / f"{name}_correct.png")
    return metrics


def save_weights(model, classes, path):
    """Save the (best-checkpoint) weights and class order so training never has to be repeated."""
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    torch.save({"state_dict": state, "classes": list(classes)}, path)
    print(f"Saved weights to {path}")


def load_model(build_model, path):
    """Rebuild a model from `save_weights` output. Returns (model in eval mode, classes)."""
    checkpoint = torch.load(path, map_location=DEVICE)
    model = build_model(len(checkpoint["classes"])).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["classes"]


def run_experiment(name, build_model, stages, batch_size, save_model=False):
    splits = read_splits()
    seeds = RUN_SEEDS
    results_dir = RESULTS
    if os.getenv("FER_SMOKE_TEST") == "1":
        print("Smoke test: two seeds, one epoch per stage, up to five images per class per split.")
        seeds = RUN_SEEDS[:2]
        stages = [replace(stage, epochs=1) for stage in stages]
        splits = {name: frame.groupby("label").head(5) for name, frame in splits.items()}
        results_dir /= "smoke"
    counts = class_counts(splits)
    classes = counts.index.tolist()
    train_counts = counts["train"].to_numpy()
    weights = torch.tensor(
        train_counts.sum() / (len(classes) * train_counts), dtype=torch.float32, device=DEVICE
    )
    print(counts.assign(train_loss_weight=weights.cpu().numpy()).to_string())
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        print(f"\n{name}, seed {seed}, device {DEVICE}")
        seed_all(seed)
        train_dl, val_dl, test_dl = loaders(splits, classes, batch_size, seed)
        model = build_model(len(classes)).to(DEVICE)
        history = fit(model, train_dl, val_dl, weights, stages)
        # fit() leaves the best validation macro-F1 weights loaded in the model.
        weights_path = results_dir / f"{name}_seed{seed}.pt"
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, weights_path)
        print(f"Saved best weights to {weights_path}")
        if save_model:
            save_weights(model, classes, results_dir / f"{name}_seed{seed}.pt")
        metrics = evaluate(model, test_dl, classes, history, f"{name}_seed{seed}", results_dir)
        rows.append({"seed": seed, **metrics})

    scores = pd.DataFrame(rows).set_index("seed")
    summary = scores.agg(["mean", "std"])
    scores.to_csv(results_dir / f"{name}_seed_metrics.csv")
    summary.to_csv(results_dir / f"{name}_summary.csv")
    return scores, summary, results_dir
