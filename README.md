# CECS 456 Project · Facial Emotion Recognition (FER-2013)

Member A trained a custom CNN from scratch. Member B fine-tuned an ImageNet-pretrained ResNet18. The report was submitted on Canvas.

## Set up from a clean clone

Use Python 3.11 and run these commands from the repository root. Internet access is required for the first install, the FER-2013 download, and the ResNet18 weights.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python fer_data.py
```

On Windows PowerShell, create and activate the environment with `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the three `python` commands above.

`fer_data.py` downloads FER-2013 through KaggleHub and writes `splits/train.csv`, `splits/val.csv`, and `splits/test.csv`. If the download fails, use the [manual download instructions](data/README.md), then rerun `python fer_data.py`.

## Train and evaluate

With the environment active, run both notebooks from the command line:

```sh
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/executed custom_cnn.ipynb resnet.ipynb
```

You can also run `python -m notebook`, open each notebook, and choose **Run All Cells**. The full run uses three seeds per model and can take hours on CPU. The code selects CUDA, Apple MPS, or CPU based on availability.

The notebooks share the same splits. Data preparation hashes decoded grayscale pixels and image dimensions with SHA-256. It keeps the official test set, drops matching training images, and removes redundant training copies and groups with conflicting labels. It then takes a stratified 15% of the cleaned training pool for validation with split seed 42. The script prints class counts and verifies that no exact pixel hashes cross the final splits. Rerun it after changing the image files or when upgrading older manifests.

Both models receive the same 112 × 112 bilinear resize, with grayscale intensity repeated across three channels to match ResNet’s input. The larger input retains more spatial positions through the ResNet downsampling layers than the native 48 × 48 input. Both models use ImageNet channel normalization and apply random horizontal flips (50%) and rotations up to ±10° during training to vary face orientation. Validation and test apply only the resize and normalization.

Both models use inverse-frequency weighted cross-entropy in training. Each class receives a weight of `N / (K * n_c)`, with `N` training images, `K` classes, and `n_c` training images in that class. This gives rare classes such as disgust more influence. Validation and test use their natural class frequencies and unweighted evaluation.

Each notebook specifies its own training settings and uses the shared training and evaluation functions in `fer_training.py`. A `TrainingStage` can also set weight decay, label smoothing, gradient clipping, learning-rate reduction on validation macro-F1, and early stopping; all are off by default. Each model starts fresh at seeds 42, 43, and 44. For each run, the checkpoint with the highest validation macro-F1 is evaluated on the test split.

Each model writes test accuracy, macro-F1, a per-class report, a confusion matrix, learning curves, and misclassified examples to `results/`. The per-model `*_seed_metrics.csv` and `*_summary.csv` report individual runs and the mean and sample standard deviation across seeds.

## Quick verification

After installing dependencies and preparing the data, run this shorter workflow to check both notebooks before starting the full run. It uses up to five real images per class per split, two seeds, and one epoch per training stage. The resulting metrics are for workflow verification.

```sh
FER_SMOKE_TEST=1 python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/smoke/executed custom_cnn.ipynb resnet.ipynb
```

In PowerShell, set `$env:FER_SMOKE_TEST = "1"` before running the `python -m nbconvert` portion of the command. Run `Remove-Item Env:FER_SMOKE_TEST` afterward. Model reports from the quick run go to `results/smoke/`.

## Project files

| File | Purpose |
| --- | --- |
| `fer_data.py` | Download, split creation, and duplicate checks |
| `fer_training.py` | Shared preprocessing, training, and evaluation |
| `custom_cnn.ipynb` | Member A’s CNN architecture and training settings |
| `resnet.ipynb` | Member B’s ResNet18 classifier training and fine-tuning settings |
