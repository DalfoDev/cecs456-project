# CECS 456 Project · Facial Emotion Recognition (FER-2013)

Dominic Alfonso trained a custom CNN from scratch. Sean Gallagher fine-tuned an ImageNet-pretrained ResNet18. The report was submitted on Canvas.

## Setup

Use Python 3.11 and run these from the repository root. You'll need internet access for the first install, the FER-2013 download, and the ResNet18 weights.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fer_data.py
```

On Windows PowerShell, create and activate the environment with `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the `python` commands.

`fer_data.py` downloads FER-2013 and creates `splits/train.csv`, `splits/val.csv`, and `splits/test.csv`. If the download fails, follow the [manual download instructions](data/README.md) and rerun it.

## Train and evaluate

```sh
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/executed custom_cnn.ipynb resnet.ipynb
```

Alternatively, run `python -m notebook`, open each notebook, and choose **Run All Cells**. The full run trains each model with three seeds (42, 43, 44) and can take hours on CPU. The code automatically uses CUDA, Apple MPS, or CPU.

## How it works

- **Data splits:** Both notebooks share the same splits. Duplicate and conflicting-label training images are removed, the official test set is kept, and 15% of the cleaned training data is used for validation.
- **Preprocessing:** Images are resized to 112 × 112, with grayscale repeated across three channels and ImageNet normalization applied. Training adds random horizontal flips and rotations up to ±10°.
- **Class imbalance:** Training uses inverse-frequency weighted cross-entropy, so rare classes like disgust count more. Validation and test are unweighted.
- **Model selection:** For each run, the checkpoint with the best validation macro-F1 is evaluated on the test set.
- **Shared code:** Each notebook sets its own training settings and uses the shared functions in `fer_training.py`.

## Results

Results are saved to `results/`:

- Test accuracy and macro-F1
- Per-class report and confusion matrix
- Learning curves, misclassified examples (`*_errors.png`), and correctly classified examples, one per class (`*_correct.png`)
- `custom_cnn_seed<N>.pt`: trained CNN weights per seed (reload with `fer_training.load_model`)
- `*_seed<N>.pt`: the best-validation-macro-F1 weights for each run (load with `model.load_state_dict(torch.load(path))`)
- `*_seed_metrics.csv` (individual runs) and `*_summary.csv` (mean and standard deviation across seeds)

## Quick check

To verify everything works before the full run, use a small subset (up to 5 images per class per split, 2 seeds, 1 epoch per stage):

```sh
FER_SMOKE_TEST=1 python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/smoke/executed custom_cnn.ipynb resnet.ipynb
```

In PowerShell, set `$env:FER_SMOKE_TEST = "1"` first, and run `Remove-Item Env:FER_SMOKE_TEST` afterward. These metrics only confirm the workflow runs, and the output goes to `results/smoke/`.

## Project files

| File | Purpose |
| --- | --- |
| `fer_data.py` | Data download, splits, and duplicate checks |
| `fer_training.py` | Shared preprocessing, training, and evaluation |
| `custom_cnn.ipynb` | Dominic Alfonso's CNN |
| `resnet.ipynb` | Sean Gallagher's ResNet18 |
