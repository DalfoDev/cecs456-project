# CECS 456 Project: Facial Emotion Recognition (FER-2013)

Team: <Member A> (custom CNN), <Member B> (ResNet transfer learning)
Report: submitted on Canvas.

## Run
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python fer_data.py                 # once before either notebook: downloads FER-2013 and writes splits/*.csv
jupyter notebook                 # then run custom_cnn.ipynb and resnet.ipynb top to bottom
```
Run everything from the activated venv. In VS Code, pick the `.venv` interpreter as the notebook kernel.
Outputs: `results/custom_cnn_*` and `results/resnet_*`.

Both notebooks read the same split files in `splits/`. The test split uses the official FER-2013 `test/` directory. Validation uses a stratified 15% of `train/` with seed 42.
Each notebook saves accuracy, macro-F1, per-class report, confusion matrix, learning curves and misclassified examples to `results/`.

## Files
| File | Owner | Purpose |
|---|---|---|
| `fer_data.py` | both | FER-2013 download, split creation, and shared data loaders |
| `custom_cnn.ipynb` | A | CNN trained from scratch |
| `resnet.ipynb` | B | pretrained ResNet18: train head, then fine-tune |
| `data/` | | dataset (git-ignored) + download instructions |

## Individual contributions
- **A:** TODO
- **B:** TODO
