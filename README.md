# CECS 456 Project: Facial Emotion Recognition (FER-2013)

Team: <Member A> (custom CNN), <Member B> (ResNet transfer learning)
Report: submitted on Canvas.

## Run
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python common.py                 # once: downloads FER-2013 into data/ (if missing), writes splits/*.csv (seed 42)
jupyter notebook                 # then run custom_cnn.ipynb and resnet.ipynb top to bottom
```
Run everything from the activated venv. In VS Code, pick the `.venv` interpreter as the notebook kernel.
Outputs: `results/custom_cnn_*` and `results/resnet_*`.

Test = official FER-2013 `test/`. Validation = stratified 15% of `train/`. Both models use the same split files.
Each notebook saves accuracy, macro-F1, per-class report, confusion matrix, learning curves and misclassified examples to `results/`.

## Files
| File | Owner | Purpose |
|---|---|---|
| `common.py` | both | splits, data loading, training loop, evaluation |
| `custom_cnn.ipynb` | A | CNN trained from scratch |
| `resnet.ipynb` | B | pretrained ResNet18: train head, then fine-tune |
| `data/` | | dataset (git-ignored) + download instructions |

## Individual contributions
- **A:** TODO
- **B:** TODO
