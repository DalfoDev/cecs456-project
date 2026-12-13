# Data: FER-2013

`python common.py` downloads it automatically with `kagglehub` (a Kaggle login is normally not needed for public datasets;
if you get a 401, set up a Kaggle API token).

**Manual fallback:** download https://www.kaggle.com/datasets/msambare/fer2013 and unzip into this folder.

Expected layout:

```
data/
├── train/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (28,709 images)
└── test/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (7,178 images)
```

Images are not committed. Original dataset: Goodfellow et al., "Challenges in Representation Learning:
A report on three machine learning contests", 2013.
