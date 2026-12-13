# Data: FER-2013

Run `python fer_data.py` once from the project folder before opening either notebook. It downloads the dataset with
`kagglehub` if needed and creates the shared split files in `splits/` (if Kaggle returns a 401, set up a Kaggle API token).

**Manual fallback:** download https://www.kaggle.com/datasets/msambare/fer2013 and unzip into this folder.

Expected layout:

```
data/
├── train/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (28,709 images)
└── test/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (7,178 images)
```

Images are not committed. Original dataset: Goodfellow et al., "Challenges in Representation Learning:
A report on three machine learning contests", 2013.
