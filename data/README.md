# FER-2013 data

From the repository root, run `python fer_data.py` after installing the requirements. The script downloads FER-2013 through KaggleHub and prepares the shared split manifests.

If the automatic download fails, download the [FER-2013 archive from Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and extract its `train` and `test` folders under `data/`.

```text
data/
├── train/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (28,709 images)
└── test/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (7,178 images)
```

Then rerun `python fer_data.py` from the repository root.

Original dataset paper by Goodfellow et al. (2013), *Challenges in Representation Learning: A Report on Three Machine Learning Contests*.
