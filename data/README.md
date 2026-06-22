# Dataset

This project uses the **Fake and Real News** dataset (ISOT / Kaggle).

## Download

1. Go to [Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
2. Download the archive and extract `Fake.csv` and `True.csv` into this folder.

Your directory should look like:

```
data/
├── Fake.csv
├── True.csv
└── README.md
```

## Columns

| Column   | Description              |
|----------|--------------------------|
| `title`  | Article headline         |
| `text`   | Full article body        |
| `subject`| News category            |
| `date`   | Publication date         |

The training script uses the `text` column and assigns labels: `0` = fake, `1` = real.
