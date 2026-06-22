# Fake News Detection with Classical ML

Binary text classifier that labels news articles as **fake** or **real** using TF-IDF features and four classical machine learning models.

Built as a Special Topics project — compares Naive Bayes, Logistic Regression, SVM, and Random Forest on a ~45k-article dataset with full evaluation metrics and visualizations.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 0.930 | 0.937 | 0.933 | 0.935 |
| Logistic Regression | 0.983 | 0.979 | 0.990 | 0.984 |
| SVM | 0.991 | 0.989 | 0.995 | 0.992 |
| **Random Forest** | **0.995** | **0.993** | **0.998** | **0.996** |

Random Forest achieved the best overall performance on the held-out test set (80/20 split).

![Model performance comparison](figure_1_model_performance.png)

![Confusion matrices](figure_2_confusion_matrices.png)

A full write-up with methodology and analysis is included in [`Fake News Detection Using Classical.pdf`](Fake%20News%20Detection%20Using%20Classical.pdf).

## Approach

1. **Data** — Merge fake and real news CSVs, deduplicate, and clean text (lowercase, remove punctuation/numbers).
2. **Features** — TF-IDF vectorization (English stop words, max 10,000 features).
3. **Models** — Train four classifiers on an 80/20 stratified split (`random_state=42`).
4. **Evaluation** — Accuracy, precision, recall, F1, and confusion matrices for each model.

## Project structure

```
├── fake_news.py              # Training and evaluation pipeline
├── data/                     # Dataset (not committed — see data/README.md)
├── figure_1_model_performance.png
├── figure_2_confusion_matrices.png
├── Fake News Detection Using Classical.pdf
└── requirements.txt
```

## Setup

**Requirements:** Python 3.10+

```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detection.git
cd fake-news-detection

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `Fake.csv` and `True.csv` into `data/` — instructions in [`data/README.md`](data/README.md).

## Run

From the project root:

```bash
python fake_news.py
```

This trains all four models, prints a metrics table to the terminal, and regenerates the two PNG figures.

## Tech stack

- Python, pandas
- scikit-learn (TF-IDF, Naive Bayes, Logistic Regression, Linear SVC, Random Forest)
- matplotlib, seaborn

## License

Dataset terms apply via [Kaggle — Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset). Code in this repository is available for portfolio and educational use.
