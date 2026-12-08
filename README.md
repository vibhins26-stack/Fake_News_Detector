# Fake News Detector

**CODTECH Internship — Task 2**

## Project details

- Intern ID: `ADD YOUR INTERN ID`
- Full name: Vaishnavi B
- Internship duration: `ADD NUMBER OF WEEKS`
- Project name: Fake News Detector

## Project scope

Build a text classification model that labels news headlines/articles as REAL or FAKE using Natural Language Processing and machine learning.

## Dataset

`news_data.csv` is a sample dataset of 3,000 labelled news texts (1,500 REAL, 1,500 FAKE) with columns `text` and `label`. The sample data is synthetic and intended for demonstration. To use a real dataset (for example the Kaggle "Fake and Real News" dataset), combine it into one CSV with `text` and `label` columns (values `REAL` / `FAKE`) and replace `news_data.csv`.

## Methodology

1. Clean the text (lowercase, remove non-letters).
2. Convert text to numeric features using TF-IDF (unigrams and bigrams, stop words removed).
3. Stratified 80/20 train-test split.
4. Train Logistic Regression, Naive Bayes and Linear SVM.
5. Evaluate with accuracy, F1-score and a confusion matrix; inspect the words that most strongly indicate fake or real news.

## Results (sample data)

| Model | Accuracy | F1-score (FAKE) |
|-------|----------|-----------------|
| Logistic Regression | 0.883 | 0.887 |
| Naive Bayes | 0.883 | 0.887 |
| Linear SVM | 0.878 | 0.883 |

Sensational words such as "hiding", "covers" and "exposed" push predictions towards FAKE, while neutral reporting language ("officials said", "report") indicates REAL.

## Project structure

```
├── fake_news_detector.py
├── news_data.csv
├── requirements.txt
├── README.md
└── outputs/   (confusion matrix, top words chart, model_comparison.csv)
```

## How to run

```
pip install -r requirements.txt
python fake_news_detector.py
```

## Tools used

Python, pandas, scikit-learn, matplotlib, TF-IDF
