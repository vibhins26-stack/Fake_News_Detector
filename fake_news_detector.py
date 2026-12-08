"""
Fake News Detector
Task 2 - CODTECH Internship

Classifies news text as REAL or FAKE using TF-IDF features and
machine learning classifiers.
"""
import os
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening a window
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# 1. Load data (needs 'text' and 'label' columns; label = REAL / FAKE)
df = pd.read_csv("news_data.csv").dropna()
print("Articles:", len(df), "|", df["label"].value_counts().to_dict())

# 2. Clean text: lowercase and keep letters only
def clean(t):
    return re.sub(r"[^a-z\s]", " ", t.lower())
df["clean"] = df["text"].apply(clean)

# 3. Split and vectorize with TF-IDF (unigrams + bigrams)
X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], df["label"], test_size=0.2,
                                          random_state=42, stratify=df["label"])
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
Xtr, Xte = tfidf.fit_transform(X_tr), tfidf.transform(X_te)

# 4. Train and compare models
models = {"Logistic Regression": LogisticRegression(max_iter=1000),
          "Naive Bayes": MultinomialNB(),
          "Linear SVM": LinearSVC()}
rows, preds = [], {}
for name, m in models.items():
    m.fit(Xtr, y_tr)
    p = m.predict(Xte)
    preds[name] = p
    rows.append({"model": name, "accuracy": round(accuracy_score(y_te, p), 3),
                 "f1_score": round(f1_score(y_te, p, pos_label="FAKE"), 3)})
res = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
res.to_csv(f"{OUT}/model_comparison.csv", index=False)
print(res.to_string(index=False))
best = res.iloc[0]["model"]

# 5. Most indicative words (from Logistic Regression coefficients)
lr = models["Logistic Regression"]
words = pd.Series(lr.coef_[0], index=tfidf.get_feature_names_out()).sort_values()
top = pd.concat([words.head(8), words.tail(8)])   # negative = FAKE, positive = REAL
top.round(3).to_csv(f"{OUT}/top_words.csv", header=["coefficient"])
plt.figure(figsize=(7, 6))
plt.barh(top.index, top.values, color=["#E45756" if v < 0 else "#54A24B" for v in top.values])
plt.title("Words Pointing to FAKE (red) vs REAL (green)")
plt.tight_layout(); plt.savefig(f"{OUT}/top_words.png", dpi=150); plt.close()

ConfusionMatrixDisplay(confusion_matrix(y_te, preds[best], labels=["FAKE", "REAL"]),
                       display_labels=["FAKE", "REAL"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best}")
plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150); plt.close()

# 6. Try the detector on new headlines
def predict(text):
    return lr.predict(tfidf.transform([clean(text)]))[0]

print("\nSample predictions:")
for t in ["The health ministry published a study on vaccine trial results, officials said on Tuesday.",
          "SHOCKING truth about vaccine trial results, share before they delete this!"]:
    print(f"{predict(t):5} <- {t}")
