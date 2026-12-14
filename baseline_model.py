
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from preprocessing import clean_text


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/text_dataset.csv")

X = df["text"].fillna("").apply(clean_text)
y = df["label"]


# ==========================================
# 2. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 3. TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


# ==========================================
# 4. TRAIN LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_tfidf)


# ==========================================
# 6. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nCLASSICAL NLP BASELINE RESULTS")
print("=" * 40)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("TF-IDF features:", X_train_tfidf.shape[1])

print("\nAccuracy:", round(accuracy, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))


# ==========================================
# 7. TOP 10 IMPORTANT WORDS PER CLASS
# ==========================================

feature_names = tfidf.get_feature_names_out()
class_names = model.classes_

print("\nTOP 10 IMPORTANT WORDS PER CLASS")
print("=" * 50)

for index, class_name in enumerate(class_names):

    coefficients = model.coef_[index]

    top_indices = np.argsort(coefficients)[-10:][::-1]

    top_words = feature_names[top_indices]

    print(f"\nClass: {class_name}")
    print("-" * 40)

    for word in top_words:
        print(word)


# ==========================================
# 8. MACRO F1-SCORE
# ==========================================

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nMacro F1-score:", round(macro_f1, 4))


# ==========================================
# 9. SAVE MODEL RESULTS
# ==========================================

results = {
    "Model": ["TF-IDF + Logistic Regression"],
    "Accuracy": [accuracy],
    "Macro_F1": [macro_f1]
}

pd.DataFrame(results).to_csv(
    "baseline_results.csv",
    index=False
)

print("\nResults saved to baseline_results.csv")
