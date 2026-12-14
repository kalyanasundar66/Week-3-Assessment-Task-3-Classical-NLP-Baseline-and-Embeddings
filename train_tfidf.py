"""TF-IDF and Logistic Regression text classification."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from dataset import create_dataset
from preprocessing import prepare_split, clean_and_tokenize

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_tfidf():

    data = create_dataset()

    if len(data) < 300:
        raise ValueError("Dataset must contain at least 300 texts.")

    X_train, X_test, y_train, y_test = prepare_split(data)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                tokenizer=clean_and_tokenize,
                token_pattern=None,
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    print("\nTraining TF-IDF model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    labels = model.named_steps["classifier"].classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\nTF-IDF BASELINE RESULTS")
    print("-----------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Display the 10 most important features per class
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = np.array(
        vectorizer.get_feature_names_out()
    )

    print("\nTOP 10 IMPORTANT WORDS PER CLASS")
    print("--------------------------------")

    for index, class_name in enumerate(classifier.classes_):

        top_indices = np.argsort(
            classifier.coef_[index]
        )[-10:][::-1]

        print(f"\n{class_name}:")
        print(", ".join(feature_names[top_indices]))

    # Save confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(
        xticks_rotation=45,
        cmap="Blues"
    )

    plt.title("TF-IDF Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "tfidf_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": matrix.tolist(),
        "labels": labels.tolist()
    }

    with open(
        RESULTS_DIR / "tfidf_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    return model, (
        X_train,
        X_test,
        y_train,
        y_test
    ), metrics


if __name__ == "__main__":
    run_tfidf()
