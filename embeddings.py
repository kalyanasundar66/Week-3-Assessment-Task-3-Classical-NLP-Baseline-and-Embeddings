"""GloVe word embeddings and sentence classification."""

from pathlib import Path
import json
import numpy as np

from gensim import downloader as api

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from dataset import create_dataset
from preprocessing import prepare_split, clean_and_tokenize

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

GLOVE_NAME = "glove-wiki-gigaword-50"


def load_glove():

    print("\nLoading GloVe vectors...")
    print("First download may take some time.")

    glove = api.load(GLOVE_NAME)

    print("GloVe loaded successfully!")

    return glove


def sentence_vector(text, glove):

    vectors = []

    for word in clean_and_tokenize(text):

        if word in glove:
            vectors.append(glove[word])

    if not vectors:
        return np.zeros(50, dtype=np.float32)

    return np.mean(vectors, axis=0)


def run_embeddings(split=None):

    data = create_dataset()

    if len(data) < 300:
        raise ValueError("Dataset must contain at least 300 texts.")

    if split is None:
        split = prepare_split(data)

    X_train, X_test, y_train, y_test = split

    glove = load_glove()

    # Find five nearest words
    print("\nFIVE NEAREST WORDS")
    print("------------------")

    for word in ["computer", "science"]:

        if word in glove:

            print(f"\nWords similar to {word}:")

            for similar_word, score in glove.most_similar(
                word,
                topn=5
            ):
                print(f"{similar_word}: {score:.4f}")

        else:
            print(f"{word} not found in vocabulary.")

    # Word analogy
    print("\nWORD ANALOGY")
    print("------------")

    analogy = glove.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    print("king - man + woman ->", analogy[0][0])
    print("Top results:", analogy)

    # Convert sentences to averaged word vectors
    print("\nCreating sentence vectors...")

    X_train_vectors = np.vstack([
        sentence_vector(text, glove)
        for text in X_train
    ])

    X_test_vectors = np.vstack([
        sentence_vector(text, glove)
        for text in X_test
    ])

    encoder = LabelEncoder()

    y_train_encoded = encoder.fit_transform(y_train)
    y_test_encoded = encoder.transform(y_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train_vectors, y_train_encoded)

    predictions = model.predict(X_test_vectors)

    accuracy = accuracy_score(
        y_test_encoded,
        predictions
    )

    macro_f1 = f1_score(
        y_test_encoded,
        predictions,
        average="macro"
    )

    print("\nAVERAGED GLOVE SENTENCE VECTOR RESULTS")
    print("---------------------------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1)
    }

    with open(
        RESULTS_DIR / "glove_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    return metrics


if __name__ == "__main__":
    run_embeddings()
