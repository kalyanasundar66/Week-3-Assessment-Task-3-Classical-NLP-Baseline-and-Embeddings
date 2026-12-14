"""
Dataset preparation for Classical NLP Baseline and Embeddings.
Uses four labelled categories from the 20 Newsgroups dataset.
"""

from pathlib import Path
import re
import pandas as pd
from sklearn.datasets import fetch_20newsgroups

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "text_dataset.csv"

CATEGORIES = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
    "talk.politics.misc"
]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def create_dataset():

    if DATA_PATH.exists():
        print("Loading existing dataset...")
        return pd.read_csv(DATA_PATH)

    print("Downloading 20 Newsgroups dataset...")

    news = fetch_20newsgroups(
        subset="all",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42
    )

    rows = []

    for text, target in zip(news.data, news.target):

        cleaned_text = clean_text(text)
        short_text = " ".join(cleaned_text.split()[:50])

        if len(short_text.split()) >= 5:
            rows.append({
                "text": short_text,
                "label": news.target_names[target]
            })

    data = pd.DataFrame(rows)
    data = data.drop_duplicates(subset="text")

    data.to_csv(DATA_PATH, index=False)

    print("\nDataset created successfully!")
    print("Dataset shape:", data.shape)
    print("\nClass distribution:")
    print(data["label"].value_counts())

    return data


if __name__ == "__main__":

    data = create_dataset()

    print("\nDataset verification")
    print("--------------------")
    print("Total samples:", len(data))
    print("Columns:", data.columns.tolist())
    print("Missing values:", data.isnull().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())
