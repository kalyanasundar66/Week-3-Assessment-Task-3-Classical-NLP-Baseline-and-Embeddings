
import re
import string

from sklearn.model_selection import train_test_split


def clean_text(text):
    """
    Clean text by:
    1. Converting to lowercase
    2. Removing URLs
    3. Removing email addresses
    4. Removing punctuation
    5. Removing numbers
    6. Removing extra whitespace
    """
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_text(text):
    """Clean and tokenize text."""
    return clean_text(text).split()


def clean_and_tokenize(text):
    """Return cleaned tokens for embedding generation."""
    return tokenize_text(text)


def prepare_split(data):
    """
    Split dataset into training and testing sets.
    Uses stratification to preserve class distribution.
    """
    X = data["text"].astype(str)
    y = data["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    sample_text = """
    Hello! Welcome to NLP Project.
    Visit https://example.com
    Contact: test@example.com
    """

    print("ORIGINAL TEXT:")
    print(sample_text)

    print("\nCLEANED TEXT:")
    print(clean_text(sample_text))

    print("\nTOKENS:")
    print(tokenize_text(sample_text))
