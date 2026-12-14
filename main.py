"""Run the complete Classical NLP assessment."""

from train_tfidf import run_tfidf
from embeddings import run_embeddings


def main():

    print("=" * 60)
    print("CLASSICAL NLP BASELINE AND EMBEDDINGS")
    print("=" * 60)

    # Run TF-IDF baseline
    tfidf_model, split, tfidf_metrics = run_tfidf()

    # Run GloVe embeddings using the same data split
    glove_metrics = run_embeddings(split)

    print("\nFINAL MODEL COMPARISON")
    print("----------------------")

    print(
        f"TF-IDF Accuracy: "
        f"{tfidf_metrics['accuracy']:.4f}"
    )

    print(
        f"TF-IDF Macro F1: "
        f"{tfidf_metrics['macro_f1']:.4f}"
    )

    print(
        f"GloVe Accuracy: "
        f"{glove_metrics['accuracy']:.4f}"
    )

    print(
        f"GloVe Macro F1: "
        f"{glove_metrics['macro_f1']:.4f}"
    )

    print("\nAll assessment tasks completed!")


if __name__ == "__main__":
    main()
