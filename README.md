# Classical NLP Baseline and Embeddings

A multi-class text classification project comparing **TF-IDF with Logistic Regression** against **pre-trained GloVe word embeddings** using the 20 Newsgroups dataset.

The project demonstrates classical NLP preprocessing, feature extraction, model training, semantic word similarity, word analogies, and comparative model evaluation.

---

## 1. Project Overview

The objective is to build a complete classical NLP pipeline and compare two text representation techniques:

1. **TF-IDF:** Extracts important words and phrases from text.
2. **GloVe:** Uses pre-trained word embeddings to capture semantic relationships between words.

**Dataset:** 20 Newsgroups  
**Total Samples:** 3,523  
**Number of Classes:** 4  
**Task:** Multi-class text classification

### Dataset Categories

| Category | Description |
|---|---|
| `comp.graphics` | Computer graphics |
| `rec.sport.baseball` | Baseball and sports |
| `sci.med` | Medical and healthcare |
| `talk.politics.misc` | Politics and general discussion |

---

## 2. Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Gensim
- SciPy
- TF-IDF Vectorizer
- Logistic Regression
- GloVe Word Embeddings

---

## 3. Project Structure

```text
Classical NLP Baseline and Embeddings/
|
|-- data/
|   |-- text_dataset.csv
|
|-- results/
|   |-- tfidf_metrics.json
|   |-- tfidf_confusion_matrix.png
|   |-- glove_metrics.json
|
|-- dataset.py
|-- preprocessing.py
|-- train_tfidf.py
|-- embeddings.py
|-- main.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

### Important Files

| File | Purpose |
|---|---|
| `dataset.py` | Creates the labelled text dataset |
| `preprocessing.py` | Cleans and tokenizes text |
| `train_tfidf.py` | Trains and evaluates the TF-IDF model |
| `embeddings.py` | Loads GloVe and evaluates sentence embeddings |
| `main.py` | Executes the complete NLP pipeline |
| `requirements.txt` | Lists pinned project dependencies |

---

## 4. Dataset Preparation and Preprocessing

The 20 Newsgroups dataset was used to create a labelled text classification dataset.

### Dataset Preparation

- Selected four categories from the 20 Newsgroups dataset.
- Removed email headers, footers, and quoted text.
- Converted text to lowercase.
- Removed URLs and email addresses.
- Removed punctuation and numbers.
- Removed extra whitespace.
- Tokenized text.
- Removed duplicate text samples.
- Retained documents containing at least five words.
- Limited each document to its first 50 words to create short-text samples.

### Dataset Statistics

| Description | Value |
|---|---:|
| Total samples | 3,523 |
| Number of classes | 4 |
| Training samples | 2,818 |
| Testing samples | 705 |
| Test split | 20% |
| Maximum document length | 50 words |

A stratified train-test split was performed using:

```python
train_test_split(
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

This ensures that the class distribution is maintained across training and testing datasets.

---

## 5. TF-IDF Baseline Model

The first experiment uses a TF-IDF vectorizer combined with Logistic Regression.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Feature extraction | TfidfVectorizer |
| Maximum features | 20,000 |
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Sublinear TF | True |
| Stop-word removal | English |
| Classifier | Logistic Regression |
| Maximum iterations | 1,000 |
| Class weighting | Balanced |

### TF-IDF Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | **88.94%** |
| Macro F1-score | **0.8864** |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Graphics | Baseball | Medical | Politics |
|---|---:|---:|---:|---:|
| Graphics | 170 | 2 | 7 | 6 |
| Baseball | 5 | 165 | 4 | 12 |
| Medical | 5 | 1 | 168 | 12 |
| Politics | 4 | 7 | 13 | 124 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| comp.graphics | 0.92 | 0.92 | 0.92 |
| rec.sport.baseball | 0.94 | 0.89 | 0.91 |
| sci.med | 0.88 | 0.90 | 0.89 |
| talk.politics.misc | 0.81 | 0.84 | 0.82 |
| **Macro Average** | **0.89** | **0.89** | **0.89** |

### Top 10 Important Words Per Class

The following features were extracted from the Logistic Regression model coefficients.

**comp.graphics**

1. graphics
2. computer
3. file
4. image
5. d
6. files
7. x
8. program
9. looking
10. images

**rec.sport.baseball**

1. game
2. baseball
3. year
4. team
5. games
6. hit
7. players
8. season
9. play
10. player

**sci.med**

1. doctor
2. medical
3. msg
4. disease
5. friend
6. food
7. blood
8. treatment
9. sci
10. cancer

**talk.politics.misc**

1. government
2. clinton
3. people
4. batf
5. men
6. homosexuals
7. homosexual
8. law
9. mr
10. president

---

## 6. GloVe Word Embeddings

The second experiment uses pre-trained GloVe word embeddings.

| Parameter | Value |
|---|---|
| Pre-trained model | `glove-wiki-gigaword-50` |
| Embedding dimension | 50 |
| Library | Gensim |

GloVe captures semantic relationships between words through their vector representations.

### Five Nearest Words

**Word: computer**

| Similar Word | Similarity |
|---|---:|
| computers | 0.9165 |
| software | 0.8815 |
| technology | 0.8526 |
| electronic | 0.8126 |
| internet | 0.8060 |

**Word: science**

| Similar Word | Similarity |
|---|---:|
| sciences | 0.8548 |
| research | 0.8437 |
| institute | 0.8386 |
| studies | 0.8369 |
| physics | 0.8314 |

### Word Analogy

The following word analogy was successfully demonstrated:

```text
king - man + woman -> queen
```

This demonstrates how word embeddings can capture semantic relationships between words.

---

## 7. Sentence Vector Generation

Each document was converted into a sentence vector by averaging the GloVe vectors of its individual words.

### Implementation Process

1. Clean and tokenize each document.
2. Retrieve the corresponding GloVe word vectors.
3. Average the available word vectors.
4. Generate a 50-dimensional sentence representation.
5. Train Logistic Regression using the sentence vectors.
6. Evaluate predictions using Accuracy and Macro F1-score.

### GloVe Classification Results

| Metric | Result |
|---|---:|
| Accuracy | **85.11%** |
| Macro F1-score | **0.8478** |

---

## 8. Final Model Comparison

Both models were evaluated using the same training and testing split.

### Performance Comparison

| Evaluation Metric | TF-IDF | GloVe |
|---|---:|---:|
| Accuracy | **88.94%** | 85.11% |
| Macro F1-score | **0.8864** | 0.8478 |

### Interpretation

**TF-IDF Model**

- Achieved 88.94% accuracy.
- Achieved a Macro F1-score of 0.8864.
- Identifies important words and phrases based on their frequency and importance within documents.
- English stop-word removal helps reduce uninformative features.
- Provides a strong traditional NLP baseline.

**GloVe Model**

- Achieved 85.11% accuracy.
- Achieved a Macro F1-score of 0.8478.
- Uses pre-trained semantic word representations.
- Generates sentence representations by averaging word vectors.
- Successfully demonstrates semantic similarity and word analogy.

### Key Findings

TF-IDF outperformed averaged GloVe sentence vectors by:

- **3.83 percentage points** in accuracy.
- **0.0386** in Macro F1-score.

TF-IDF performed better in this experiment because it preserves distinctive keywords and phrases that are useful for topic classification.

Averaging word vectors loses word order and can dilute distinctive keywords, which may reduce classification performance.

---

## 9. How to Run the Project

### Prerequisites

- Python 3.11
- pip
- Internet connection for downloading the pre-trained GloVe vectors and, when needed, the 20 Newsgroups dataset.

### Step 1: Clone the Repository

```powershell
git clone https://github.com/kalyanasundar66/Week-3-Assessment-Task-3-Classical-NLP-Baseline-and-Embeddings.git
```

### Step 2: Navigate to the Project Folder

```powershell
cd "Week-3-Assessment-Task-3-Classical-NLP-Baseline-and-Embeddings"
```

### Step 3: Create a Virtual Environment

```powershell
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

### Step 6: Run the Complete Project

```powershell
python main.py
```

The integrated execution runs:

1. Dataset loading.
2. TF-IDF feature extraction.
3. Logistic Regression training and evaluation.
4. Important word extraction.
5. GloVe model loading.
6. Word similarity analysis.
7. Word analogy demonstration.
8. Sentence vector generation.
9. GloVe classification.
10. Final model comparison.

**Note:** The first GloVe execution may take additional time because the pre-trained embeddings need to be downloaded.

If the dataset is not present, generate it using the dataset preparation script before running the pipeline.

---

## 10. Key Concepts Demonstrated

- Natural Language Processing (NLP)
- Text preprocessing
- Tokenization
- Short-text classification
- TF-IDF feature extraction
- Stop-word removal
- Logistic Regression
- Accuracy and Macro F1 evaluation
- Confusion matrix analysis
- Important feature extraction
- Word embeddings
- GloVe semantic similarity
- Word analogies
- Averaged sentence vectors
- Comparative model evaluation

---

## 11. Final Outcome

Successfully implemented and executed a complete classical NLP classification pipeline using TF-IDF and pre-trained GloVe embeddings.

### Final Results

| Result | Outcome |
|---|---|
| TF-IDF Accuracy | **88.94%** |
| GloVe Accuracy | 85.11% |
| TF-IDF Macro F1 | **0.8864** |
| GloVe Macro F1 | 0.8478 |
| Word Analogy | queen |
| Dataset Samples | 3,523 |
| Classification Categories | 4 |
| Maximum document length | 50 words |

**Assessment Status: Completed**

Both models were evaluated on the same train-test split. TF-IDF achieved better classification performance than averaged GloVe sentence vectors in this experiment.
