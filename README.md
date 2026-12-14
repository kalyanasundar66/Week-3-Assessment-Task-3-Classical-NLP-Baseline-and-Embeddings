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
|-- baseline_model.py
|-- train_tfidf.py
|-- embeddings.py
|-- main.py
|-- baseline_results.csv
|-- requirements.txt
|-- README.md
|-- .gitignore
```

### Important Files

| File | Purpose |
|---|---|
| `dataset.py` | Creates the labelled text dataset |
| `preprocessing.py` | Cleans and tokenizes text |
| `baseline_model.py` | Runs the standalone TF-IDF baseline |
| `train_tfidf.py` | Trains and evaluates the integrated TF-IDF model |
| `embeddings.py` | Loads GloVe and evaluates sentence embeddings |
| `main.py` | Executes the complete NLP pipeline |
| `requirements.txt` | Lists project dependencies |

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

### Dataset Statistics

| Description | Value |
|---|---:|
| Total samples | 3,523 |
| Number of classes | 4 |
| Training samples | 2,818 |
| Testing samples | 705 |
| Test split | 20% |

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
| Classifier | Logistic Regression |
| Maximum iterations | 1,000 |
| Class weighting | Balanced |

### TF-IDF Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | **84.40%** |
| Macro F1-score | **0.8420** |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Graphics | Baseball | Medical | Politics |
|---|---:|---:|---:|---:|
| Graphics | 161 | 6 | 10 | 8 |
| Baseball | 8 | 161 | 9 | 8 |
| Medical | 9 | 8 | 153 | 16 |
| Politics | 4 | 10 | 14 | 120 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| comp.graphics | 0.88 | 0.87 | 0.88 |
| rec.sport.baseball | 0.87 | 0.87 | 0.87 |
| sci.med | 0.82 | 0.82 | 0.82 |
| talk.politics.misc | 0.79 | 0.81 | 0.80 |
| **Macro Average** | **0.84** | **0.84** | **0.84** |

### Top 10 Important Words Per Class

The following features were extracted from the Logistic Regression model coefficients.

**comp.graphics**

1. graphics
2. file
3. computer
4. image
5. d
6. x
7. files
8. program
9. bit
10. format

**rec.sport.baseball**

1. he
2. baseball
3. game
4. team
5. games
6. year
7. players
8. his
9. hit
10. season

**sci.med**

1. my
2. doctor
3. medical
4. msg
5. disease
6. she
7. is
8. of
9. food
10. blood

**talk.politics.misc**

1. government
2. clinton
3. people
4. you
5. were
6. we
7. men
8. mr
9. that
10. homosexuals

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
| Accuracy | 84.40% | **85.11%** |
| Macro F1-score | 0.8420 | **0.8478** |

### Interpretation

**TF-IDF Model**

- Achieved 84.40% accuracy.
- Achieved a Macro F1-score of 0.8420.
- Identifies important words and phrases based on their frequency and importance within documents.
- Provides a strong traditional NLP baseline.

**GloVe Model**

- Achieved 85.11% accuracy.
- Achieved a Macro F1-score of 0.8478.
- Uses pre-trained semantic word representations.
- Generates sentence representations by averaging word vectors.
- Successfully demonstrates semantic similarity and word analogy.

### Key Findings

GloVe outperformed TF-IDF by:

- **0.71 percentage points** in accuracy.
- **0.0058** in Macro F1-score.

In this experiment, averaged GloVe sentence vectors achieved slightly better classification performance than TF-IDF.

The results demonstrate that both traditional statistical features and semantic word representations can be effective for multi-class text classification.

---

## 9. How to Run the Project

### Prerequisites

- Python 3.11
- pip
- Internet connection for downloading the pre-trained GloVe vectors and, when needed, the 20 Newsgroups dataset.

### Step 1: Clone the Repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
```

```powershell
cd "Classical NLP Baseline and Embeddings"
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL.

### Step 2: Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### Step 3: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

### Step 5: Run the Complete Project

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
- Labelled text classification
- TF-IDF feature extraction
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
| TF-IDF Accuracy | 84.40% |
| GloVe Accuracy | 85.11% |
| TF-IDF Macro F1 | 0.8420 |
| GloVe Macro F1 | 0.8478 |
| Word Analogy | queen |
| Dataset Samples | 3,523 |
| Classification Categories | 4 |

**Assessment Status: Completed**

Both models were evaluated on the same train-test split, and GloVe achieved slightly better results in this experiment.