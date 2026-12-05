# CS5720 - Home Assignment 4

**Course:** Neural Networks and Deep Learning  
**University:** University of Central Missouri  
**Semester:** Fall 2026  
**Student Name:** Meghana Haritha Nalla

## Assignment Overview

This assignment covers NLP preprocessing, Named Entity Recognition (NER), and Scaled Dot-Product Attention.

## Part I: Short Answer Questions

Part I explains the following topics:

- Sequence-to-Sequence (Seq2Seq) models and attention
- Hard attention and soft attention
- Self-attention in Transformers
- Query, Key, and Value vectors
- Multi-head attention
- Transformer architecture and positional encodings

## Part II: Programming

### Q1: NLP Preprocessing Pipeline

**File:** `Q1_NLP_Preprocessing.py`

This program performs basic NLP preprocessing using NLTK.

Steps:

1. Tokenizes a sentence into individual words.
2. Removes common English stopwords and punctuation.
3. Applies Porter stemming to reduce words to their root forms.
4. Prints the original tokens, filtered tokens, and stemmed words.

**Library:** NLTK

Run:

```bash
python Q1_NLP_Preprocessing.py
```

### Q2: Named Entity Recognition with spaCy

**File:** `Q2_Named_Entity_Recognition.py`

This program uses spaCy to identify named entities in a sentence.

It displays:

- Entity text
- Entity label
- Starting character position
- Ending character position

**Library:** spaCy

Required model:

```bash
python -m spacy download en_core_web_sm
```

Run:

```bash
python Q2_Named_Entity_Recognition.py
```

### Q3: Scaled Dot-Product Attention

**File:** `Q3_Scaled_Dot_Product_Attention.py`

This program implements scaled dot-product attention using NumPy.

Steps:

1. Calculates the dot product of Q and K transpose.
2. Scales the scores by the square root of the key dimension.
3. Applies softmax to calculate attention weights.
4. Multiplies the attention weights by V.
5. Displays the attention weights and final output.

**Library:** NumPy

Run:

```bash
python Q3_Scaled_Dot_Product_Attention.py
```

## Installation

Install the required Python libraries:

```bash
python -m pip install nltk spacy numpy
```

Download the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

## Technologies Used

- Python
- NLTK
- spaCy
- NumPy
- Visual Studio Code
- Git and GitHub

## How to Run

1. Clone or download this repository.
2. Open the assignment folder in VS Code.
3. Install the required libraries.
4. Run each Python file using the terminal.
5. Check the program output.

## Conclusion

This assignment provided practical experience with NLP preprocessing, named entity recognition, and scaled dot-product attention. It helped me understand how these techniques are used in natural language processing and deep learning.
