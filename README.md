# 🧠 NeuroNLP – Semantic Text Intelligence & Sentiment Studio

An AI-powered sentiment analysis application that analyzes movie reviews and classifies them as Positive or Negative using Machine Learning and Transformer-based NLP models.

Built using Python, Scikit-learn, Hugging Face Transformers, PyTorch and Streamlit.

## 🚀 Project Overview

NeuroNLP is a sentiment analysis system developed using the IMDb 50K Movie Reviews Dataset.

The project uses Natural Language Processing (NLP), Machine Learning and Deep Learning techniques to understand the sentiment expressed in movie reviews.

It integrates two sentiment analysis models:

- Logistic Regression – A custom-trained Machine Learning model.
- DistilBERT – A pre-trained Transformer model from Hugging Face.

Both models are integrated into an interactive Streamlit web application, allowing users to analyze reviews and compare model predictions.

## ✨ Features

- Single Review Sentiment Analysis
- CSV-Based Batch Sentiment Analysis
- Positive and Negative Sentiment Classification
- Prediction Confidence Scores
- Sentiment Distribution Visualization
- Downloadable Prediction Results
- Logistic Regression and DistilBERT Comparison
- Side-by-Side Model Predictions
- Interactive Example Reviews
- Model Information Section
- Input Validation and Error Handling
- Interactive and User-Friendly Interface

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Hugging Face Transformers
- PyTorch
- Joblib
- NLP
- Machine Learning
- Deep Learning
- TF-IDF Vectorization
- Logistic Regression
- DistilBERT

## 🤖 Machine Learning Model

The custom Logistic Regression model was trained using the IMDb 50K Movie Reviews Dataset.

Model development included:

- Text preprocessing and cleaning
- TF-IDF feature extraction
- Logistic Regression classification
- Word unigram and bigram experiments
- Model evaluation using accuracy, precision, recall and F1-score
- Confusion matrix analysis
- Saving the trained model using Joblib

### Logistic Regression Performance

The best-performing unigram TF-IDF Logistic Regression model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 90.28% |
| F1-Score | 90.46% |

## 🧠 Transformer Integration – DistilBERT

NeuroNLP also integrates a pre-trained DistilBERT sentiment analysis model from Hugging Face.

Model used:

`distilbert/distilbert-base-uncased-finetuned-sst-2-english`

Features include:

- Pre-trained Transformer-based sentiment classification.
- Context-aware text analysis.
- Confidence score generation.
- Cached model loading for improved application performance.
- Long-text handling using truncation.

## ⚖️ Model Comparison

Both models were evaluated on the same selected IMDb review sample.

| Metric | Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 91.67% | 85.67% |
| Total Prediction Time | 0.544 sec | 4.304 sec |
| Average Time per Review | 1.812 ms | 14.347 ms |

### Observations

- Logistic Regression achieved higher accuracy in this experiment.
- Logistic Regression was significantly faster than DistilBERT.
- DistilBERT demonstrated the computational cost of using a Transformer-based model.

These results represent the recorded experiment and may vary with hardware and evaluation settings.

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd NeuroNLP
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Note:** The DistilBERT model is downloaded from Hugging Face when it is loaded for the first time. An internet connection is required for the initial download.

## 📂 Project Structure

```text
NeuroNLP/
│
├── app.py
├── sentiment_pipeline.joblib
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    ├── home.png
    ├── single_review.png
    ├── csv_analysis.png
    └── compare_models.png
```

## 📸 Application Screenshots

### Home Page
![NeuroNLP Home](screenshots/home.png)

### Single Review Analysis
![Single Review](screenshots/single_review.png)

### CSV Batch Analysis
![CSV Analysis](screenshots/csv_analysis.png)

### Model Comparison
![Model Comparison](screenshots/compare_models.png)

## 🔮 Future Improvements

- Improve model performance with advanced NLP techniques.
- Experiment with additional Transformer models.
- Deploy the application online.
- Add similarity-based review search.
- Extend sentiment analysis to additional text categories.

## 👨‍💻 Author

**Padmaksh Apsingekar**

Third Year B.Tech – Computer Engineering

Interested in Machine Learning, Data Analytics and Natural Language Processing.

---

⭐ If you find this project interesting, consider giving it a star!