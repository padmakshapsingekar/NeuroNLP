# 🧠 NeuroNLP – Semantic Text Intelligence & Sentiment Studio

An AI-powered sentiment analysis application that analyses movie reviews and classifies them as Positive or Negative using Machine Learning.

Built using Python, Scikit-learn and Streamlit.

## 🚀 Project Overview

NeuroNLP is a sentiment analysis system developed using the IMDb movie reviews dataset.

The project uses Natural Language Processing (NLP) and Machine Learning techniques to understand the sentiment expressed in movie reviews.

The trained model is integrated into an interactive Streamlit web application.

## ✨ Features

- Single Review Sentiment Analysis
- CSV-Based Batch Sentiment Analysis
- Positive and Negative Sentiment Classification
- Prediction Confidence Score
- Sentiment Distribution Visualization
- Downloadable Prediction Results
- Input Validation and Error Handling
- Interactive and User-Friendly Interface

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- NLP
- Machine Learning
- TF-IDF Vectorization
- Logistic Regression

## 🤖 Machine Learning Model

The model was trained using the IMDb 50K Movie Reviews Dataset.

Model development included:

- Text preprocessing and cleaning
- TF-IDF feature extraction
- Logistic Regression classification
- Word unigram and bigram experiments
- Model evaluation using accuracy, precision, recall and F1-score
- Confusion matrix analysis
- Saving the trained model using Joblib

### Model Performance

The best-performing unigram Logistic Regression model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 90.28% |
| F1-Score | 90.46% |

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
    └── csv_analysis.png
```

## 📸 Application Screenshots

Add your application screenshots in the `screenshots` folder.

![NeuroNLP Application](screenshots/home.png)

## 🔮 Future Improvements

- Improve model performance with advanced NLP techniques.
- Add more machine learning models for comparison.
- Deploy the application online.
- Add sentiment analysis for additional text categories.

## 👨‍💻 Author

**Padmaksh Apsingekar**

Third Year B.Tech – Computer Engineering

Interested in Machine Learning, Data Analytics and Natural Language Processing.

---

⭐ If you find this project interesting, consider giving it a star!