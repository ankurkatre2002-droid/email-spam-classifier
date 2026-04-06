# 📧 Email Spam Classifier

A machine learning project that classifies emails and SMS messages as **Spam** or **Not Spam** using NLP and Naive Bayes.

---

## 🗂️ Project Structure

```
email-spam-classifier/
│
├── app.py                  # Streamlit web app
├── requirements.txt        # Dependencies
│
├── src/
│   ├── preprocess.py       # Text cleaning & transformation
│   ├── train.py            # Model training & saving
│   └── predict.py          # Load model & predict
│
├── models/
│   ├── model.pkl           # Trained Naive Bayes model
│   └── vectorizer.pkl      # TF-IDF vectorizer
│
├── data/
│   └── spam.csv            # Dataset (UCI SMS Spam Collection)
│
└── notebooks/
    └── spam_classifier.ipynb  # Original notebook
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/ankurkatre2002-droid/email-spam-classifier.git
cd email-spam-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
cd src
python train.py
```
This will generate `model.pkl` and `vectorizer.pkl` in the `models/` folder.

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 🧠 How It Works

| Step | Description |
|------|-------------|
| Data Cleaning | Removed duplicates, dropped null columns |
| Text Preprocessing | Lowercase → Tokenize → Remove stopwords → Stemming |
| Feature Extraction | TF-IDF Vectorizer (max 3000 features) |
| Model | Multinomial Naive Bayes |
| Accuracy | ~97.1% |
| Precision | 100% (zero false positives on test set) |

---

## 📊 Model Comparison

| Algorithm | Accuracy | Precision |
|-----------|----------|-----------|
| Multinomial NB | 97.1% | 100% |
| Extra Trees | 97.8% | 96.7% |
| Random Forest | 97.7% | 97.5% |
| SVM | 97.6% | 97.5% |
| Logistic Regression | 95.6% | 96.9% |

**Multinomial NB was chosen** for its perfect precision (no legitimate emails flagged as spam).

---

## 📁 Dataset

- **Source:** [UCI SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Size:** 5,572 messages (5,169 after removing duplicates)
- **Classes:** Ham (87.4%) | Spam (12.6%)

---

## 🛠️ Tech Stack

`Python` `Scikit-learn` `NLTK` `Pandas` `NumPy` `Streamlit` `TF-IDF` `Naive Bayes`

---

## 👤 Author

**Ankur Katre**  
M.Tech Data Science & AI — VIT Bhopal  
[GitHub](https://github.com/ankurkatre2002-droid) | [LinkedIn](https://linkedin.com/in/ankur-katre-aa7a41372)
