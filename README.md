# Spam-Classifier
Spam / Sentiment Text Classifier
-----------------------------------
Classifies short text messages (e.g. SMS) as "spam" or "ham" (not spam)
using TF-IDF features and a Naive Bayes classifier.

Dataset: This script uses a small built-in sample dataset so it runs
out-of-the-box. To use a real dataset, download the "SMS Spam Collection"
dataset from Kaggle/UCI and replace load_sample_data() with:

    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]

The rest of the pipeline (vectorizing, training, evaluating) stays the same.