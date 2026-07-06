import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report


def load_sample_data() -> pd.DataFrame:
    """A small labeled sample dataset so the script is runnable without downloads."""
    data = {
        "text": [
            "Congratulations! You've won a free iPhone, click here to claim now",
            "URGENT: your account will be suspended, verify your password immediately",
            "You have been selected for a $1000 Walmart gift card, claim now!!!",
            "Free entry in a weekly prize draw, text WIN to 80085 now",
            "Limited offer: get 90% off on loans, apply today, no credit check",
            "Hey, are we still meeting for lunch tomorrow?",
            "Can you send me the notes from today's class?",
            "Don't forget to submit the assignment by Friday.",
            "Happy birthday! Hope you have a wonderful day.",
            "Let's catch up this weekend, it's been a while.",
            "Reminder: your electricity bill payment is due next week.",
            "The meeting has been rescheduled to 3 PM tomorrow.",
            "Win a brand new car by clicking this link right now",
            "Your loan of $5000 has been approved, click to receive funds",
            "Congratulations, you are our lucky winner, reply YES to claim",
            "Mom, I'll be home late tonight, don't wait for dinner.",
            "Please review the attached document before our call.",
            "Thanks for helping me move last weekend, really appreciate it.",
        ],
        "label": [
            "spam", "spam", "spam", "spam", "spam",
            "ham", "ham", "ham", "ham", "ham", "ham", "ham",
            "spam", "spam", "spam",
            "ham", "ham", "ham",
        ],
    }
    return pd.DataFrame(data)


def train_model(df: pd.DataFrame):
    """Vectorize text with TF-IDF and train a Naive Bayes classifier."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("F1-score (spam):", round(f1_score(y_test, y_pred, pos_label="spam"), 3))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return model, vectorizer


def predict_message(message: str, model, vectorizer) -> str:
    """Predict whether a new message is spam or ham."""
    vec = vectorizer.transform([message])
    return model.predict(vec)[0]


def main():
    df = load_sample_data()
    model, vectorizer = train_model(df)

    print("\n--- Testing on new messages ---")
    new_messages = [
        "Claim your free prize now by clicking this link",
        "Hi, can we reschedule our meeting to next week?",
    ]
    for msg in new_messages:
        prediction = predict_message(msg, model, vectorizer)
        print(f"'{msg}' -> {prediction}")


if _name_ == "_main_":
    main()