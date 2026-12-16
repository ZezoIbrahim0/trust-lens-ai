import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 Spam Message Detector")
st.write("Enter any message below to check if it is **Spam** or **Ham (Normal)**.")



@st.cache_resource
def train_model():
    
    data = pd.read_csv("data/spam.csv")

    
    data["Spam"] = data["Category"].apply(lambda x: 1 if x == "spam" else 0)

    
    X_train, X_test, y_train, y_test = train_test_split(
        data["Message"], data["Spam"], test_size=0.25, random_state=42
    )

    
    clf = Pipeline(
        [
            ("vectorizer", CountVectorizer()),
            ("nb", MultinomialNB()),
        ]
    )

    
    clf.fit(X_train, y_train)

    
    accuracy = clf.score(X_test, y_test)
    return clf, accuracy


clf, accuracy = train_model()


st.sidebar.title("🛡️ TrustLens AI")
st.sidebar.header("Model Info")
st.sidebar.write("**Algorithm:** Multinomial Naive Bayes")
st.sidebar.write("**Vectorizer:** CountVectorizer")
st.sidebar.metric("Test Accuracy", f"{accuracy * 100:.2f}%")



user_input = st.text_area("Paste your message here:", height=120)

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        
        prediction = clf.predict([user_input])[0]
        probabilities = clf.predict_proba([user_input])[0]
        ham_prob = probabilities[0] * 100
        spam_prob = probabilities[1] * 100

        st.write("**Your Message:**", user_input)

        if prediction == 1:
            st.error(f"🚨 Result: SPAM ({spam_prob:.2f}%)")
        else:
            st.success(f"✅ Result: HAM - Normal Message ({ham_prob:.2f}%)")

        col1, col2 = st.columns(2)
        col1.metric("Spam Probability", f"{spam_prob:.2f}%")
        col2.metric("Ham Probability", f"{ham_prob:.2f}%")
