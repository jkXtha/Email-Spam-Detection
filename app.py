import streamlit as st
import joblib

# Load saved model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Email Spam Detector")

st.title("📧 Email Spam Detection")

st.write("Enter an email message below.")

message = st.text_area("Email Text")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter an email.")
    else:

        data = vectorizer.transform([message])

        prediction = model.predict(data)[0]

        probability = model.predict_proba(data)

        if prediction == 1:
            st.error("🚨 Spam Email")
        else:
            st.success("✅ Not Spam")

        st.write("Confidence:")

        st.write(probability)