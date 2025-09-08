import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

# Load vectorizer & model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# PorterStemmer (for stemming words)
ps = PorterStemmer()


# Text Preprocessing Function
def transform_text(text):
    # 1) Lowercase
    text = text.lower()

    # 2) Tokenization
    text = nltk.word_tokenize(text)

    # 3) Remove special characters
    y = []
    for i in text:
        if i.isalnum():   # keep only alphabets + numbers
            y.append(i)

    # 4) Remove stopwords & punctuation
    text = y.copy()
    y.clear()
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    # 5) Stemming
    text = y.copy()
    y.clear()
    for i in text:
        y.append(ps.stem(i))

    return y


# Page CSS Styling
st.markdown("""
    <style>
    .stApp {
         background-color: #e3f2fd; /* Light Blue */
        background-image: linear-gradient(to right, #e3f2fd, #bbdefb);
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


# Page Title
st.markdown("<h1 style='text-align: center; color: #2c3e50;'>📩 Email/SMS Spam Classifier</h1>",
            unsafe_allow_html=True)

st.write("### Paste your message below and find out if it's Spam or Not!")


# Sidebar Section
st.sidebar.title("⚙️ About App")
st.sidebar.info("""
This app classifies messages as:
- 🚨 Spam  
- ✅ Not Spam  

Built with **Streamlit + Machine Learning** 🤖
""")


# User Input
input_sms = st.text_area("✍️ Enter your message here:")


# Prediction
if st.button("Predict"):
    if input_sms.strip() == "":
        st.warning("⚠️ Empty message! Please type a message first.")
    else:
        # Step 1: Preprocess
        transformed_text = transform_text(input_sms)
        transformed_text_str = " ".join(transformed_text)

        # Step 2: Vectorize
        vectorized_sms = tfidf.transform([transformed_text_str])

        # Step 3: Predict
        result = model.predict(vectorized_sms)[0]

        # Step 4: Display with Style
        if result == 1:
            st.markdown("<div class='result-box' style='background-color:#ffcccc; color:#b71c1c;'>🚨 This message is SPAM!</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='result-box' style='background-color:#ccffcc; color:#1b5e20;'>✅ This message is NOT SPAM!</div>",
                        unsafe_allow_html=True)
