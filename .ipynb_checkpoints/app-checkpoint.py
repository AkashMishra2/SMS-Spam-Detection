import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string


stop_words = stopwords.words("english")
print(stop_words)

punct = string.punctuation
print(punct)

ps = PorterStemmer()

def transform_text(text):
    # converting text lower
    text = text.lower()

    # converting text into word tokens
    text = nltk.word_tokenize(text)

    # keeping the text into alphanumeric or alphabetical(Removing special Characters)
    y = []
    for i in text:  # text converted into list
        if i.isalnum():  # checking alphabetical
            y.append(i)
    text = y[:]
    y.clear()

    # Removal stopwords and punctuation
    for i in text:
        if i not in stop_words and i not in punct:
            y.append(i)
    text = y[:]
    y.clear()
    # Stemming : Bringing all the words into root form
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

tfidf = pickle.load(open('tfidf.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title("Email/Spam Classifier")
input_txt = st.text_input("Enter the message")

if st.button("Predict"):
    # preprocess
    transformed_sms = transform_text(input_txt)
    # Vectorize
    vector_input = tfidf.transform(transformed_sms) # tfidf.transform() is function of sklearn
    # predict
    result = model.predict(vector_input)[0]
    # display
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")