import streamlit as st
from collections import defaultdict, Counter

sentences = [
    "I am learning Python",
    "I am going to college",
    "Machine learning is interesting",
    "Machine learning is useful",
    "Natural language processing is useful",
    "Python is easy to learn",
    "Artificial intelligence is powerful",
    "Students are learning Python",
    "I am studying computer science"
]

bigram = defaultdict(Counter)
trigram = defaultdict(Counter)

for sentence in sentences:
    words = sentence.lower().split()

    for i in range(len(words) - 1):
        bigram[words[i]][words[i+1]] += 1

    for i in range(len(words) - 2):
        trigram[(words[i], words[i+1])][words[i+2]] += 1

def predict_next(sentence):
    words = sentence.lower().split()

    if len(words) >= 2:
        result = trigram.get((words[-2], words[-1]))
        if result:
            return result.most_common(1)[0][0]

    if words:
        result = bigram.get(words[-1])
        if result:
            return result.most_common(1)[0][0]

    return None

st.title("Next Word Prediction using NLP")
st.write("Enter multiple sentences, one per line.")

user_text = st.text_area("Enter your sentences:")

if st.button("Predict Next Word"):
    lines = [x.strip() for x in user_text.split("\n") if x.strip()]

    if not lines:
        st.warning("Please enter a sentence.")
    else:
        for line in lines:
            prediction = predict_next(line)

            if prediction:
                st.success(f"{line} → {prediction}")
            else:
                st.warning(f"No prediction found for: {line}")