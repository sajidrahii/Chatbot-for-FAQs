# Simply ask normal questions, if it can't answer, it will ask for a reply from you

import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Download necessary NLTK data
nltk.download("punkt")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

# Preprocess the text using NLP libraries like NLTK or SpaCy (tokenize, clean, etc.).
def preprocess(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    tokens = word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(token) for token in tokens])


# Load the data
try:
    with open("conversations.json", "r") as f:
        data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    data = []

df = pd.DataFrame(data)

# Handle empty data
if df.empty:
    df = pd.DataFrame(columns=["input", "output"])

df['processed_input'] = df['input'].apply(preprocess)
df['processed_output'] = df['output'].apply(preprocess)

# Save processed data
df.to_json('processed_data.json', indent=4)

# Model
vectorizer = TfidfVectorizer()

if not df.empty:
    X = vectorizer.fit_transform(df['processed_input'])
else:
    X = None


def get_response(user_input):
    global X, vectorizer, df

    input_processed = preprocess(user_input)

    if X is None or X.shape[0] == 0:
        print("No data to compare with yet.")
        return

    input_vec = vectorizer.transform([input_processed])

    # Match user questions with the most similar FAQ using techniques like cosine similarity or intent matching.
    similarities = cosine_similarity(input_vec, X)
    best_score = similarities.max()
    best_match_idx = similarities.argmax()

    if best_score > 0.4:  # similarity threshold
        # Display the best matching answer as a chatbot response.
        return df.iloc[best_match_idx]['output']
    else:
        print("I don't have the answer to this question at this moment...")
        suggest = input(
            "Do you wanna suggest an answer? (Yes/No): ").strip().lower()

        if suggest == "yes":
            user_answer = input("Your answer: ")

            # Append to the original data list
            new_entry = {"input": user_input, "output": user_answer}
            data.append(new_entry)

            # Again Save the file
            with open("conversations.json", "w") as f:
                json.dump(data, f, indent=4)

            print("Thanks you for your feedback.")

            # Update the model
            df.loc[len(df)] = [user_input, user_answer, preprocess(
                user_input), preprocess(user_answer)]
            X = vectorizer.fit_transform(df['processed_input'])
        else:
            print("Thanks you for your feedback.")


# Saving the model
with open("MyChatBOTModel.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Initialization
if __name__ == "__main__":
    while True:
        user_input = input("Me: ")
        if user_input.lower() == "exit":
            break

        response = get_response(user_input)
        if response:
            print("ChatBOT:", response)
