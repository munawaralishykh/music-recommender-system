#!/usr/bin/env python
# coding: utf-8

import pandas as pd

# Load CSV file
df = pd.read_csv(r"C:\Users\HomePC\Downloads\project\spotify_millsongdata.csv")

# View data
print(df.head())
print(df.tail())
print(df.shape)
print(df.isnull().sum())

# Sample & clean
df = df.sample(5000).drop('link', axis=1).reset_index(drop=True)
print(df.head())

# Lowercase cleaning
df['text'] = df['text'].str.lower().replace(r'^\w\s', ' ').replace(r'\n', ' ', regex=True)

# NLP preprocessing
import nltk
from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()

# FIX for Python 3.12
nltk.download('punkt')
nltk.download('punkt_tab')      # ★ REQUIRED FIX

def tokenization(txt):
    tokens = nltk.word_tokenize(txt)
    stemming = [stemmer.stem(w) for w in tokens]
    return " ".join(stemming)

# Apply tokenization
df['text'] = df['text'].apply(lambda x: tokenization(x))

# TF-IDF + Similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

tfidvector = TfidfVectorizer(analyzer='word', stop_words='english')
matrix = tfidvector.fit_transform(df['text'])
similarity = cosine_similarity(matrix)

# Recommendation system
def recommendation(song_df):
    idx = df[df['song'] == song_df].index[0]
    distances = sorted(list(enumerate(similarity[idx])), reverse=True, key=lambda x: x[1])

    songs = []
    for m_id in distances[1:21]:
        songs.append(df.iloc[m_id[0]].song)

    return songs

print(recommendation("Crying Over You"))

# Save model
import pickle
pickle.dump(similarity, open('similarity.pkl', 'wb'))
pickle.dump(df, open('df.pkl', 'wb'))
