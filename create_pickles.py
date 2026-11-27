import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem.porter import PorterStemmer

# Load CSV
df = pd.read_csv(r"C:\Users\HomePC\Downloads\project\spotify_millsongdata.csv")

# Sample & clean
df = df.sample(5000).drop('link', axis=1).reset_index(drop=True)
df['text'] = df['text'].str.lower().replace(r'^\w\s', ' ').replace(r'\n', ' ', regex=True)

# Tokenization & stemming
nltk.download('punkt')
stemmer = PorterStemmer()

def tokenization(txt):
    tokens = nltk.word_tokenize(txt)
    return " ".join([stemmer.stem(w) for w in tokens])

df['text'] = df['text'].apply(tokenization)

# TF-IDF + similarity
tfidvector = TfidfVectorizer(analyzer='word', stop_words='english')
matrix = tfidvector.fit_transform(df['text'])
similarity = cosine_similarity(matrix)

# Save manually as pickle files
with open(r"C:\Users\HomePC\Downloads\project\df.pkl", "wb") as f:
    pickle.dump(df, f)

with open(r"C:\Users\HomePC\Downloads\project\similarity.pkl", "wb") as f:
    pickle.dump(similarity, f)

print("Pickle files created successfully!")
