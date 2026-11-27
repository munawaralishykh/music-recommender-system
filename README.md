# Music Recommendation System 🎵

## About the Project

The Music Recommendation System is a Python-based web application that recommends songs to users based on their music preferences.

The system uses machine learning and Natural Language Processing (NLP) techniques to analyze song information and recommend similar songs. It provides an interactive interface where users can explore music and discover songs they may enjoy.

## Features

- Interactive web interface using Streamlit
- Music recommendation based on song similarity
- Song search and recommendation functionality
- Genre-based music selection
- Text processing using NLP techniques
- Content-based recommendation system
- Spotify integration for music-related information (if configured)

## Technologies Used

- **Programming Language:** Python
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** NLTK
- **Data Processing:** Pandas, NumPy
- **Text Vectorization:** TF-IDF Vectorizer
- **Similarity Calculation:** Cosine Similarity
- **Music API:** Spotipy / Spotify API (if configured)

## How It Works

1. The system loads a music dataset.
2. Song information is processed using NLP techniques.
3. TF-IDF Vectorizer converts text data into numerical vectors.
4. Cosine Similarity calculates similarities between songs.
5. The system recommends songs based on the selected song or user preferences.

## Project Structure

```text
Music-Recommendation-System/
│
├── app.py
├── spotify_millsongdata.csv
├── df.pkl
├── similarity.pkl
├── requirements.txt
└── README.md
```

*Note: The actual project structure may differ.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Music-Recommendation-System.git
```

### 2. Navigate to Project Folder

```bash
cd Music-Recommendation-System
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Machine Learning Techniques

- Natural Language Processing (NLP)
- Porter Stemmer
- TF-IDF Vectorization
- Cosine Similarity
- Content-Based Filtering

## Purpose of the Project

The main purpose of this project is to develop a music recommendation application that helps users discover songs based on similarity and their musical interests.

## Author

**Munawar Ali**

BS Computer Science

## License

This project was developed for academic and educational purposes.
