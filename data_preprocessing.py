import pandas as pd
import re
from afinn import Afinn
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --- NLP Setup ---
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from nltk import pos_tag

lemmatizer = WordNetLemmatizer()

# --- Sentiment Tools ---
afinn = Afinn()
vader = SentimentIntensityAnalyzer()

# ==============================
# STEP 1: LOAD DATASET 1 (FIXED PATH)
# ==============================

df1 = pd.read_csv(
    "Urban_company_reviews.csv",   # ✅ fixed path
    encoding='latin1'
)

df1.columns = df1.columns.str.strip().str.lower()

# Combine text
df1['full_text'] = df1['review_title'].fillna('') + " " + df1['review_comment'].fillna('')

# ==============================
# TEXT CLEANING
# ==============================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def lemmatize_text(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    pos_tags = pos_tag(tokens)

    lemmas = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]

    return " ".join(lemmas)

df1['processed_text'] = df1['full_text'].apply(lemmatize_text)

# ==============================
# SENTIMENT ANALYSIS
# ==============================

df1['afinn_score'] = df1['processed_text'].apply(lambda x: afinn.score(x))

def get_vader_scores(text):
    scores = vader.polarity_scores(str(text))
    return pd.Series([
        scores['neg'],
        scores['neu'],
        scores['pos'],
        scores['compound']
    ])

df1[['vader_neg', 'vader_neu', 'vader_pos', 'vader_compound']] = df1['full_text'].apply(get_vader_scores)

# ==============================
# RATING → SENTIMENT
# ==============================

def rating_sentiment(rating):
    try:
        rating = float(rating)
        if rating >= 4:
            return "Positive"
        elif rating == 3:
            return "Neutral"
        else:
            return "Negative"
    except:
        return "Neutral"

df1['sentiment'] = df1['ratings'].apply(rating_sentiment)

# ==============================
# KEYWORD FEATURES
# ==============================

negation_words = {"not", "no", "never", "n't"}

def keyword_score(text, keywords):
    tokens = str(text).split()
    for i, word in enumerate(tokens):
        if word in keywords:
            window = tokens[max(0, i-3):i]
            if any(neg in window for neg in negation_words):
                return -1
            else:
                return 1
    return 0

ease_keywords = ["easy", "simple", "smooth", "effortless", "userfriendly"]
intent_keywords = ["use", "continue", "keep", "install", "try"]
usefulness_keywords = ["useful", "helpful", "beneficial", "valuable", "convenient"]

df1['ease_of_use'] = df1['processed_text'].apply(lambda x: keyword_score(x, ease_keywords))
df1['intention_to_use'] = df1['processed_text'].apply(lambda x: keyword_score(x, intent_keywords))
df1['usefulness'] = df1['processed_text'].apply(lambda x: keyword_score(x, usefulness_keywords))

# Drop temp columns
df1.drop(columns=['full_text', 'processed_text'], inplace=True)

# ==============================
# STEP 2: LOAD DATASET 2 (SAFE)
# ==============================

try:
    df2 = pd.read_csv("Final data.csv")  # ✅ update if needed
    df2.columns = df2.columns.str.strip().str.lower()

    df2.rename(columns={
        'content': 'review_comment',
        'score': 'ratings'
    }, inplace=True)

    df2['review_title'] = ""

except:
    print("⚠️ Dataset 2 not found, skipping...")
    df2 = pd.DataFrame()

# ==============================
# STEP 3: INTEGRATION
# ==============================

final_columns = [
    'ratings',
    'review_title',
    'review_comment',
    'afinn_score',
    'vader_neg',
    'vader_neu',
    'vader_pos',
    'vader_compound',
    'sentiment',
    'ease_of_use',
    'intention_to_use',
    'usefulness'
]

for col in final_columns:
    if col not in df1.columns:
        df1[col] = 0
    if col not in df2.columns:
        df2[col] = 0

df1 = df1[final_columns]

if not df2.empty:
    df2 = df2[final_columns]
    final_df = pd.concat([df1, df2], ignore_index=True)
else:
    final_df = df1

# ==============================
# STEP 4: SAVE OUTPUT (FIXED PATH)
# ==============================

final_df.to_csv("final_data_with_integration.csv", index=False)

print("✅ Pipeline complete! File saved as final_data_with_integration.csv")