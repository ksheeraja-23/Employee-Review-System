import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed dataset
df = pd.read_csv("final_data_with_integration.csv")

# -------------------------------
# 1. Sentiment Distribution
# -------------------------------
plt.figure()
df['sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# -------------------------------
# 2. Ratings Distribution
# -------------------------------
plt.figure()
df['ratings'].hist()
plt.title("Ratings Distribution")
plt.xlabel("Ratings")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# 3. VADER Compound Score Distribution
# -------------------------------
plt.figure()
df['vader_compound'].hist()
plt.title("VADER Compound Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# 4. Boxplot (Outlier Detection)
# -------------------------------
plt.figure()
df[['afinn_score', 'vader_compound']].boxplot()
plt.title("Outlier Detection")
plt.show()

# -------------------------------
# 5. Correlation Heatmap
# -------------------------------
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()