import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer


# ======================================================================
# LOAD DATASET
# ======================================================================

# Dataset location
df = pd.read_csv(
    "datasets/spam.csv",
    encoding="latin-1"
)

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

print("==========================================")
print("SMS SPAM DETECTOR - ML MODEL")
print("==========================================")

print("\nFirst 5 rows:")
print(df.head())


# ======================================================================
# DATA PREPROCESSING
# ======================================================================

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Convert labels
# ham  = 0
# spam = 1

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})


# ======================================================================
# SPLIT INPUT AND OUTPUT
# ======================================================================

X = df['message']
y = df['label']


# ======================================================================
# TRAIN TEST SPLIT
# ======================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ======================================================================
# TF-IDF VECTORIZATION
# ======================================================================

print("\nConverting text into numerical features...")

vectorizer = TfidfVectorizer(
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# ======================================================================
# LOGISTIC REGRESSION MODEL
# ======================================================================

print("Training Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_vec,
    y_train
)


# ======================================================================
# PREDICTION
# ======================================================================

prediction = model.predict(X_test_vec)


# ======================================================================
# MODEL EVALUATION
# ======================================================================

accuracy = accuracy_score(
    y_test,
    prediction
)

train_score = model.score(
    X_train_vec,
    y_train
)

test_score = model.score(
    X_test_vec,
    y_test
)


print("\n==========================================")
print("MODEL PERFORMANCE")
print("==========================================")

print(
    "\nModel Accuracy: {:.2f}%".format(
        accuracy * 100
    )
)

print(
    "Train Score: {:.4f}".format(
        train_score
    )
)

print(
    "Test Score: {:.4f}".format(
        test_score
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction,
        target_names=['Ham', 'Spam']
    )
)


# ======================================================================
# SAVE MODEL
# ======================================================================

print("\nSaving ML model...")

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)


# ======================================================================
# SAVE TF-IDF VECTORIZER
# ======================================================================

print("Saving TF-IDF vectorizer...")

with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)


print("\n==========================================")
print("MODEL TRAINING COMPLETED!")
print("==========================================")

print("\nCreated files:")
print("1. model.pkl")
print("2. vectorizer.pkl")