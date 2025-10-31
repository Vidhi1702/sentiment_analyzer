import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import mlflow                     
import mlflow.sklearn             

print("Loading dataset...")
# Load the dataset
data = pd.read_csv('IMDB Dataset.csv')

# Pre-process the data: Convert 'positive'/'negative' to 1/0
data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})

print("Dataset loaded and preprocessed.")

# Define X (features) and y (target)
X = data['review']
y = data['sentiment']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Building pipeline...")
# Create the ML pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
    ('clf', LogisticRegression())
])

print("Training model...")

# Start MLflow experiment tracking
mlflow.set_experiment("IMDB_Sentiment_Analysis")  # creates if not existing

with mlflow.start_run(run_name="LogisticRegression_TFIDF"):
    # Train the model
    pipeline.fit(X_train, y_train)

    # Evaluate model
    accuracy = pipeline.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Log hyperparameters
    mlflow.log_param("vectorizer", "TF-IDF")
    mlflow.log_param("max_features", 5000)
    mlflow.log_param("model_type", "LogisticRegression")

    # Log metric
    mlflow.log_metric("accuracy", accuracy)

    # Log model artifact
    mlflow.sklearn.log_model(pipeline, "model")

    # Save model locally
    joblib.dump(pipeline, 'model.pkl')
    mlflow.log_artifact("model.pkl")

print("Model training complete.")
