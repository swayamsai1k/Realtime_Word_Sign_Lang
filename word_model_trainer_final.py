import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score
import pickle
import os

print("--- WORD MODEL TRAINING STARTING (Using KNN) ---")

try:
    # Use the new dataset filename
    df = pd.read_csv('sign_words_dataset_final.csv')
except FileNotFoundError:
    print("ERROR: sign_words_dataset_final.csv not found. Please run word_data_collector_final.py first!")
    exit()

X = df.drop('class', axis=1) 
y = df['class']             

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1234, stratify=y)

print(f"Total data samples: {len(df)}")

# Using n_neighbors=3 for quicker, more decisive guessing
pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)) 

print("Training K-Nearest Neighbors Classifier...")
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Training Complete.")
print(f"Test Accuracy: **{accuracy:.4f}**")

# Use the new model filename
model_filename = 'sign_words_model_final.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"Trained model successfully saved as **{model_filename}**")