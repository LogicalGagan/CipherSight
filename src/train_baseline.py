import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def train_baseline(features_path="data/processed/flow_features_agg.csv", model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"Loading aggregate features from {features_path}...")
    df = pd.read_csv(features_path)
    
    # Define features and label
    feature_cols = [
        "total_packets", "total_bytes", "duration", 
        "mean_size", "std_size", "mean_iat", "std_iat", 
        "byte_rate", "packet_rate", "ratio_bytes"
    ]
    
    X = df[feature_cols]
    y = df["label"]
    
    # Split into train and test sets (stratified to ensure class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)} flows")
    print(f"Testing set size: {len(X_test)} flows")
    
    # Initialize and train Random Forest
    print("Training Random Forest Classifier baseline...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    
    accuracy = clf.score(X_test, y_test)
    print("\n" + "="*40)
    print(f"Baseline Accuracy: {accuracy * 100:.2f}%")
    print("="*40)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=sorted(y.unique())))
    
    # Feature Importances
    print("\nFeature Importances:")
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for col, imp in importances.items():
        print(f" - {col}: {imp:.4f}")
        
    # Save the model
    model_path = os.path.join(model_dir, "baseline_rf.joblib")
    joblib.dump(clf, model_path)
    print(f"\nSaved baseline model to {model_path}")

if __name__ == "__main__":
    train_baseline()
