import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def train_rf_public(csv_path="data/consolidated_traffic_data.csv", model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"Loading public benchmark dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Columns to use for training
    feature_cols = [
        "duration", "total_fiat", "total_biat", "min_fiat", "min_biat",
        "max_fiat", "max_biat", "mean_fiat", "mean_biat", "flowPktsPerSecond",
        "flowBytesPerSecond", "min_flowiat", "max_flowiat", "mean_flowiat",
        "std_flowiat"
    ]
    
    # Clean the dataset (remove any NaN or infinite values)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["traffic_type"])
    
    X = df[feature_cols]
    y = df["traffic_type"]
    
    # Simplify classes by combining VPN and non-VPN classes
    # e.g., 'VPN-BROWSING' -> 'BROWSING'
    y = y.apply(lambda x: x.replace("VPN-", ""))
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} flows, Test set: {X_test.shape[0]} flows")
    
    print("Training Random Forest Classifier on public dataset...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    accuracy = clf.score(X_test, y_test)
    
    print("\n" + "="*40)
    print(f"Public Dataset RF Accuracy: {accuracy * 100:.2f}%")
    print("="*40)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    model_path = os.path.join(model_dir, "baseline_rf_public.joblib")
    joblib.dump(clf, model_path)
    print(f"\nSaved public RF model to {model_path}")
    
    # Save feature names list
    np.save(os.path.join(model_dir, "public_features.npy"), np.array(feature_cols))

if __name__ == "__main__":
    import numpy as np
    train_rf_public()
