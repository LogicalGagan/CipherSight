import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from model import CipherSightCNN

# Set random seed
torch.manual_seed(42)
np.random.seed(42)

class FlowDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

def train_dl(data_dir="data/processed", model_dir="models", epochs=30, batch_size=32, lr=0.001):
    os.makedirs(model_dir, exist_ok=True)
    
    # Load files (use augmented files if available)
    seq_name = "flow_features_seq_aug.npy" if os.path.exists(os.path.join(data_dir, "flow_features_seq_aug.npy")) else "flow_features_seq.npy"
    labels_name = "flow_labels_aug.csv" if os.path.exists(os.path.join(data_dir, "flow_labels_aug.csv")) else "flow_labels.csv"
    
    seq_path = os.path.join(data_dir, seq_name)
    labels_path = os.path.join(data_dir, labels_name)
    
    print(f"Loading sequence features from {seq_path}...")
    X = np.load(seq_path) # shape: (num_flows, seq_len, 3)
    df_labels = pd.read_csv(labels_path)
    y_raw = df_labels["label"].values
    
    # Encode labels to integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # Save the label encoder
    import joblib
    joblib.dump(le, os.path.join(model_dir, "label_encoder.joblib"))
    
    # Normalize features (MinMax or Standard scaling for size and IAT)
    # Sizes can go up to 1500, IATs up to seconds. Let's apply a robust normalization.
    # We will log transform the sizes and IATs to scale down massive values, or simple scaling.
    # size = size / 1500
    # iat = log1p(iat)
    # direction = dir (-1 or 1, already scaled)
    X_norm = X.copy()
    X_norm[:, :, 0] = X_norm[:, :, 0] / 1500.0 # Normalize size
    X_norm[:, :, 2] = np.log1p(X_norm[:, :, 2]) # Log transform IAT to compress outliers
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.3, random_state=42, stratify=y
    )
    
    train_dataset = FlowDataset(X_train, y_train)
    test_dataset = FlowDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(le.classes_)
    model = CipherSightCNN(num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"Training 1D-CNN model on device: {device}...")
    print(f"Dataset summary: Train={len(train_dataset)}, Test={len(test_dataset)}")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_x.size(0)
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = (correct / total) * 100
        
        # Validation
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                test_loss += loss.item() * batch_x.size(0)
                _, predicted = outputs.max(1)
                test_total += batch_y.size(0)
                test_correct += predicted.eq(batch_y).sum().item()
                
        val_loss = test_loss / len(test_loader.dataset)
        val_acc = (test_correct / test_total) * 100
        
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
            
    # Save the PyTorch model weights
    model_path = os.path.join(model_dir, "ciphersight_cnn.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel training finished! Saved weights to {model_path}")
    
    # Save target classes list to model folder
    classes_path = os.path.join(model_dir, "classes.npy")
    np.save(classes_path, le.classes_)

if __name__ == "__main__":
    train_dl()
