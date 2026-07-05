import torch
import torch.nn as nn

class CipherSightCNN(nn.Module):
    def __init__(self, num_classes=7, seq_len=50, num_features=3):
        super(CipherSightCNN, self).__init__()
        # Conv1d expects input shape: (batch_size, num_features, seq_len)
        # So we will transpose the input in forward pass
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2) # reduces sequence length by 2 (e.g. 50 -> 25)
        
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        
        # After two conv + poolings:
        # Input length: 50
        # Pool 1: 50 -> 25
        # Pool 2: 25 -> 12
        self.fc_input_dim = 64 * 12
        
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # Input x shape: (batch_size, seq_len, num_features) -> e.g., (B, 50, 3)
        # Transpose to (batch_size, num_features, seq_len) -> (B, 3, 50)
        x = x.transpose(1, 2)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
