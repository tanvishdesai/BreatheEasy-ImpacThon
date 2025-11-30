import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ==========================================
# Configuration
# ==========================================
DATASET_PATH = "./dataset-info-air-quality/city_day.csv"
CITY_NAME = "Ahmedabad" # Filter for this city
TARGET_COL = "PM2.5"
SEQ_LENGTH = 7 # Past 7 days to predict next day
PREDICT_STEPS = 1
TRAIN_SPLIT = 0.8
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
HIDDEN_SIZE = 50
NUM_LAYERS = 1
MODEL_SAVE_PATH = "lstm_air_quality_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. Data Loading & Preprocessing
# ==========================================

def load_and_preprocess_data(filepath, city, target_col):
    if not os.path.exists(filepath):
        print(f"Error: File {filepath} not found.")
        return None, None

    df = pd.read_csv(filepath)
    
    # Filter by city
    df_city = df[df['City'] == city].copy()
    
    # Select target column and handle missing values
    # Forward fill then backward fill
    data = df_city[[target_col]].copy()
    data[target_col] = data[target_col].ffill().bfill()
    
    # If still NaN (e.g. empty dataset), drop
    data = data.dropna()
    
    if len(data) == 0:
        print(f"No data found for city {city}")
        return None, None

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    return scaled_data, scaler

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

class AirQualityDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==========================================
# 2. Model Architecture (LSTM)
# ==========================================

class AirQualityLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(AirQualityLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

# ==========================================
# 3. Training & Evaluation
# ==========================================

def train_model():
    # Load Data
    print(f"Loading data from {DATASET_PATH} for {CITY_NAME}...")
    data, scaler = load_and_preprocess_data(DATASET_PATH, CITY_NAME, TARGET_COL)
    
    if data is None:
        return

    # Create Sequences
    X, y = create_sequences(data, SEQ_LENGTH)
    
    # Train/Test Split
    train_size = int(len(X) * TRAIN_SPLIT)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    train_dataset = AirQualityDataset(X_train, y_train)
    test_dataset = AirQualityDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Model Setup
    model = AirQualityLSTM(input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=1).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training Loop
    train_losses = []
    print("Starting Training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
            
    # Save Model
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    # Evaluation
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(y_batch.numpy())
            
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Inverse Transform
    predictions_inv = scaler.inverse_transform(predictions)
    actuals_inv = scaler.inverse_transform(actuals)
    
    rmse = np.sqrt(mean_squared_error(actuals_inv, predictions_inv))
    mae = mean_absolute_error(actuals_inv, predictions_inv)
    
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAE: {mae:.4f}")
    
    # ==========================================
    # 4. Graphs Generation
    # ==========================================
    
    # Loss Plot
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_loss.png')
    print("Training loss graph saved to training_loss.png")
    
    # Prediction Plot (First 100 points for clarity)
    plt.figure(figsize=(12, 6))
    plt.plot(actuals_inv[:100], label='Actual PM2.5')
    plt.plot(predictions_inv[:100], label='Predicted PM2.5')
    plt.title(f'Actual vs Predicted PM2.5 for {CITY_NAME} (First 100 Test Samples)')
    plt.xlabel('Time Steps')
    plt.ylabel('PM2.5')
    plt.legend()
    plt.savefig('prediction_comparison.png')
    print("Prediction comparison graph saved to prediction_comparison.png")

if __name__ == "__main__":
    train_model()
