import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import copy
import torch.nn.functional as F

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_PATH = "/kaggle/input/air-quality-data-in-india/city_day.csv"
TARGET_CITY = "Delhi" 
SEQ_LENGTH = 14
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE = 0.001
EMBEDDING_DIM = 10 
HIDDEN_DIM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. MASSIVE DATA PREPARATION (From V4)
# ==========================================
def load_and_preprocess_all_cities(filepath):
    print("Loading global dataset...")
    df = pd.read_csv(filepath)
    df = df.drop(columns=['Xylene', 'PM10', 'Ammonia'], errors='ignore') 
    
    city_counts = df['City'].value_counts()
    valid_cities = city_counts[city_counts > 500].index
    df = df[df['City'].isin(valid_cities)].copy()
    
    print(f"Training on {len(valid_cities)} cities. Total raw rows: {len(df)}")
    
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['City', 'Date'])
    
    # Efficient Groupby Interpolation
    df = df.groupby('City').apply(lambda group: group.interpolate(method='linear', limit_direction='both'))
    df = df.droplevel(0).reset_index(drop=True)
    df = df.fillna(0)
    
    # Feature Engineering
    df['month_sin'] = np.sin(2 * np.pi * df['Date'].dt.month/12)
    df['month_cos'] = np.cos(2 * np.pi * df['Date'].dt.month/12)
    
    le = LabelEncoder()
    df['City_ID'] = le.fit_transform(df['City'])
    
    feature_cols = ['PM2.5', 'NO2', 'CO', 'SO2', 'O3', 'month_sin', 'month_cos', 'City_ID']
    return df, feature_cols, le

df_all, features, city_encoder = load_and_preprocess_all_cities(DATASET_PATH)

# ==========================================
# 2. SCALING & SEQUENCING (From V4)
# ==========================================
num_features = [f for f in features if f != 'City_ID']
scaler_X = RobustScaler()
scaler_y = RobustScaler()

df_all[num_features] = scaler_X.fit_transform(df_all[num_features])
df_all[['PM2.5']] = scaler_y.fit_transform(df_all[['PM2.5']])

def create_sequences_global(df, seq_len):
    all_X_seq = []
    all_y_seq = []
    all_city_ids = []
    
    for city_id in df['City_ID'].unique():
        city_df = df[df['City_ID'] == city_id].copy()
        data_values = city_df[num_features].values
        target_values = city_df['PM2.5'].values
        
        for i in range(len(data_values) - seq_len):
            all_X_seq.append(data_values[i:(i + seq_len)])
            all_y_seq.append(target_values[i + seq_len])
            all_city_ids.append(city_id)
            
    return np.array(all_X_seq), np.array(all_y_seq), np.array(all_city_ids)

print("Generating Sequences...")
X_all, y_all, city_ids_all = create_sequences_global(df_all, SEQ_LENGTH)

# Splitting
target_city_id = city_encoder.transform([TARGET_CITY])[0]
indices = np.arange(len(X_all))
test_mask = (city_ids_all == target_city_id)
target_indices = indices[test_mask]
split_point = int(len(target_indices) * 0.8)

train_indices_target = target_indices[:split_point]
test_indices_target = target_indices[split_point:]
other_cities_indices = indices[~test_mask]

final_train_idx = np.concatenate([other_cities_indices, train_indices_target])
final_test_idx = test_indices_target

class UniversalDataset(Dataset):
    def __init__(self, X, y, city_ids):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.city_ids = torch.tensor(city_ids, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.city_ids[i]

train_dataset = UniversalDataset(X_all[final_train_idx], y_all[final_train_idx], city_ids_all[final_train_idx])
test_dataset = UniversalDataset(X_all[final_test_idx], y_all[final_test_idx], city_ids_all[final_test_idx])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. THE "FINAL BOSS" ARCHITECTURE (V3 + V4)
# ==========================================
class AttentionBlock(nn.Module):
    """From Version 3: The Robust Attention Mechanism"""
    def __init__(self, hidden_dim):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(), # Non-linearity to capture complex dependencies
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        # x shape: [batch, seq_len, hidden_dim]
        weights = self.attention(x)
        weights = F.softmax(weights, dim=1)
        context = torch.sum(weights * x, dim=1) # [batch, hidden_dim]
        return context

class UniversalAttentionModel(nn.Module):
    def __init__(self, num_numerical_cols, num_cities, embedding_dim, hidden_dim):
        super(UniversalAttentionModel, self).__init__()
        
        # 1. City Identity (From V4)
        self.city_embedding = nn.Embedding(num_cities, embedding_dim)
        
        # 2. Feature Extraction (CNN from V3)
        self.conv1 = nn.Conv1d(num_numerical_cols, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout_cnn = nn.Dropout(0.2)
        
        # 3. Time Series Logic (LSTM from V3/V4)
        # Input 64 (from CNN) -> Hidden 128
        self.lstm = nn.LSTM(64, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        
        # 4. Attention Mechanism (From V3)
        self.attention = AttentionBlock(hidden_dim)
        
        # 5. Fusion Layer (Combining Physics + Context)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x, city_id):
        # x: [batch, seq, features]
        
        # CNN Step
        x = x.permute(0, 2, 1) 
        x = self.relu(self.conv1(x))
        x = self.dropout_cnn(x)
        x = x.permute(0, 2, 1) 
        
        # LSTM Step
        lstm_out, _ = self.lstm(x)
        
        # Attention Step (The "Brains")
        context = self.attention(lstm_out) # [batch, hidden_dim]
        
        # Embedding Step (The "Context")
        city_vec = self.city_embedding(city_id) # [batch, embedding_dim]
        
        # Concatenate
        combined = torch.cat((context, city_vec), dim=1)
        
        # Prediction
        return self.fc(combined)

num_cities = len(city_encoder.classes_)
num_features_input = X_all.shape[2]

model = UniversalAttentionModel(num_features_input, num_cities, EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)
print(f"\nModel Architecture: Universal Attention Expert (V5)")
print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

# ==========================================
# 4. TRAINING
# ==========================================
criterion = nn.HuberLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.005, steps_per_epoch=len(train_loader), epochs=EPOCHS)

best_loss = float('inf')
patience = 25
counter = 0

print("\n🚀 Commencing V5 Training...")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for X, y, cid in train_loader:
        X, y, cid = X.to(DEVICE), y.to(DEVICE), cid.to(DEVICE)
        
        optimizer.zero_grad()
        out = model(X, cid)
        loss = criterion(out.squeeze(), y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        train_loss += loss.item()
        
    avg_train_loss = train_loss / len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X, y, cid in test_loader:
            X, y, cid = X.to(DEVICE), y.to(DEVICE), cid.to(DEVICE)
            out = model(X, cid)
            loss = criterion(out.squeeze(), y)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(test_loader)
    
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")
    
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        counter = 0
        torch.save(model.state_dict(), 'v5_model.pth')
    else:
        counter += 1
        if counter >= patience:
            print("Early Stopping.")
            break

# ==========================================
# 5. FINAL UN-SCALED VISUALIZATION
# ==========================================
model.load_state_dict(torch.load('v5_model.pth'))
model.eval()

preds_scaled = []
actuals_scaled = []

with torch.no_grad():
    for X, y, cid in test_loader:
        X, y, cid = X.to(DEVICE), y.to(DEVICE), cid.to(DEVICE)
        out = model(X, cid)
        preds_scaled.append(out.cpu().numpy())
        actuals_scaled.append(y.cpu().numpy())

preds_scaled = np.concatenate(preds_scaled).flatten()
actuals_scaled = np.concatenate(actuals_scaled).flatten()

# Inverse Transform
preds_real = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
actuals_real = scaler_y.inverse_transform(actuals_scaled.reshape(-1, 1)).flatten()

# Metrics
rmse = np.sqrt(mean_squared_error(actuals_real, preds_real))
mae = mean_absolute_error(actuals_real, preds_real)
r2 = r2_score(actuals_real, preds_real)

print("\n" + "★"*40)
print(f"🏅 V5 FINAL BOSS RESULTS (Target: {TARGET_CITY})")
print("★"*40)
print(f"R² Score: {r2:.4f}")
print(f"RMSE:     {rmse:.2f} µg/m³")
print(f"MAE:      {mae:.2f} µg/m³")

# Visualization
plt.figure(figsize=(16, 8))
plt.style.use('seaborn-whitegrid')
plt.plot(actuals_real, color='#bdc3c7', linewidth=2, label='Actual Sensor Data')
plt.plot(preds_real, color='#8e44ad', linewidth=2.5, label=f'V5 Universal Attention (R²={r2:.3f})')
plt.title(f'V5 Final Architecture: Universal Attention Expert ({TARGET_CITY})', fontsize=18, fontweight='bold')
plt.ylabel('PM2.5 (µg/m³)', fontsize=14)
plt.xlabel('Test Days', fontsize=14)
plt.legend(fontsize=12, frameon=True)
plt.tight_layout()
plt.savefig('v5_final_boss.png', dpi=300)
plt.show()