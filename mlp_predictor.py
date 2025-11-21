"""
High-Performance MLP with Zero-Padding Training Support
This version trains the model on both full windows AND zero-padded windows
to match real-world inference conditions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesDatasetWithPadding(Dataset):
    """
    Dataset that includes both full windows and zero-padded partial windows.
    This ensures the model learns to handle initialization scenarios.
    """
    def __init__(self, data, window_size=10, stride=1, include_padding=True, padding_ratio=0.3):
        """
        Args:
            data: DataFrame with columns [qx,qy,qz,qw,ax,ay,az,wx,wy,wz,mpos,mvel,system_state,x,y,z]
            window_size: Number of timesteps to look back
            stride: Step size for creating windows
            include_padding: Whether to include zero-padded samples
            padding_ratio: Ratio of padded samples to include (0.3 = 30% of dataset)
        """
        self.window_size = window_size
        self.stride = stride
        self.include_padding = include_padding
        
        # Extract feature columns (input) and target columns (output)
        self.feature_cols = ['qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az', 
                             'wx', 'wy', 'wz', 'mpos', 'mvel', 'system_state', 
                             'x', 'y', 'z']
        self.target_cols = ['x', 'y', 'z']
        
        self.data = data[self.feature_cols].values.astype(np.float32)
        self.targets = data[self.target_cols].values.astype(np.float32)
        
        # Create valid indices for FULL windows
        self.full_window_indices = []
        for i in range(0, len(self.data) - window_size, stride):
            self.full_window_indices.append(i)
        
        # Create indices for PADDED windows (if enabled)
        self.padded_window_indices = []
        if include_padding:
            # Sample indices where we'll create padded windows
            n_padded = int(len(self.full_window_indices) * padding_ratio)
            
            # Create padded samples at various points in the sequence
            for _ in range(n_padded):
                # Random position in data
                end_idx = np.random.randint(window_size, len(self.data))
                # Random number of real timesteps (1 to window_size-1)
                n_real_steps = np.random.randint(1, window_size)
                
                self.padded_window_indices.append({
                    'end_idx': end_idx,
                    'n_real_steps': n_real_steps
                })
        
        # Total samples
        self.n_full = len(self.full_window_indices)
        self.n_padded = len(self.padded_window_indices)
        
        print(f"  Full windows: {self.n_full}, Padded windows: {self.n_padded}")
    
    def __len__(self):
        return self.n_full + self.n_padded
    
    def __getitem__(self, idx):
        if idx < self.n_full:
            # Return a FULL window
            start_idx = self.full_window_indices[idx]
            end_idx = start_idx + self.window_size
            
            window = self.data[start_idx:end_idx]
            target = self.targets[end_idx]
        
        else:
            # Return a ZERO-PADDED window
            padded_idx = idx - self.n_full
            info = self.padded_window_indices[padded_idx]
            
            end_idx = info['end_idx']
            n_real_steps = info['n_real_steps']
            
            # Get real data
            start_idx = end_idx - n_real_steps
            real_data = self.data[start_idx:end_idx]
            
            # Create zero-padded window
            n_padding = self.window_size - n_real_steps
            padding = np.zeros((n_padding, self.data.shape[1]), dtype=np.float32)
            window = np.vstack([padding, real_data])
            
            # Target is still the next position
            target = self.targets[end_idx]
        
        return torch.from_numpy(window), torch.from_numpy(target)


class ResidualBlock(nn.Module):
    """
    Residual block with BatchNorm and Dropout for better training.
    """
    def __init__(self, in_features, out_features, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
    
    def forward(self, x):
        identity = self.skip(x)
        out = self.fc(x)
        out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)
        return F.relu(out + identity)


class HighPerformanceMLP(nn.Module):
    """
    High-performance MLP for position prediction with:
    - Temporal feature extraction from windowed input
    - Residual connections
    - BatchNorm and Dropout
    - Efficient forward pass
    """
    def __init__(self, 
                 input_features=16, 
                 window_size=10, 
                 hidden_dims=[512, 256, 128, 64],
                 dropout=0.15):
        """
        Args:
            input_features: Number of features per timestep (16)
            window_size: Number of timesteps in input window
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_features = input_features
        self.window_size = window_size
        
        # Flatten window: (batch, window_size, input_features) -> (batch, window_size * input_features)
        flattened_size = window_size * input_features
        
        # Input projection with residual
        layers = []
        in_dim = flattened_size
        
        for hidden_dim in hidden_dims:
            layers.append(ResidualBlock(in_dim, hidden_dim, dropout))
            in_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # Output layer (3 values: x, y, z)
        self.output_layer = nn.Linear(in_dim, 3)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, window_size, input_features)
        Returns:
            (batch_size, 3) - predicted [x, y, z]
        """
        batch_size = x.size(0)
        
        # Flatten the window
        x = x.view(batch_size, -1)
        
        # Process through encoder
        x = self.encoder(x)
        
        # Output prediction
        x = self.output_layer(x)
        
        return x


class MLPTrainer:
    """
    Trainer class with mixed precision, learning rate scheduling, and early stopping.
    """
    def __init__(self, model, device='cuda', learning_rate=1e-3, weight_decay=1e-5, scaler=None):
        self.model = model.to(device)
        self.device = device
        self.data_scaler = scaler  # StandardScaler for denormalization
        
        # Optimizer with weight decay for regularization
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=5,
            verbose=True
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Mixed precision scaler for performance
        self.scaler = torch.cuda.amp.GradScaler() if device == 'cuda' else None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_losses_real = []  # Real-scale losses
        self.val_losses_real = []    # Real-scale losses
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision training
            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(batch_x)
                    loss = self.criterion(outputs, batch_y)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader, compute_real_metrics=True):
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            compute_real_metrics: If True and scaler is available, compute denormalized metrics
        
        Returns:
            normalized_loss: Loss on normalized data
            real_metrics: Dict with real-scale metrics (MAE, RMSE) or None
        """
        self.model.eval()
        total_loss = 0
        
        # For real-scale metrics
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()
                
                if compute_real_metrics and self.data_scaler is not None:
                    all_predictions.append(outputs.cpu().numpy())
                    all_targets.append(batch_y.cpu().numpy())
        
        normalized_loss = total_loss / len(val_loader)
        
        # Compute real-scale metrics
        real_metrics = None
        if compute_real_metrics and self.data_scaler is not None:
            predictions = np.vstack(all_predictions)
            targets = np.vstack(all_targets)
            
            # Denormalize predictions and targets
            # Create dummy arrays with all 16 features
            dummy_pred = np.zeros((len(predictions), 16), dtype=np.float32)
            dummy_target = np.zeros((len(targets), 16), dtype=np.float32)
            
            # Fill in x, y, z (indices 13, 14, 15)
            dummy_pred[:, 13:16] = predictions
            dummy_target[:, 13:16] = targets
            
            # Inverse transform
            pred_denorm = self.data_scaler.inverse_transform(dummy_pred)[:, 13:16]
            target_denorm = self.data_scaler.inverse_transform(dummy_target)[:, 13:16]
            
            # Compute real-scale metrics
            mae = np.mean(np.abs(pred_denorm - target_denorm))
            rmse = np.sqrt(np.mean((pred_denorm - target_denorm) ** 2))
            
            # Per-dimension metrics
            mae_per_dim = np.mean(np.abs(pred_denorm - target_denorm), axis=0)
            
            real_metrics = {
                'mae': mae,
                'rmse': rmse,
                'mae_x': mae_per_dim[0],
                'mae_y': mae_per_dim[1],
                'mae_z': mae_per_dim[2]
            }
        
        return normalized_loss, real_metrics
    
    def fit(self, train_loader, val_loader, epochs=100, patience=15, 
            display_real_metrics=True, real_metrics_interval=5):
        """
        Train the model with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            patience: Early stopping patience
            display_real_metrics: If True, show real-scale metrics during training
            real_metrics_interval: How often to compute real metrics (every N epochs)
        """
        best_val_loss = float('inf')
        best_real_mae = float('inf')
        patience_counter = 0
        
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        if display_real_metrics and self.data_scaler is not None:
            print("\n" + "="*80)
            print("NOTE: Validation loss is on NORMALIZED data.")
            print("      Real-scale metrics (MAE, RMSE) will be shown every "
                  f"{real_metrics_interval} epochs.")
            print("="*80 + "\n")
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            
            # Compute validation metrics
            compute_real = (display_real_metrics and 
                          self.data_scaler is not None and 
                          (epoch % real_metrics_interval == 0 or epoch == epochs - 1))
            
            val_loss, real_metrics = self.validate(val_loader, compute_real_metrics=compute_real)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Display metrics
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}", end="")
            
            if real_metrics is not None:
                mae = real_metrics['mae']
                rmse = real_metrics['rmse']
                self.train_losses_real.append(None)  # We don't compute train real metrics
                self.val_losses_real.append(mae)
                
                print(f"\n  → Real-scale Metrics: MAE={mae:.6f}, RMSE={rmse:.6f}")
                print(f"     Per-dimension MAE: X={real_metrics['mae_x']:.6f}, "
                      f"Y={real_metrics['mae_y']:.6f}, Z={real_metrics['mae_z']:.6f}", end="")
                
                if mae < best_real_mae:
                    best_real_mae = mae
                    print(f" ⭐ Best!")
                else:
                    print()
            else:
                print()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model_with_padding.pt')
                print(f"  → New best model saved (normalized val_loss: {val_loss:.6f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model_with_padding.pt'))
        
        # Final evaluation with real metrics
        print("\n" + "="*80)
        print("FINAL EVALUATION ON VALIDATION SET")
        print("="*80)
        
        final_val_loss, final_real_metrics = self.validate(val_loader, compute_real_metrics=True)
        
        print(f"\nNormalized Metrics:")
        print(f"  Best validation loss: {best_val_loss:.6f}")
        print(f"  Final validation loss: {final_val_loss:.6f}")
        
        if final_real_metrics is not None:
            print(f"\nReal-Scale Metrics (actual position units):")
            print(f"  MAE (Mean Absolute Error):  {final_real_metrics['mae']:.6f}")
            print(f"  RMSE (Root Mean Squared Error): {final_real_metrics['rmse']:.6f}")
            print(f"\n  Per-dimension MAE:")
            print(f"    X-axis: {final_real_metrics['mae_x']:.6f}")
            print(f"    Y-axis: {final_real_metrics['mae_y']:.6f}")
            print(f"    Z-axis: {final_real_metrics['mae_z']:.6f}")
        
        print("="*80)


def prepare_data(csv_path, window_size=10, stride=1, test_size=0.2, batch_size=256, 
                 include_padding=True, padding_ratio=0.3):
    """
    Load and prepare data for training.
    
    Args:
        csv_path: Path to CSV file
        window_size: Number of timesteps in window
        stride: Stride for creating windows
        test_size: Fraction of data for validation
        batch_size: Batch size for DataLoader
        include_padding: Whether to include zero-padded samples
        padding_ratio: Ratio of padded samples (0.3 = 30%)
    
    Returns:
        train_loader, val_loader, scaler
    """
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Remove time column if present
    if 'time' in df.columns:
        df = df.drop('time', axis=1)
    
    print(f"Data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Split into train and validation before creating windows to avoid data leakage
    train_df, val_df = train_test_split(df, test_size=test_size, shuffle=False)
    
    # Normalize features (fit on training data only)
    scaler = StandardScaler()
    feature_cols = ['qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az', 
                    'wx', 'wy', 'wz', 'mpos', 'mvel', 'system_state', 
                    'x', 'y', 'z']
    
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    
    # Create datasets WITH zero-padding support
    print(f"\nCreating training dataset (include_padding={include_padding}, padding_ratio={padding_ratio})...")
    train_dataset = TimeSeriesDatasetWithPadding(
        train_df, 
        window_size=window_size, 
        stride=stride,
        include_padding=include_padding,
        padding_ratio=padding_ratio
    )
    
    print(f"Creating validation dataset (include_padding={include_padding})...")
    val_dataset = TimeSeriesDatasetWithPadding(
        val_df, 
        window_size=window_size, 
        stride=stride,
        include_padding=include_padding,
        padding_ratio=padding_ratio * 0.5  # Less padding in validation
    )
    
    print(f"\nTotal - Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # Create data loaders with optimized settings
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, scaler


def main():
    """Example usage."""
    # Hyperparameters
    WINDOW_SIZE = 10  # Number of timesteps to look back
    STRIDE = 1        # Stride for window creation
    BATCH_SIZE = 512  # Larger batch for better GPU utilization
    EPOCHS = 100
    LEARNING_RATE = 1e-3
    
    # Zero-padding training parameters
    INCLUDE_PADDING = True   # Include zero-padded samples in training
    PADDING_RATIO = 0.3      # 30% of training data will be zero-padded samples
    
    # Device selection
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    train_loader, val_loader, scaler = prepare_data(
        csv_path='organized_data_with_xyz.csv',
        window_size=WINDOW_SIZE,
        stride=STRIDE,
        batch_size=BATCH_SIZE,
        include_padding=INCLUDE_PADDING,
        padding_ratio=PADDING_RATIO
    )
    
    # Create model
    model = HighPerformanceMLP(
        input_features=16,
        window_size=WINDOW_SIZE,
        hidden_dims=[512, 256, 128, 64],
        dropout=0.15
    )
    
    print(f"\nModel Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer (pass scaler for real-scale metrics)
    trainer = MLPTrainer(
        model=model,
        device=device,
        learning_rate=LEARNING_RATE,
        weight_decay=1e-5,
        scaler=scaler  # Pass scaler for denormalization
    )
    
    # Train with real-scale metrics
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        patience=15,
        display_real_metrics=True,      # Show real-scale metrics
        real_metrics_interval=5         # Compute every 5 epochs
    )
    
    # Save final model and scaler
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'window_size': WINDOW_SIZE,
        'model_config': {
            'input_features': 16,
            'window_size': WINDOW_SIZE,
            'hidden_dims': [512, 256, 128, 64],
            'dropout': 0.15
        }
    }, 'mlp_position_predictor_with_padding.pt')
    
    print("\nModel and scaler saved to 'mlp_position_predictor_with_padding.pt'")
    print("\n" + "="*60)
    print("Training included zero-padded samples to match inference conditions!")
    print("The model should now perform better on initialization scenarios.")
    print("="*60)


if __name__ == '__main__':
    main()
