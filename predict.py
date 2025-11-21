"""
Inference script for the trained MLP position predictor.
Shows how to use the model for predictions with zero-padding support.
"""

import torch
import numpy as np
import pandas as pd
from mlp_predictor import HighPerformanceMLP


class PositionPredictor:
    """
    Wrapper class for making predictions with the trained model.
    Handles zero-padding for initialization when fewer than N steps are available.
    """
    def __init__(self, model_path='mlp_position_predictor.pt', device=None):
        """
        Load trained model and scaler.
        
        Args:
            model_path: Path to saved model checkpoint
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        self.scaler = checkpoint['scaler']
        self.window_size = checkpoint['window_size']
        config = checkpoint['model_config']
        
        # Initialize model
        self.model = HighPerformanceMLP(
            input_features=config['input_features'],
            window_size=config['window_size'],
            hidden_dims=config['hidden_dims'],
            dropout=config['dropout']
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Set device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded successfully on {device}")
        print(f"Window size: {self.window_size}")
    
    def predict(self, data, return_numpy=True):
        """
        Predict next position given historical data.
        
        Args:
            data: numpy array or list of shape (n_steps, 16) where n_steps <= window_size
                  Features: [qx,qy,qz,qw,ax,ay,az,wx,wy,wz,mpos,mvel,system_state,x,y,z]
                  If n_steps < window_size, will be zero-padded at the beginning
            return_numpy: If True, return numpy array; otherwise return torch tensor
        
        Returns:
            Predicted [x, y, z] position
        """
        # Convert to numpy if needed
        if isinstance(data, list):
            data = np.array(data, dtype=np.float32)
        elif isinstance(data, pd.DataFrame):
            data = data.values.astype(np.float32)
        
        # Ensure data has correct shape
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        
        n_steps, n_features = data.shape
        assert n_features == 16, f"Expected 16 features, got {n_features}"
        
        # Zero-pad if necessary (pad at the beginning for time-series)
        if n_steps < self.window_size:
            padding = np.zeros((self.window_size - n_steps, n_features), dtype=np.float32)
            data = np.vstack([padding, data])
        elif n_steps > self.window_size:
            # Take the most recent window_size steps
            data = data[-self.window_size:]
        
        # Normalize using the saved scaler
        data_normalized = self.scaler.transform(data)
        
        # Convert to tensor and add batch dimension
        data_tensor = torch.from_numpy(data_normalized).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            prediction = self.model(data_tensor)
        
        # Denormalize the prediction (only x, y, z)
        # The scaler was fitted on all 16 features, but we only need to inverse transform x, y, z
        prediction_cpu = prediction.cpu().numpy()
        
        # Create a dummy array with all features, then inverse transform
        dummy = np.zeros((1, 16), dtype=np.float32)
        dummy[0, 13:16] = prediction_cpu[0]  # x, y, z are at indices 13, 14, 15
        
        denormalized = self.scaler.inverse_transform(dummy)
        result = denormalized[0, 13:16]
        
        if return_numpy:
            return result
        else:
            return torch.from_numpy(result)
    
    def predict_batch(self, data_list):
        """
        Predict for multiple sequences at once.
        
        Args:
            data_list: List of numpy arrays, each of shape (n_steps, 16)
        
        Returns:
            numpy array of shape (batch_size, 3) with predicted positions
        """
        predictions = []
        for data in data_list:
            pred = self.predict(data, return_numpy=True)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_online(self, history_buffer, new_observation):
        """
        Online prediction: update history buffer with new observation and predict.
        
        Args:
            history_buffer: numpy array of shape (current_size, 16), can be empty
            new_observation: numpy array of shape (16,) - the new observation
        
        Returns:
            prediction: predicted [x, y, z]
            updated_buffer: updated history buffer (max length = window_size)
        """
        # Add new observation to buffer
        if len(history_buffer) == 0:
            updated_buffer = new_observation.reshape(1, -1)
        else:
            updated_buffer = np.vstack([history_buffer, new_observation.reshape(1, -1)])
        
        # Keep only the most recent window_size observations
        if len(updated_buffer) > self.window_size:
            updated_buffer = updated_buffer[-self.window_size:]
        
        # Make prediction
        prediction = self.predict(updated_buffer, return_numpy=True)
        
        return prediction, updated_buffer


def example_usage():
    """Example usage scenarios."""
    
    # Initialize predictor
    predictor = PositionPredictor('mlp_position_predictor.pt')
    
    print("\n" + "="*60)
    print("Example 1: Prediction with full window (10 steps)")
    print("="*60)
    
    # Simulate 10 steps of data
    full_window_data = np.random.randn(10, 16).astype(np.float32)
    prediction = predictor.predict(full_window_data)
    print(f"Input shape: {full_window_data.shape}")
    print(f"Predicted next position [x, y, z]: {prediction}")
    
    print("\n" + "="*60)
    print("Example 2: Prediction with partial data (3 steps) - Zero Padding")
    print("="*60)
    
    # Only 3 steps available (e.g., at initialization)
    partial_data = np.random.randn(3, 16).astype(np.float32)
    prediction = predictor.predict(partial_data)
    print(f"Input shape: {partial_data.shape}")
    print(f"Predicted next position [x, y, z]: {prediction}")
    print("Note: Automatically zero-padded to window size")
    
    print("\n" + "="*60)
    print("Example 3: Online prediction (streaming data)")
    print("="*60)
    
    # Start with empty buffer
    history_buffer = np.array([]).reshape(0, 16)
    
    # Simulate receiving data one step at a time
    for step in range(5):
        new_obs = np.random.randn(16).astype(np.float32)
        prediction, history_buffer = predictor.predict_online(history_buffer, new_obs)
        print(f"Step {step+1}: Buffer size = {len(history_buffer)}, Prediction = {prediction}")
    
    print("\n" + "="*60)
    print("Example 4: Batch prediction")
    print("="*60)
    
    # Multiple sequences of different lengths
    data_list = [
        np.random.randn(10, 16).astype(np.float32),  # Full window
        np.random.randn(5, 16).astype(np.float32),   # Partial
        np.random.randn(8, 16).astype(np.float32),   # Partial
    ]
    
    predictions = predictor.predict_batch(data_list)
    print(f"Batch predictions shape: {predictions.shape}")
    for i, pred in enumerate(predictions):
        print(f"  Sequence {i+1}: {pred}")
    
    print("\n" + "="*60)
    print("Example 5: Real data from CSV")
    print("="*60)
    
    try:
        # Load some real data
        df = pd.read_csv('organized_data_with_xyz.csv')
        feature_cols = ['qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az', 
                       'wx', 'wy', 'wz', 'mpos', 'mvel', 'system_state', 
                       'x', 'y', 'z']
        
        # Take first 10 rows
        real_data = df[feature_cols].iloc[:10].values
        prediction = predictor.predict(real_data)
        
        print(f"Input: First 10 rows from CSV")
        print(f"Actual next position: {df[['x', 'y', 'z']].iloc[10].values}")
        print(f"Predicted next position: {prediction}")
        
        # Calculate error
        actual = df[['x', 'y', 'z']].iloc[10].values
        error = np.abs(actual - prediction)
        print(f"Absolute error: {error}")
        print(f"Mean absolute error: {np.mean(error):.6f}")
        
    except Exception as e:
        print(f"Could not load real data: {e}")


if __name__ == '__main__':
    example_usage()
