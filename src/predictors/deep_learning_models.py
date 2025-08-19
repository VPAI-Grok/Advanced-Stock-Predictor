"""
Advanced Deep Learning Models for Financial Time Series Prediction

This module implements state-of-the-art deep learning architectures optimized for
financial time series data, including:
- Multi-layer Bidirectional LSTM with Attention
- Transformer Architecture with Self-Attention  
- Hybrid LSTM-Transformer Models
- CNN-LSTM with Feature Extraction
- Multi-Output Prediction (Direction, Magnitude, Volatility, Confidence)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import math
import os
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*50)
print("[ADVANCED] Deep Learning Device Configuration")
if torch.cuda.is_available():
    print(f"[OK] CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
    print("   To ensure optimal performance, please verify your NVIDIA drivers and CUDA toolkit version.")
else:
    print("[WARNING] CUDA not available. Using CPU. For faster training, ensure you have an NVIDIA GPU,")
    print("   the correct NVIDIA drivers, and a CUDA-enabled version of PyTorch installed.")
print(f"   Selected device: {device}")
print("="*50)

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer models"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for LSTM and Transformer models"""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and reshape
        Q = self.W_q(query).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        attention_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads and put through final linear layer
        attention_output = attention_output.transpose(1, 2).contiguous().reshape(
            batch_size, -1, self.d_model
        )
        
        output = self.W_o(attention_output)
        
        # Residual connection and layer norm
        output = self.layer_norm(output + query)
        
        return output, attention_weights

class AdvancedLSTM(nn.Module):
    """Multi-layer Bidirectional LSTM with Attention Mechanism"""
    
    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 3, 
                 num_heads: int = 8, dropout: float = 0.3, sequence_length: int = 60):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = MultiHeadAttention(hidden_size * 2, num_heads, dropout)
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Multi-output heads
        self.direction_head = nn.Linear(hidden_size // 2, 3)  # Up, Down, Sideways
        self.magnitude_head = nn.Linear(hidden_size // 2, 1)  # Return magnitude
        self.volatility_head = nn.Linear(hidden_size // 2, 1)  # Volatility prediction
        self.confidence_head = nn.Linear(hidden_size // 2, 1)  # Prediction confidence
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(hidden_size * 2)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        
        # Project input features
        x = self.input_projection(x)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Apply batch normalization (reshape for batch norm)
        lstm_out_reshaped = lstm_out.contiguous().view(-1, lstm_out.size(-1))
        lstm_out_norm = self.batch_norm(lstm_out_reshaped)
        lstm_out = lstm_out_norm.contiguous().view(batch_size, seq_len, -1)
        
        # Self-attention
        attended_out, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling over sequence dimension
        pooled_features = torch.mean(attended_out, dim=1)
        
        # Feature extraction
        features = self.feature_extractor(pooled_features)
        
        # Multi-output predictions
        direction = self.direction_head(features)
        magnitude = self.magnitude_head(features)
        volatility = F.softplus(self.volatility_head(features))  # Ensure positive
        confidence = torch.sigmoid(self.confidence_head(features))
        
        return {
            'direction': direction,
            'magnitude': magnitude,
            'volatility': volatility,
            'confidence': confidence,
            'attention_weights': attention_weights,
            'features': features
        }

class TransformerEncoder(nn.Module):
    """Transformer Encoder Layer with Financial Time Series Optimization"""
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, attention_weights = self.attention(x, x, x, mask)
        x = self.layer_norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.layer_norm2(x + self.dropout(ff_output))
        
        return x, attention_weights

class FinancialTransformer(nn.Module):
    """Transformer Architecture Optimized for Financial Time Series"""
    
    def __init__(self, input_size: int, d_model: int = 256, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 1024, dropout: float = 0.1,
                 sequence_length: int = 60):
        super().__init__()
        
        self.d_model = d_model
        self.sequence_length = sequence_length
        
        # Input embedding and positional encoding
        self.input_embedding = nn.Linear(input_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, sequence_length)
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoder(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Global context aggregation
        self.global_context = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)
        
        # Feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Multi-output heads
        self.direction_head = nn.Linear(d_model // 4, 3)
        self.magnitude_head = nn.Linear(d_model // 4, 1)
        self.volatility_head = nn.Linear(d_model // 4, 1)
        self.confidence_head = nn.Linear(d_model // 4, 1)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()
        
        # Input embedding
        x = self.input_embedding(x) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = x.permute(1, 0, 2)  # (seq_len, batch_size, d_model)
        x = self.positional_encoding(x)
        x = x.permute(1, 0, 2)  # (batch_size, seq_len, d_model)
        
        x = self.dropout(x)
        
        # Pass through encoder layers
        attention_weights_list = []
        for encoder_layer in self.encoder_layers:
            x, attention_weights = encoder_layer(x, mask)
            attention_weights_list.append(attention_weights)
        
        # Global context aggregation
        global_context, _ = self.global_context(x, x, x)
        
        # Combine local and global features
        combined_features = x + global_context
        
        # Global average pooling
        pooled_features = torch.mean(combined_features, dim=1)
        
        # Feature extraction
        features = self.feature_extractor(pooled_features)
        
        # Multi-output predictions
        direction = self.direction_head(features)
        magnitude = self.magnitude_head(features)
        volatility = F.softplus(self.volatility_head(features))
        confidence = torch.sigmoid(self.confidence_head(features))
        
        return {
            'direction': direction,
            'magnitude': magnitude,
            'volatility': volatility,
            'confidence': confidence,
            'attention_weights': attention_weights_list[-1],  # Last layer attention
            'features': features
        }

class CNNFeatureExtractor(nn.Module):
    """CNN Feature Extractor for temporal patterns in financial data"""
    
    def __init__(self, input_size: int, num_filters: int = 64, kernel_sizes: List[int] = [3, 5, 7]):
        super().__init__()
        
        self.conv_layers = nn.ModuleList()
        for kernel_size in kernel_sizes:
            conv_layer = nn.Sequential(
                nn.Conv1d(input_size, num_filters, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.2)
            )
            self.conv_layers.append(conv_layer)
        
        self.output_size = num_filters * len(kernel_sizes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        x = x.transpose(1, 2)  # (batch_size, input_size, seq_len)
        
        conv_outputs = [conv(x) for conv in self.conv_layers]
        
        # Global max pooling over the sequence length dimension
        pooled_outputs = [F.adaptive_max_pool1d(out, 1).squeeze(-1) for out in conv_outputs]
        
        # Concatenate all conv outputs
        combined_features = torch.cat(pooled_outputs, dim=1)
        return combined_features

class CNNLSTM(nn.Module):
    """CNN-LSTM Hybrid Model for Feature Extraction + Sequential Modeling"""
    
    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 2,
                 num_filters: int = 64, kernel_sizes: List[int] = [3, 5, 7],
                 dropout: float = 0.3, sequence_length: int = 60):
        super().__init__()
        
        self.sequence_length = sequence_length
        
        # CNN feature extractor
        self.cnn_extractor = CNNFeatureExtractor(input_size, num_filters, kernel_sizes)
        
        # Project CNN features to LSTM input size
        cnn_output_size = self.cnn_extractor.output_size
        self.cnn_projection = nn.Linear(cnn_output_size, hidden_size)
        
        # LSTM for sequential modeling
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention for important timesteps
        self.attention = MultiHeadAttention(hidden_size * 2, 8, dropout)
        
        # Feature combination
        self.feature_combiner = nn.Sequential(
            nn.Linear(hidden_size * 2 + cnn_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Multi-output heads
        self.direction_head = nn.Linear(hidden_size // 2, 3)
        self.magnitude_head = nn.Linear(hidden_size // 2, 1)
        self.volatility_head = nn.Linear(hidden_size // 2, 1)
        self.confidence_head = nn.Linear(hidden_size // 2, 1)
        
    def forward(self, x):
        batch_size, seq_len, input_size = x.size()

        # Extract CNN features
        cnn_features = self.cnn_extractor(x)

        # Project CNN features for LSTM
        # Reshape cnn_features to be (batch_size, 1, cnn_output_size) to be fed to the projection layer
        # Then expand it to (batch_size, seq_len, hidden_size) to be used as input for the LSTM
        projected_cnn_features = self.cnn_projection(cnn_features).unsqueeze(1).expand(-1, seq_len, -1)

        # LSTM forward pass
        lstm_out, _ = self.lstm(projected_cnn_features)

        # Apply attention
        attended_out, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # Global average pooling for LSTM features
        lstm_pooled = torch.mean(attended_out, dim=1)

        # Combine LSTM and CNN features
        combined_features = torch.cat([lstm_pooled, cnn_features], dim=1)
        features = self.feature_combiner(combined_features)
        
        # Multi-output predictions
        direction = self.direction_head(features)
        magnitude = self.magnitude_head(features)
        volatility = F.softplus(self.volatility_head(features))
        confidence = torch.sigmoid(self.confidence_head(features))
        
        return {
            'direction': direction,
            'magnitude': magnitude,
            'volatility': volatility,
            'confidence': confidence,
            'attention_weights': attention_weights,
            'features': features
        }

class HybridLSTMTransformer(nn.Module):
    """Hybrid model combining LSTM and Transformer architectures"""
    
    def __init__(self, input_size: int, hidden_size: int = 256, d_model: int = 256,
                 num_heads: int = 8, num_transformer_layers: int = 3,
                 lstm_layers: int = 2, dropout: float = 0.3, sequence_length: int = 60):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # LSTM branch
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, lstm_layers,
            batch_first=True, dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Transformer branch
        self.transformer_projection = nn.Linear(input_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, sequence_length)
        
        self.transformer_layers = nn.ModuleList([
            TransformerEncoder(d_model, num_heads, d_model * 4, dropout)
            for _ in range(num_transformer_layers)
        ])
        
        # Cross-attention between LSTM and Transformer
        self.cross_attention = MultiHeadAttention(hidden_size * 2, num_heads, dropout)
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_size * 2 + d_model, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Multi-output heads
        self.direction_head = nn.Linear(hidden_size // 2, 3)
        self.magnitude_head = nn.Linear(hidden_size // 2, 1)
        self.volatility_head = nn.Linear(hidden_size // 2, 1)
        self.confidence_head = nn.Linear(hidden_size // 2, 1)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        
        # LSTM branch
        lstm_input = self.input_projection(x)
        lstm_out, _ = self.lstm(lstm_input)
        
        # Transformer branch
        transformer_input = self.transformer_projection(x) * math.sqrt(self.d_model)
        transformer_input = transformer_input.permute(1, 0, 2)
        transformer_input = self.positional_encoding(transformer_input)
        transformer_input = transformer_input.permute(1, 0, 2)
        
        transformer_out = transformer_input
        for transformer_layer in self.transformer_layers:
            transformer_out, _ = transformer_layer(transformer_out)
        
        # Cross-attention between branches
        lstm_attended, attention_weights = self.cross_attention(
            lstm_out, transformer_out, transformer_out
        )
        
        # Global pooling
        lstm_pooled = torch.mean(lstm_attended, dim=1)
        transformer_pooled = torch.mean(transformer_out, dim=1)
        
        # Feature fusion
        combined_features = torch.cat([lstm_pooled, transformer_pooled], dim=1)
        features = self.feature_fusion(combined_features)
        
        # Multi-output predictions
        direction = self.direction_head(features)
        magnitude = self.magnitude_head(features)
        volatility = F.softplus(self.volatility_head(features))
        confidence = torch.sigmoid(self.confidence_head(features))
        
        return {
            'direction': direction,
            'magnitude': magnitude,
            'volatility': volatility,
            'confidence': confidence,
            'attention_weights': attention_weights,
            'features': features
        }

class FinancialLossFunction(nn.Module):
    """Custom loss function optimized for financial predictions"""
    
    def __init__(self, direction_weight: float = 0.4, magnitude_weight: float = 0.3,
                 volatility_weight: float = 0.2, confidence_weight: float = 0.1,
                 sharpe_penalty: float = 0.1):
        super().__init__()
        self.direction_weight = direction_weight
        self.magnitude_weight = magnitude_weight
        self.volatility_weight = volatility_weight
        self.confidence_weight = confidence_weight
        self.sharpe_penalty = sharpe_penalty
        
        self.direction_loss = nn.CrossEntropyLoss()
        self.magnitude_loss = nn.MSELoss()
        self.volatility_loss = nn.MSELoss()
        
    def forward(self, predictions: Dict, targets: Dict):
        """
        Calculate multi-objective loss for financial predictions
        
        Args:
            predictions: Dict with 'direction', 'magnitude', 'volatility', 'confidence'
            targets: Dict with corresponding target values
        """
        total_loss = 0.0
        
        # Direction loss (classification)
        if 'direction' in predictions and 'direction' in targets:
            dir_loss = self.direction_loss(predictions['direction'], targets['direction'])
            total_loss += self.direction_weight * dir_loss
        
        # Magnitude loss (regression)
        if 'magnitude' in predictions and 'magnitude' in targets:
            mag_loss = self.magnitude_loss(predictions['magnitude'], targets['magnitude'])
            total_loss += self.magnitude_weight * mag_loss
        
        # Volatility loss (regression)
        if 'volatility' in predictions and 'volatility' in targets:
            vol_loss = self.volatility_loss(predictions['volatility'], targets['volatility'])
            total_loss += self.volatility_weight * vol_loss
        
        # Confidence loss (encourage calibrated predictions)
        if 'confidence' in predictions and 'magnitude' in targets:
            # Confidence should correlate with prediction accuracy
            accuracy = 1.0 - torch.abs(predictions['magnitude'] - targets['magnitude'])
            conf_loss = F.mse_loss(predictions['confidence'].squeeze(), accuracy.squeeze())
            total_loss += self.confidence_weight * conf_loss
        
        # Sharpe ratio penalty (encourage risk-adjusted returns)
        if 'magnitude' in predictions and 'volatility' in predictions:
            predicted_sharpe = predictions['magnitude'] / (predictions['volatility'] + 1e-8)
            sharpe_loss = -torch.mean(predicted_sharpe)  # Negative because we want to maximize
            total_loss += self.sharpe_penalty * sharpe_loss
        
        return total_loss

class DeepLearningModelFactory:
    """Factory class for creating and managing deep learning models"""
    
    @staticmethod
    def create_model(model_type: str, input_size: int, **kwargs) -> nn.Module:
        """Create a deep learning model of specified type"""
        
        models = {
            'lstm': AdvancedLSTM,
            'transformer': FinancialTransformer,
            'cnn_lstm': CNNLSTM,
            'hybrid': HybridLSTMTransformer
        }
        
        if model_type not in models:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")
        
        model_class = models[model_type]
        return model_class(input_size, **kwargs)
    
    @staticmethod
    def get_model_config(model_type: str) -> Dict:
        """Get default configuration for each model type"""
        
        configs = {
            'lstm': {
                'hidden_size': 256,
                'num_layers': 3,
                'num_heads': 8,
                'dropout': 0.3,
                'sequence_length': 60
            },
            'transformer': {
                'd_model': 256,
                'num_heads': 8,
                'num_layers': 6,
                'd_ff': 1024,
                'dropout': 0.1,
                'sequence_length': 60
            },
            'cnn_lstm': {
                'hidden_size': 256,
                'num_layers': 2,
                'num_filters': 64,
                'kernel_sizes': [3, 5, 7],
                'dropout': 0.3,
                'sequence_length': 60
            },
            'hybrid': {
                'hidden_size': 256,
                'd_model': 256,
                'num_heads': 8,
                'num_transformer_layers': 3,
                'lstm_layers': 2,
                'dropout': 0.3,
                'sequence_length': 60
            }
        }
        
        return configs.get(model_type, {})

class DeepLearningPredictor:
    """
    Comprehensive deep learning predictor for financial time series
    Manages training, validation, and inference for all deep learning models
    """
    
    def __init__(self, sequence_length: int = 60, prediction_horizon: int = 1):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.models = {}
        self.scalers = {}
        self.model_configs = {}
        self.training_history = {}
        self.device = device
        
        # Performance tracking
        self.model_performance = {}
        self.ensemble_weights = {}
        
    def prepare_sequences(self, data: pd.DataFrame, features: List[str], 
                         target_col: str = 'target_return') -> Tuple[np.ndarray, Dict]:
        """
        Prepare sequential data for deep learning models
        
        Args:
            data: DataFrame with time series data
            features: List of feature column names
            target_col: Target column name
            
        Returns:
            X: Input sequences (samples, sequence_length, features)
            targets: Dictionary of target arrays
        """
        # Sort by date to ensure temporal order
        if 'date' in data.columns and pd.api.types.is_datetime64_any_dtype(data['date']):
            data = data.sort_values('date')
        
        # Extract feature arrays
        feature_data = data[features].values
        
        # Validate inputs
        if data is None or data.empty:
            print("   [ERROR] Error: Data is None or empty")
            return np.array([]), {}
        
        # Additional validation for DataFrame type
        if not isinstance(data, pd.DataFrame):
            print(f"   [ERROR] Error: Expected DataFrame, got {type(data)}")
            return np.array([]), {}
            
        if target_col not in data.columns:
            print(f"   [ERROR] Error: Target column '{target_col}' not found in data columns: {list(data.columns)}")
            return np.array([]), {}
            
        if not features or len(features) == 0:
            print("   [ERROR] Error: No features provided")
            return np.array([]), {}
            
        # Check if features exist in data
        missing_features = [f for f in features if f not in data.columns]
        if missing_features:
            print(f"   [ERROR] Error: Missing features: {missing_features}")
            print(f"   Available columns: {list(data.columns)}")
            return np.array([]), {}
        
        # Validate feature data is not all NaN
        feature_data_df = data[features]
        if feature_data_df.isna().all().all():
            print("   [ERROR] Error: All feature data is NaN")
            return np.array([]), {}
        
        # Check minimum data length
        if len(data) < self.sequence_length + self.prediction_horizon:
            print(f"   [ERROR] Error: Insufficient data length {len(data)}, need at least {self.sequence_length + self.prediction_horizon}")
            return np.array([]), {}
        
        # Create sequences
        X, targets_dict = [], {'magnitude': [], 'direction': [], 'volatility': []}
        
        try:
            for i in range(self.sequence_length, len(feature_data) - self.prediction_horizon + 1):
                # Input sequence
                X.append(feature_data[i-self.sequence_length:i])
                
                # Future returns for magnitude prediction
                future_return = data[target_col].iloc[i + self.prediction_horizon - 1]
                
                # Handle NaN values
                if pd.isna(future_return):
                    continue
                    
                targets_dict['magnitude'].append(future_return)
                
                # Direction classification (0: down, 1: sideways, 2: up)
                if future_return < -0.01:
                    direction = 0
                elif future_return > 0.01:
                    direction = 2
                else:
                    direction = 1
                targets_dict['direction'].append(direction)
                
                # Volatility (rolling standard deviation)
                lookback_window = min(20, i)
                vol = data[target_col].iloc[i-lookback_window:i].std()
                targets_dict['volatility'].append(vol if not np.isnan(vol) else 0.02)
            
            # Convert to numpy arrays
            X = np.array(X) if X else np.array([])
            for key in targets_dict:
                targets_dict[key] = np.array(targets_dict[key])
            
            return X, targets_dict
            
        except Exception as e:
            print(f"   [ERROR] Error creating sequences: {e}")
            return np.array([]), {}
        
    
    def train_model(self, model_type: str, X_train: np.ndarray, targets_train: Dict,
                   X_val: np.ndarray, targets_val: Dict, epochs: int = 100,
                   batch_size: int = 32, learning_rate: float = 0.001,
                   early_stopping_patience: int = 15, **model_kwargs) -> Dict:
        """
        Train a specific deep learning model
        
        Args:
            model_type: Type of model to train ('lstm', 'transformer', 'cnn_lstm', 'hybrid')
            X_train, X_val: Training and validation sequences
            targets_train, targets_val: Training and validation targets
            epochs: Maximum number of training epochs
            batch_size: Training batch size
            learning_rate: Initial learning rate
            early_stopping_patience: Patience for early stopping
            **model_kwargs: Additional model parameters
            
        Returns:
            Dictionary with training results
        """
        print(f"\n[ADVANCED] Training {model_type.upper()} model...")
        
        try:
            # Validate input data
            if len(X_train) == 0 or len(X_val) == 0:
                raise ValueError("Empty training or validation data")
            
            if X_train.shape[0] < batch_size:
                batch_size = max(1, X_train.shape[0] // 2)
                print(f"   [WARNING]  Adjusted batch size to {batch_size} due to small dataset")
            
            # Ensure all data is properly shaped and contains no NaN/inf
            X_train = np.nan_to_num(X_train.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
            X_val = np.nan_to_num(X_val.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
            
            for key in targets_train:
                if key == 'direction':
                    targets_train[key] = targets_train[key].astype(np.int64)
                    targets_val[key] = targets_val[key].astype(np.int64)
                else:
                    targets_train[key] = np.nan_to_num(targets_train[key].astype(np.float32), 
                                                      nan=0.0, posinf=1e6, neginf=-1e6)
                    targets_val[key] = np.nan_to_num(targets_val[key].astype(np.float32),
                                                    nan=0.0, posinf=1e6, neginf=-1e6)
                    
        except Exception as e:
            print(f"   [ERROR] Error in data validation: {e}")
            return {'direction_accuracy': 0.0, 'magnitude_mse': 1.0, 'volatility_mse': 1.0, 'best_val_loss': float('inf')}
        
        try:
            # Get default config and update with kwargs
            config = DeepLearningModelFactory.get_model_config(model_type)
            config.update(model_kwargs)
            config['sequence_length'] = self.sequence_length
            
            # Create model
            input_size = X_train.shape[-1]
            model = DeepLearningModelFactory.create_model(model_type, input_size, **config)
            model = model.to(self.device)
            print(f"   Model {model_type} successfully moved to {next(model.parameters()).device}")
            
            # Check if model moved to device successfully
            test_input = torch.randn(1, X_train.shape[1], input_size).to(self.device)
            _ = model(test_input)  # Test forward pass
            
        except Exception as e:
            print(f"   [ERROR] Error creating model: {e}")
            return {'direction_accuracy': 0.0, 'magnitude_mse': 1.0, 'volatility_mse': 1.0, 'best_val_loss': float('inf')}
        
        # Store model config
        self.model_configs[model_type] = config
        
        # Loss function and optimizer
        criterion = FinancialLossFunction()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        # Create scheduler - verbose parameter removed for compatibility
        try:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10, verbose=True
            )
        except TypeError:
            # Fallback for newer PyTorch versions that don't support verbose
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10
            )
        
        try:
            # Convert to tensors with error handling
            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            
            targets_train_tensor = {}
            targets_val_tensor = {}
            
            for k, v in targets_train.items():
                try:
                    if k == 'direction':
                        targets_train_tensor[k] = torch.LongTensor(v).to(self.device)
                        targets_val_tensor[k] = torch.LongTensor(targets_val[k]).to(self.device)
                    else:
                        targets_train_tensor[k] = torch.FloatTensor(v).to(self.device)
                        targets_val_tensor[k] = torch.FloatTensor(targets_val[k]).to(self.device)
                except Exception as e:
                    print(f"   [WARNING]  Error converting target '{k}' to tensor: {e}")
                    continue
                    
        except Exception as e:
            print(f"   [ERROR] Error converting to tensors: {e}")
            return {'direction_accuracy': 0.0, 'magnitude_mse': 1.0, 'volatility_mse': 1.0, 'best_val_loss': float('inf')}
        
        try:
            # Create data loaders with error handling
            if not targets_train_tensor:
                raise ValueError("No valid target tensors created")
                
            train_dataset = TensorDataset(X_train_tensor, *targets_train_tensor.values())
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                    drop_last=True, pin_memory=False)
            
        except Exception as e:
            print(f"   [ERROR] Error creating data loader: {e}")
            return {'direction_accuracy': 0.0, 'magnitude_mse': 1.0, 'volatility_mse': 1.0, 'best_val_loss': float('inf')}
        
        # Initialize tracking variables
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0

        try:
            for epoch in range(epochs):
                try:
                    # Training phase
                    model.train()
                    train_loss = 0.0
                    
                    for batch_idx, batch in enumerate(train_loader):
                        try:
                            X_batch = batch[0]
                            
                            # Create targets batch with proper error handling
                            targets_batch = {}
                            if len(batch) >= 4:  # Ensure we have all target components
                                targets_batch['direction'] = batch[1]
                                targets_batch['magnitude'] = batch[2].unsqueeze(1) if batch[2].dim() == 1 else batch[2]
                                targets_batch['volatility'] = batch[3].unsqueeze(1) if batch[3].dim() == 1 else batch[3]
                            else:
                                print(f"   [WARNING]  Incomplete batch at index {batch_idx}, skipping")
                                continue
                            
                            optimizer.zero_grad()
                            predictions = model(X_batch)
                            
                            # Ensure predictions have correct shape - handle tensor dimension consistency
                            if 'magnitude' in predictions:
                                if predictions['magnitude'].dim() == 1:
                                    predictions['magnitude'] = predictions['magnitude'].unsqueeze(1)
                                elif predictions['magnitude'].dim() > 2:
                                    predictions['magnitude'] = predictions['magnitude'].squeeze()
                                    if predictions['magnitude'].dim() == 1:
                                        predictions['magnitude'] = predictions['magnitude'].unsqueeze(1)
                            
                            if 'volatility' in predictions:
                                if predictions['volatility'].dim() == 1:
                                    predictions['volatility'] = predictions['volatility'].unsqueeze(1)
                                elif predictions['volatility'].dim() > 2:
                                    predictions['volatility'] = predictions['volatility'].squeeze()
                                    if predictions['volatility'].dim() == 1:
                                        predictions['volatility'] = predictions['volatility'].unsqueeze(1)
                            
                            loss = criterion(predictions, targets_batch)
                            
                            if torch.isnan(loss) or torch.isinf(loss):
                                print(f"   [WARNING]  Invalid loss detected at batch {batch_idx}, skipping")
                                continue
                                
                            loss.backward()
                            
                            # Gradient clipping
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            
                            optimizer.step()
                            train_loss += loss.item()
                            
                        except Exception as e:
                            print(f"   [WARNING]  Error in training batch {batch_idx}: {e}")
                            continue
                    
                    if len(train_loader) > 0:
                        train_loss /= len(train_loader)
                    else:
                        train_loss = float('inf')
                    
                    # Validation phase
                    model.eval()
                    val_loss = float('inf')
                    
                    try:
                        with torch.no_grad():
                            val_predictions = model(X_val_tensor)
                            
                            # Ensure validation targets have correct shape
                            val_targets = {}
                            if 'direction' in targets_val_tensor:
                                val_targets['direction'] = targets_val_tensor['direction']
                            if 'magnitude' in targets_val_tensor:
                                val_targets['magnitude'] = targets_val_tensor['magnitude'].unsqueeze(1) \
                                    if targets_val_tensor['magnitude'].dim() == 1 else targets_val_tensor['magnitude']
                            if 'volatility' in targets_val_tensor:
                                val_targets['volatility'] = targets_val_tensor['volatility'].unsqueeze(1) \
                                    if targets_val_tensor['volatility'].dim() == 1 else targets_val_tensor['volatility']
                            
                            # Ensure validation predictions have correct shape - handle tensor dimension consistency
                            if 'magnitude' in val_predictions:
                                if val_predictions['magnitude'].dim() == 1:
                                    val_predictions['magnitude'] = val_predictions['magnitude'].unsqueeze(1)
                                elif val_predictions['magnitude'].dim() > 2:
                                    val_predictions['magnitude'] = val_predictions['magnitude'].squeeze()
                                    if val_predictions['magnitude'].dim() == 1:
                                        val_predictions['magnitude'] = val_predictions['magnitude'].unsqueeze(1)
                            
                            if 'volatility' in val_predictions:
                                if val_predictions['volatility'].dim() == 1:
                                    val_predictions['volatility'] = val_predictions['volatility'].unsqueeze(1)
                                elif val_predictions['volatility'].dim() > 2:
                                    val_predictions['volatility'] = val_predictions['volatility'].squeeze()
                                    if val_predictions['volatility'].dim() == 1:
                                        val_predictions['volatility'] = val_predictions['volatility'].unsqueeze(1)
                            
                            val_loss = criterion(val_predictions, val_targets).item()
                            
                            if np.isnan(val_loss) or np.isinf(val_loss):
                                val_loss = float('inf')
                                
                    except Exception as e:
                        print(f"   [WARNING]  Error in validation: {e}")
                        val_loss = float('inf')
                    
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    
                    # Learning rate scheduling
                    scheduler.step(val_loss)
                    
                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                        # Save best model
                        try:
                            # Create a relative path to the project root
                            save_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'models')
                            os.makedirs(save_dir, exist_ok=True)
                            
                            model_path = os.path.join(save_dir, f'best_{model_type}_model.pth')
                            
                            torch.save({
                                'model_state_dict': model.state_dict(),
                                'config': config,
                                'val_loss': val_loss,
                                'input_size': input_size  # Store input size for loading
                            }, model_path)
                        except Exception as e:
                            print(f"   [WARNING]  Error saving model: {e}")
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            print(f"   Early stopping at epoch {epoch}")
                            break
                    
                    if epoch % 10 == 0:
                        print(f"   Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                        
                except Exception as e:
                    print(f"   [WARNING]  Error in epoch {epoch}: {e}")
                    continue
                    
        except Exception as e:
            print(f"   [ERROR] Error in training loop: {e}")
            return {'direction_accuracy': 0.0, 'magnitude_mse': 1.0, 'volatility_mse': 1.0, 'best_val_loss': float('inf')}
        
        # Load best model
        try:
            save_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'models')
            model_path = os.path.join(save_dir, f'best_{model_type}_model.pth')
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
        except Exception as e:
            print(f"   [WARNING]  Could not load best model, using current model: {e}")
        
        # Store model
        self.models[model_type] = model
        
        # Calculate final metrics
        model.eval()
        with torch.no_grad():
            final_predictions = model(X_val_tensor)
            
            # Direction accuracy
            direction_pred = torch.argmax(final_predictions['direction'], dim=1)
            direction_acc = (direction_pred == targets_val_tensor['direction']).float().mean().item()
            
            # Magnitude MSE
            magnitude_mse = F.mse_loss(
                final_predictions['magnitude'], 
                targets_val_tensor['magnitude'].unsqueeze(1)
            ).item()
            
            # Volatility MSE
            volatility_mse = F.mse_loss(
                final_predictions['volatility'],
                targets_val_tensor['volatility'].unsqueeze(1)
            ).item()
        
        # Store performance metrics
        self.model_performance[model_type] = {
            'direction_accuracy': direction_acc,
            'magnitude_mse': magnitude_mse,
            'volatility_mse': volatility_mse,
            'best_val_loss': best_val_loss
        }
        
        # Store training history
        self.training_history[model_type] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'epochs_trained': len(train_losses)
        }
        
        print(f"[OK] {model_type.upper()} training completed!")
        print(f"   Direction Accuracy: {direction_acc:.4f}")
        print(f"   Magnitude MSE: {magnitude_mse:.6f}")
        print(f"   Volatility MSE: {volatility_mse:.6f}")
        
        return self.model_performance[model_type]
    
    def train_ensemble(self, X_train: np.ndarray, targets_train: Dict,
                      X_val: np.ndarray, targets_val: Dict,
                      model_types: List[str] = ['lstm', 'transformer', 'cnn_lstm', 'hybrid'],
                      **training_kwargs) -> Dict:
        """
        Train ensemble of deep learning models
        
        Args:
            X_train, X_val: Training and validation sequences
            targets_train, targets_val: Training and validation targets
            model_types: List of model types to train
            **training_kwargs: Arguments passed to train_model
            
        Returns:
            Dictionary with ensemble performance metrics
        """
        print(f"\n🎯 Training Deep Learning Ensemble: {model_types}")
        
        ensemble_performance = {}
        
        for model_type in model_types:
            try:
                performance = self.train_model(
                    model_type, X_train, targets_train, X_val, targets_val, 
                    **training_kwargs
                )
                ensemble_performance[model_type] = performance
            except Exception as e:
                print(f"[ERROR] Error training {model_type}: {str(e)}")
                continue
        
        # Calculate ensemble weights based on performance
        self._calculate_ensemble_weights()
        
        print(f"\n[CHART] Ensemble Training Summary:")
        for model_type, perf in ensemble_performance.items():
            print(f"   {model_type.upper()}: Acc={perf['direction_accuracy']:.4f}, "
                  f"MSE={perf['magnitude_mse']:.6f}")
        
        return ensemble_performance
    
    def _calculate_ensemble_weights(self):
        """Calculate optimal ensemble weights based on model performance"""
        if not self.model_performance:
            return
        
        # Use inverse of validation loss as weights
        weights = {}
        total_inverse_loss = 0
        
        for model_type, perf in self.model_performance.items():
            inverse_loss = 1.0 / (perf['best_val_loss'] + 1e-8)
            weights[model_type] = inverse_loss
            total_inverse_loss += inverse_loss
        
        # Normalize weights
        for model_type in weights:
            weights[model_type] /= total_inverse_loss
        
        self.ensemble_weights = weights
        
        print(f"\n⚖️  Ensemble Weights:")
        for model_type, weight in weights.items():
            print(f"   {model_type.upper()}: {weight:.4f}")
    
    def predict(self, X: np.ndarray, use_ensemble: bool = True, 
                model_type: str = None) -> Dict:
        """
        Make predictions using trained models
        
        Args:
            X: Input sequences
            use_ensemble: Whether to use ensemble prediction
            model_type: Specific model to use (if not ensemble)
            
        Returns:
            Dictionary with predictions
        """
        if not self.models:
            raise ValueError("No trained models available")
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        if use_ensemble and len(self.models) > 1:
            # Ensemble prediction
            ensemble_predictions = {
                'direction': torch.zeros(X.shape[0], 3).to(self.device),
                'magnitude': torch.zeros(X.shape[0], 1).to(self.device),
                'volatility': torch.zeros(X.shape[0], 1).to(self.device),
                'confidence': torch.zeros(X.shape[0], 1).to(self.device)
            }
            
            for model_name, model in self.models.items():
                model.eval()
                with torch.no_grad():
                    pred = model(X_tensor)
                    weight = self.ensemble_weights.get(model_name, 1.0 / len(self.models))
                    
                    ensemble_predictions['direction'] += weight * F.softmax(pred['direction'], dim=1)
                    ensemble_predictions['magnitude'] += weight * pred['magnitude']
                    ensemble_predictions['volatility'] += weight * pred['volatility']
                    ensemble_predictions['confidence'] += weight * pred['confidence']
            
            # Convert to numpy
            predictions = {}
            for key, tensor in ensemble_predictions.items():
                if key == 'direction':
                    predictions[key] = torch.argmax(tensor, dim=1).cpu().numpy()
                    predictions[key + '_probs'] = tensor.cpu().numpy()
                else:
                    predictions[key] = tensor.cpu().numpy().flatten()
            
            return predictions
        
        else:
            # Single model prediction
            model_name = model_type or list(self.models.keys())[0]
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            
            model = self.models[model_name]
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor)
                
                predictions = {}
                predictions['direction'] = torch.argmax(pred['direction'], dim=1).cpu().numpy()
                predictions['direction_probs'] = F.softmax(pred['direction'], dim=1).cpu().numpy()
                predictions['magnitude'] = pred['magnitude'].cpu().numpy().flatten()
                predictions['volatility'] = pred['volatility'].cpu().numpy().flatten()
                predictions['confidence'] = pred['confidence'].cpu().numpy().flatten()
                
                return predictions
    
    def save_models(self, save_dir: str = '/mnt/c/Users/vatsa/AdvancedStockPredictor/data/models'):
        """Save all trained models and metadata"""
        import pickle
        import os
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Save individual models (already saved during training)
        
        # Save ensemble metadata
        metadata = {
            'model_configs': self.model_configs,
            'model_performance': self.model_performance,
            'ensemble_weights': self.ensemble_weights,
            'training_history': self.training_history,
            'sequence_length': self.sequence_length,
            'prediction_horizon': self.prediction_horizon
        }
        
        with open(f'{save_dir}/deep_learning_ensemble_metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"💾 Models and metadata saved to {save_dir}")
    
    def load_models(self, save_dir: str = None):
        """Load trained models and metadata"""
        import pickle
        import os
        
        if save_dir is None:
            save_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'models')
        
        # Load metadata
        metadata_path = f'{save_dir}/deep_learning_ensemble_metadata.pkl'
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            self.model_configs = metadata['model_configs']
            self.model_performance = metadata['model_performance']
            self.ensemble_weights = metadata['ensemble_weights']
            self.training_history = metadata['training_history']
            self.sequence_length = metadata['sequence_length']
            self.prediction_horizon = metadata['prediction_horizon']
        
        # Load individual models
        for model_type in self.model_configs.keys():
            model_path = f'{save_dir}/best_{model_type}_model.pth'
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                
                # Recreate model
                input_size = None  # Will be set when first used
                # We'll need to store input_size in metadata for proper loading
                if 'input_size' in checkpoint:
                    input_size = checkpoint['input_size']
                    model = DeepLearningModelFactory.create_model(
                        model_type, input_size, **checkpoint['config']
                    )
                    model.load_state_dict(checkpoint['model_state_dict'])
                    model = model.to(self.device)
                    model.eval()
                    
                    self.models[model_type] = model
        
        print(f"📂 Loaded {len(self.models)} deep learning models from {save_dir}")
        return len(self.models) > 0

class FinancialTimeSeriesOptimizer:
    """
    Optimizer for financial time series features including:
    - Adaptive sequence length optimization
    - Multi-timeframe feature engineering
    - Volatility regime detection
    - Financial factor integration
    """
    
    def __init__(self):
        self.optimal_sequence_lengths = {}
        self.timeframe_weights = {}
        self.volatility_regimes = {}
        
    def optimize_sequence_length(self, data: pd.DataFrame, features: List[str],
                                target_col: str = 'target_return',
                                sequence_range: Tuple[int, int] = (5, 60),
                                model_type: str = 'lstm') -> int:
        """
        Find optimal sequence length for given data and model type
        
        Args:
            data: Time series data
            features: Feature columns
            target_col: Target column
            sequence_range: Range of sequence lengths to test
            model_type: Type of model to optimize for
            
        Returns:
            Optimal sequence length
        """
        print(f"\n[ANALYSIS] Optimizing sequence length for {model_type.upper()}...")
        
        best_score = -float('inf')
        best_length = sequence_range[0]
        
        for seq_length in range(sequence_range[0], sequence_range[1] + 1, 5):
            try:
                # Create temporary predictor
                temp_predictor = DeepLearningPredictor(sequence_length=seq_length)
                
                # Prepare data
                X, targets = temp_predictor.prepare_sequences(data, features, target_col)
                
                if len(X) < 100:  # Need minimum samples
                    continue
                
                # Split data
                split_idx = int(0.8 * len(X))
                X_train, X_val = X[:split_idx], X[split_idx:]
                targets_train = {k: v[:split_idx] for k, v in targets.items()}
                targets_val = {k: v[split_idx:] for k, v in targets.items()}
                
                # Quick training with reduced epochs
                performance = temp_predictor.train_model(
                    model_type, X_train, targets_train, X_val, targets_val,
                    epochs=20, batch_size=32, early_stopping_patience=5
                )
                
                # Score based on direction accuracy and magnitude MSE
                score = performance['direction_accuracy'] - performance['magnitude_mse'] * 10
                
                if score > best_score:
                    best_score = score
                    best_length = seq_length
                
                print(f"   Seq Length {seq_length}: Score={score:.4f}")
                
            except Exception as e:
                print(f"   Seq Length {seq_length}: Error - {str(e)}")
                continue
        
        self.optimal_sequence_lengths[model_type] = best_length
        print(f"[OK] Optimal sequence length for {model_type.upper()}: {best_length}")
        
        return best_length
    
    def _get_column_name(self, data: pd.DataFrame, desired_names: List[str]) -> Optional[str]:
        """Helper to get column name with fallback options"""
        for name in desired_names:
            if name in data.columns:
                return name
        # If none found, return None instead of raising error
        return None
    
    def _check_required_columns(self, data: pd.DataFrame) -> Dict[str, Optional[str]]:
        """Check for required columns and return mapping of what's available"""
        column_mapping = {
            'close': self._get_column_name(data, ['Close', 'close', 'CLOSE']),
            'high': self._get_column_name(data, ['High', 'high', 'HIGH']),  
            'low': self._get_column_name(data, ['Low', 'low', 'LOW']),
            'volume': self._get_column_name(data, ['Volume', 'volume', 'VOLUME'])
        }
        return column_mapping
    
    def create_multi_timeframe_features(self, data: pd.DataFrame,
                                      timeframes: Dict[str, int] = None) -> pd.DataFrame:
        """
        Create multi-timeframe features from base data
        
        Args:
            data: Base time series data with OHLCV
            timeframes: Dictionary of timeframe names to periods
            
        Returns:
            DataFrame with multi-timeframe features
        """
        if timeframes is None:
            timeframes = {
                'short': 5,    # 5-day features
                'medium': 20,  # 20-day features  
                'long': 60     # 60-day features
            }
        
        print(f"\n[CHART] Creating multi-timeframe features: {list(timeframes.keys())}")
        
        # Check for available columns
        column_mapping = self._check_required_columns(data)
        close_col = column_mapping['close']
        high_col = column_mapping['high']
        low_col = column_mapping['low']
        volume_col = column_mapping['volume']
        
        # If no close column available, try to use alternative features
        if close_col is None:
            print("   [WARNING]  No price columns found. Looking for alternative features...")
            # Look for common technical indicators that could substitute
            potential_price_cols = [col for col in data.columns if any(term in col.lower() 
                                  for term in ['price', 'close', 'value', 'sma', 'ema'])]
            if potential_price_cols:
                close_col = potential_price_cols[0]
                print(f"   📈 Using '{close_col}' as price proxy")
            else:
                print("   [ERROR] No suitable price data found, returning original data")
                return data
        
        if volume_col is None:
            print("   [WARNING]  Volume column not found, skipping volume features")
        
        multi_tf_data = data.copy()
        
        for tf_name, period in timeframes.items():
            print(f"   Processing {tf_name} timeframe ({period} days)...")
            
            # Moving averages
            multi_tf_data[f'sma_{tf_name}'] = data[close_col].rolling(window=period).mean()
            multi_tf_data[f'ema_{tf_name}'] = data[close_col].ewm(span=period).mean()
            
            # Volatility measures
            multi_tf_data[f'volatility_{tf_name}'] = data[close_col].pct_change().rolling(window=period).std()
            multi_tf_data[f'atr_{tf_name}'] = self._calculate_atr(data, period)
            
            # Momentum indicators
            multi_tf_data[f'roc_{tf_name}'] = data[close_col].pct_change(periods=period)
            multi_tf_data[f'rsi_{tf_name}'] = self._calculate_rsi(data[close_col], period)
            
            # Volume indicators
            if volume_col is not None:
                multi_tf_data[f'volume_sma_{tf_name}'] = data[volume_col].rolling(window=period).mean()
                multi_tf_data[f'volume_ratio_{tf_name}'] = data[volume_col] / multi_tf_data[f'volume_sma_{tf_name}']
            
            # Trend strength
            multi_tf_data[f'trend_strength_{tf_name}'] = self._calculate_trend_strength(data, period)
            
            # Support/Resistance levels (only if high/low available)
            if high_col is not None and low_col is not None:
                multi_tf_data[f'resistance_{tf_name}'] = data[high_col].rolling(window=period).max()
                multi_tf_data[f'support_{tf_name}'] = data[low_col].rolling(window=period).min()
                
                # Price position within range
                price_range = multi_tf_data[f'resistance_{tf_name}'] - multi_tf_data[f'support_{tf_name}']
                multi_tf_data[f'price_position_{tf_name}'] = (
                    (data[close_col] - multi_tf_data[f'support_{tf_name}']) / 
                    (price_range + 1e-8)
            )
        
        # Cross-timeframe features
        if len(timeframes) > 1:
            tf_names = list(timeframes.keys())
            for i, tf1 in enumerate(tf_names):
                for tf2 in tf_names[i+1:]:
                    # SMA ratios
                    multi_tf_data[f'sma_ratio_{tf1}_{tf2}'] = (
                        multi_tf_data[f'sma_{tf1}'] / multi_tf_data[f'sma_{tf2}']
                    )
                    
                    # Volatility ratios
                    multi_tf_data[f'vol_ratio_{tf1}_{tf2}'] = (
                        multi_tf_data[f'volatility_{tf1}'] / multi_tf_data[f'volatility_{tf2}']
                    )
        
        # Fill NaN values
        multi_tf_data = multi_tf_data.fillna(method='bfill').fillna(method='ffill')
        
        print(f"[OK] Created {len(multi_tf_data.columns) - len(data.columns)} multi-timeframe features")
        
        return multi_tf_data
    
    def _calculate_atr(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Average True Range with fallback for missing OHLC data"""
        column_mapping = self._check_required_columns(data)
        close_col = column_mapping['close']
        high_col = column_mapping['high']
        low_col = column_mapping['low']
        
        # If we have full OHLC data, calculate proper ATR
        if all([close_col, high_col, low_col]):
            high_low = data[high_col] - data[low_col]
            high_close = np.abs(data[high_col] - data[close_col].shift())
            low_close = np.abs(data[low_col] - data[close_col].shift())
            
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            return true_range.rolling(window=period).mean()
        
        # Fallback to volatility-based ATR if only close price available
        elif close_col:
            return data[close_col].pct_change().rolling(window=period).std() * np.sqrt(period)
        
        # Last resort: return zeros if no price data
        else:
            return pd.Series(0.0, index=data.index)
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_trend_strength(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate trend strength indicator with fallback"""
        column_mapping = self._check_required_columns(data)
        close_col = column_mapping['close']
        
        if close_col:
            close_sma = data[close_col].rolling(window=period).mean()
            trend_direction = np.where(data[close_col] > close_sma, 1, -1)
            return pd.Series(trend_direction, index=data.index)
        else:
            # Return zeros if close price not available
            return pd.Series(0, index=data.index)
        
        # Calculate consecutive periods in same direction
        trend_strength = pd.Series(index=data.index, dtype=float)
        current_strength = 0
        current_direction = 0
        
        for i, direction in enumerate(trend_direction):
            if pd.isna(direction):
                trend_strength.iloc[i] = 0
                continue
                
            if direction == current_direction:
                current_strength += 1
            else:
                current_strength = 1
                current_direction = direction
            
            trend_strength.iloc[i] = current_strength * direction
        
        return trend_strength
    
    def detect_volatility_regime(self, data: pd.DataFrame, 
                                lookback_window: int = 252) -> pd.Series:
        """
        Detect volatility regime (Low, Normal, High)
        
        Args:
            data: Time series data with returns
            lookback_window: Window for regime detection
            
        Returns:
            Series with volatility regime labels
        """
        print(f"\n📈 Detecting volatility regimes...")
        
        # Calculate rolling volatility
        if 'returns' not in data.columns:
            column_mapping = self._check_required_columns(data)
            close_col = column_mapping['close']
            if close_col:
                data['returns'] = data[close_col].pct_change()
            else:
                print("   [ERROR] Cannot calculate returns - no close price column found")
                return pd.Series(0, index=data.index, name='regime')
        
        volatility = data['returns'].rolling(window=20).std() * np.sqrt(252)  # Annualized
        
        # Calculate regime thresholds using percentiles (fixed for pandas compatibility)
        low_threshold = volatility.rolling(window=lookback_window).quantile(0.33)
        high_threshold = volatility.rolling(window=lookback_window).quantile(0.67)
        
        # Assign regime labels
        regime = pd.Series(index=data.index, dtype=str)
        regime[volatility <= low_threshold] = 'Low'
        regime[(volatility > low_threshold) & (volatility <= high_threshold)] = 'Normal'
        regime[volatility > high_threshold] = 'High'
        
        # Forward fill missing values
        regime = regime.fillna(method='ffill').fillna('Normal')
        
        regime_counts = regime.value_counts()
        print(f"   Volatility regime distribution: {regime_counts.to_dict()}")
        
        return regime
    
    def create_regime_aware_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features that adapt to different market regimes
        
        Args:
            data: Time series data
            
        Returns:
            DataFrame with regime-aware features
        """
        print(f"\n🎯 Creating regime-aware features...")
        
        regime_data = data.copy()
        
        # Detect volatility regime
        vol_regime = self.detect_volatility_regime(data)
        # Don't add the string regime column to avoid issues later
        # regime_data['volatility_regime'] = vol_regime
        
        # Create regime-specific features
        regimes = ['Low', 'Normal', 'High']
        
        for regime in regimes:
            regime_mask = (vol_regime == regime)
            
            # Regime-specific moving averages (shorter periods in high vol)
            if regime == 'High':
                sma_period, ema_period = 10, 8
            elif regime == 'Normal':
                sma_period, ema_period = 20, 15
            else:  # Low volatility
                sma_period, ema_period = 50, 30
            
            column_mapping = self._check_required_columns(data)
            close_col = column_mapping['close']
            
            if close_col:
                regime_data[f'sma_{regime.lower()}_vol'] = np.where(
                    regime_mask,
                    data[close_col].rolling(window=sma_period).mean(),
                    np.nan
                )
                
                regime_data[f'ema_{regime.lower()}_vol'] = np.where(
                    regime_mask,
                    data[close_col].ewm(span=ema_period).mean(),
                    np.nan
                )
            else:
                # Skip regime-specific features if no close price
                regime_data[f'sma_{regime.lower()}_vol'] = np.nan
                regime_data[f'ema_{regime.lower()}_vol'] = np.nan
        
        # Forward fill regime-specific features
        regime_columns = [col for col in regime_data.columns if '_vol' in col]
        for col in regime_columns:
            regime_data[col] = regime_data[col].fillna(method='ffill')
        
        # One-hot encode volatility regime
        for regime in regimes:
            regime_data[f'regime_{regime.lower()}'] = (vol_regime == regime).astype(int)
        
        # Remove the original string-based volatility_regime column to avoid issues
        if 'volatility_regime' in regime_data.columns:
            regime_data = regime_data.drop('volatility_regime', axis=1)
        
        print(f"[OK] Created regime-aware features for {len(regimes)} volatility regimes")
        
        return regime_data
    
    def optimize_feature_selection(self, data: pd.DataFrame, 
                                 target_col: str = 'target_return',
                                 max_features: int = 50) -> List[str]:
        """
        Select optimal features using mutual information and correlation analysis
        
        Args:
            data: DataFrame with features and target
            target_col: Target column name
            max_features: Maximum number of features to select
            
        Returns:
            List of selected feature names
        """
        from sklearn.feature_selection import mutual_info_regression
        from sklearn.preprocessing import StandardScaler
        
        print(f"\n🎯 Optimizing feature selection (max {max_features} features)...")
        
        # Separate features and target
        feature_cols = [col for col in data.columns if col != target_col and col != 'date']
        
        # Filter out non-numeric columns and categorical string columns
        numeric_cols = []
        for col in feature_cols:
            try:
                if data[col].dtype in ['object', 'category']:
                    # Check if it's a string-based categorical column
                    if data[col].dtype == 'object' and isinstance(data[col].iloc[0], str):
                        print(f"   [WARNING]  Skipping string categorical column: {col}")
                        continue
                    # For numeric categorical columns, convert to numeric
                    data[col] = pd.to_numeric(data[col], errors='coerce')
                
                # Check if column can be converted to numeric
                pd.to_numeric(data[col], errors='raise')
                numeric_cols.append(col)
            except (ValueError, TypeError):
                print(f"   [WARNING]  Skipping non-numeric column: {col}")
                continue
        
        if not numeric_cols:
            print("   [ERROR] No numeric features found for selection!")
            return []
        
        X = data[numeric_cols].fillna(0)
        y = data[target_col].fillna(0)
        
        # Remove features with zero variance
        try:
            feature_vars = X.var(numeric_only=True)
            non_zero_var_features = feature_vars[feature_vars > 1e-8].index.tolist()
            X = X[non_zero_var_features]
        except Exception as e:
            print(f"   [WARNING]  Error calculating variance, using all features: {e}")
            non_zero_var_features = numeric_cols
        
        print(f"   Removed {len(numeric_cols) - len(non_zero_var_features)} zero-variance features")
        
        if len(non_zero_var_features) == 0:
            print("   [ERROR] No features with non-zero variance!")
            return []
        
        # Calculate mutual information with error handling
        try:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            mi_scores = mutual_info_regression(X_scaled, y, random_state=42)
            mi_ranking = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
        except Exception as e:
            print(f"   [WARNING]  Error calculating mutual information: {e}")
            # Fallback to correlation-based selection only
            mi_ranking = pd.Series(1.0, index=X.columns)  # Equal weights
        
        # Calculate correlation with target with error handling
        try:
            target_corr = X.corrwith(y).abs().fillna(0).sort_values(ascending=False)
        except Exception as e:
            print(f"   [WARNING]  Error calculating correlation: {e}")
            target_corr = pd.Series(0.5, index=X.columns)
        
        # Combine rankings (50% MI, 50% correlation)
        combined_scores = {}
        for feature in X.columns:
            try:
                mi_rank = mi_ranking.index.get_loc(feature) + 1
                corr_rank = target_corr.index.get_loc(feature) + 1
                combined_scores[feature] = 0.5 * (mi_rank + corr_rank)
            except Exception as e:
                # Fallback scoring
                combined_scores[feature] = len(X.columns) + 1
        
        # Sort by combined score (lower is better)
        selected_features = sorted(combined_scores.keys(), key=lambda x: combined_scores[x])
        
        # Remove highly correlated features with error handling
        final_features = []
        try:
            correlation_matrix = X[selected_features].corr().abs().fillna(0)
            
            for feature in selected_features:
                if len(final_features) >= max_features:
                    break
                    
                # Check correlation with already selected features
                if len(final_features) == 0:
                    final_features.append(feature)
                else:
                    try:
                        max_corr = correlation_matrix.loc[feature, final_features].max()
                        if max_corr < 0.8:  # Correlation threshold
                            final_features.append(feature)
                    except Exception:
                        # If correlation check fails, add feature anyway
                        if len(final_features) < max_features:
                            final_features.append(feature)
        except Exception as e:
            print(f"   [WARNING]  Error in correlation filtering: {e}")
            # Fallback: take first max_features from selected
            final_features = selected_features[:max_features]
        
        print(f"[OK] Selected {len(final_features)} features from {len(feature_cols)} original features")
        print(f"   Top 10 features: {final_features[:10]}")
        
        return final_features

# Export main classes
__all__ = [
    'AdvancedLSTM',
    'FinancialTransformer', 
    'CNNLSTM',
    'HybridLSTMTransformer',
    'FinancialLossFunction',
    'DeepLearningModelFactory',
    'DeepLearningPredictor',
    'FinancialTimeSeriesOptimizer',
    'MultiHeadAttention',
    'PositionalEncoding'
]