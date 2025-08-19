#!/usr/bin/env python3
"""
Model Trainer Module

This module provides functionality to train and evaluate machine learning models
for stock price prediction using various algorithms and techniques.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
import warnings
import logging
from datetime import datetime
import joblib
import os

class ModelTrainer:
    """
    A comprehensive model trainer for stock prediction models.
    """
    
    def __init__(self, model_type='random_forest', random_state=42):
        """
        Initialize the ModelTrainer.
        
        Args:
            model_type (str): Type of model to use
            random_state (int): Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names = None
        self.logger = logging.getLogger(__name__)
        
        # Initialize the model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the machine learning model based on type."""
        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state
            ),
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0, random_state=self.random_state),
            'lasso': Lasso(alpha=1.0, random_state=self.random_state),
            'svr': SVR(kernel='rbf', C=1.0, epsilon=0.1)
        }
        
        if self.model_type not in models:
            self.logger.warning(f"Unknown model type: {self.model_type}. Using random_forest.")
            self.model_type = 'random_forest'
        
        self.model = models[self.model_type]
        self.scaler = StandardScaler()
    
    def prepare_features(self, data, target_column='Close', feature_columns=None, lookback_days=10):
        """
        Prepare features for training.
        
        Args:
            data (pd.DataFrame): Stock data
            target_column (str): Column to predict
            feature_columns (list): Columns to use as features
            lookback_days (int): Number of previous days to use as features
            
        Returns:
            tuple: X (features), y (target)
        """
        if feature_columns is None:
            feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # Ensure we have the required columns
        available_columns = [col for col in feature_columns if col in data.columns]
        if not available_columns:
            raise ValueError("No valid feature columns found in data")
        
        # Create lagged features
        feature_data = []
        target_data = []
        feature_names = []
        
        # Create column names for features
        for col in available_columns:
            for lag in range(lookback_days):
                feature_names.append(f"{col}_lag_{lag}")
        
        # Add technical indicators as features
        data_with_indicators = self._add_technical_features(data.copy())
        tech_features = ['RSI', 'MACD', 'SMA_10', 'SMA_20']
        for tech_feat in tech_features:
            if tech_feat in data_with_indicators.columns:
                feature_names.append(tech_feat)
        
        # Create feature matrix
        for i in range(lookback_days, len(data)):
            # Lagged features
            row_features = []
            for col in available_columns:
                for lag in range(lookback_days):
                    row_features.append(data[col].iloc[i - lag - 1])
            
            # Technical indicators
            for tech_feat in tech_features:
                if tech_feat in data_with_indicators.columns:
                    row_features.append(data_with_indicators[tech_feat].iloc[i])
            
            feature_data.append(row_features)
            target_data.append(data[target_column].iloc[i])
        
        self.feature_names = feature_names
        X = np.array(feature_data)
        y = np.array(target_data)
        
        # Remove any rows with NaN values
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[mask]
        y = y[mask]
        
        return X, y
    
    def _add_technical_features(self, data):
        """Add technical indicators to the data."""
        # Simple Moving Averages
        data['SMA_10'] = data['Close'].rolling(window=10).mean()
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        
        # RSI
        data['RSI'] = self._calculate_rsi(data['Close'])
        
        # MACD
        data['MACD'] = self._calculate_macd(data['Close'])
        
        return data
    
    def _calculate_rsi(self, prices, window=14):
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices, fast=12, slow=26):
        """Calculate MACD indicator."""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        return macd
    
    def train(self, X, y, test_size=0.2, validation_split=True):
        """
        Train the model.
        
        Args:
            X (np.array): Features
            y (np.array): Target values
            test_size (float): Size of test set
            validation_split (bool): Whether to use validation split
            
        Returns:
            dict: Training results
        """
        try:
            # Split the data
            if validation_split:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=self.random_state, shuffle=False
                )
            else:
                X_train, y_train = X, y
                X_test, y_test = None, None
            
            # Scale the features
            X_train_scaled = self.scaler.fit_transform(X_train)
            
            # Train the model
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model.fit(X_train_scaled, y_train)
            
            self.is_trained = True
            
            # Evaluate on training set
            train_pred = self.model.predict(X_train_scaled)
            train_mse = mean_squared_error(y_train, train_pred)
            train_mae = mean_absolute_error(y_train, train_pred)
            train_r2 = r2_score(y_train, train_pred)
            
            results = {
                'train_mse': train_mse,
                'train_mae': train_mae,
                'train_r2': train_r2,
                'model_type': self.model_type,
                'feature_count': X_train.shape[1],
                'training_samples': X_train.shape[0]
            }
            
            # Evaluate on test set if available
            if X_test is not None:
                X_test_scaled = self.scaler.transform(X_test)
                test_pred = self.model.predict(X_test_scaled)
                test_mse = mean_squared_error(y_test, test_pred)
                test_mae = mean_absolute_error(y_test, test_pred)
                test_r2 = r2_score(y_test, test_pred)
                
                results.update({
                    'test_mse': test_mse,
                    'test_mae': test_mae,
                    'test_r2': test_r2,
                    'test_samples': X_test.shape[0]
                })
            
            self.logger.info(f"Model training completed. Train R²: {train_r2:.4f}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error during training: {e}")
            raise
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Args:
            X (np.array): Features to predict
            
        Returns:
            np.array: Predictions
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet")
        
        try:
            X_scaled = self.scaler.transform(X)
            predictions = self.model.predict(X_scaled)
            return predictions
        except Exception as e:
            self.logger.error(f"Error during prediction: {e}")
            raise
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation.
        
        Args:
            X (np.array): Features
            y (np.array): Target values
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation results
        """
        try:
            # Use TimeSeriesSplit for time series data
            tscv = TimeSeriesSplit(n_splits=cv)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Perform cross-validation
            scores = cross_val_score(
                self.model, X_scaled, y, 
                cv=tscv, scoring='neg_mean_squared_error'
            )
            
            results = {
                'cv_mse_mean': -scores.mean(),
                'cv_mse_std': scores.std(),
                'cv_scores': -scores
            }
            
            self.logger.info(f"Cross-validation completed. Mean MSE: {results['cv_mse_mean']:.4f}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error during cross-validation: {e}")
            raise
    
    def get_feature_importance(self):
        """
        Get feature importance if available.
        
        Returns:
            dict: Feature importance
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            if self.feature_names:
                return dict(zip(self.feature_names, importance))
            else:
                return {f'feature_{i}': imp for i, imp in enumerate(importance)}
        else:
            self.logger.warning("Model does not support feature importance")
            return {}
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet")
        
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained
            }
            
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            joblib.dump(model_data, filepath)
            self.logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to load the model from
        """
        try:
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.model_type = model_data['model_type']
            self.feature_names = model_data['feature_names']
            self.is_trained = model_data['is_trained']
            
            self.logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def evaluate_predictions(self, y_true, y_pred):
        """
        Evaluate prediction quality.
        
        Args:
            y_true (np.array): True values
            y_pred (np.array): Predicted values
            
        Returns:
            dict: Evaluation metrics
        """
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # Calculate directional accuracy
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        directional_accuracy = np.mean(true_direction == pred_direction) if len(true_direction) > 0 else 0
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'directional_accuracy': directional_accuracy
        }