"""
Simple Volatility-Based Regime Detection
Replaces complex HMM with reliable, fast volatility-based approach
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import yfinance as yf
from datetime import datetime, timedelta

class SimpleRegimeDetector:
    """Simple, reliable regime detection based on market volatility"""
    
    def __init__(self, volatility_window: int = 20, regime_window: int = 252):
        self.volatility_window = volatility_window
        self.regime_window = regime_window
        
    def detect_regime(self, returns: pd.Series) -> Tuple[str, float]:
        """
        Detect current market regime based on volatility
        
        Returns:
            Tuple of (regime_name, confidence)
        """
        if len(returns) < self.volatility_window:
            return "NORMAL", 0.5
            
        # Calculate rolling volatility
        volatility = returns.rolling(window=self.volatility_window).std() * np.sqrt(252)
        current_vol = volatility.iloc[-1]
        
        # Calculate historical volatility percentiles
        lookback_window = min(self.regime_window, len(volatility))
        historical_vol = volatility.tail(lookback_window)
        
        # Define regime thresholds
        try:
            low_threshold = historical_vol.quantile(0.25)
            high_threshold = historical_vol.quantile(0.75)
        except:
            # Fallback if quantile calculation fails
            low_threshold = historical_vol.mean() * 0.8
            high_threshold = historical_vol.mean() * 1.2
        
        # Classify regime
        if current_vol <= low_threshold:
            regime = "LOW_VOL"
            confidence = (low_threshold - current_vol) / low_threshold + 0.5
        elif current_vol >= high_threshold:
            regime = "HIGH_VOL" 
            confidence = (current_vol - high_threshold) / high_threshold + 0.5
        else:
            regime = "NORMAL"
            # Confidence based on distance from thresholds
            mid_point = (low_threshold + high_threshold) / 2
            confidence = 1 - abs(current_vol - mid_point) / (high_threshold - low_threshold)
            
        # Ensure confidence is in [0.5, 1.0] range
        confidence = max(0.5, min(1.0, confidence))
        
        return regime, confidence
    
    def get_market_regime(self, symbol: str = "^GSPC") -> Dict:
        """
        Get current market regime for a given symbol
        
        Returns:
            Dictionary with regime information
        """
        try:
            # Fetch recent market data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self.regime_window + 30)
            
            data = yf.download(symbol, start=start_date, end=end_date, progress=False)
            
            if data.empty:
                return {
                    'regime': 'UNKNOWN',
                    'confidence': 0.5,
                    'volatility': 0.15,
                    'description': 'No data available'
                }
            
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            # Detect regime
            regime, confidence = self.detect_regime(returns)
            
            # Calculate current volatility
            current_vol = returns.rolling(window=self.volatility_window).std().iloc[-1] * np.sqrt(252)
            
            # Regime descriptions
            descriptions = {
                'LOW_VOL': 'Low volatility, stable market conditions',
                'NORMAL': 'Normal volatility, balanced market conditions', 
                'HIGH_VOL': 'High volatility, turbulent market conditions'
            }
            
            return {
                'regime': regime,
                'confidence': confidence,
                'volatility': current_vol,
                'description': descriptions.get(regime, 'Unknown regime')
            }
            
        except Exception as e:
            print(f"Error detecting market regime: {e}")
            return {
                'regime': 'UNKNOWN',
                'confidence': 0.5,
                'volatility': 0.15,
                'description': 'Error in regime detection'
            }
    
    def get_regime_adjustments(self, regime_info: Dict) -> Dict:
        """
        Get prediction adjustments based on current regime
        
        Returns:
            Dictionary with adjustment factors
        """
        regime = regime_info['regime']
        confidence = regime_info['confidence']
        
        adjustments = {
            'position_sizing_multiplier': 1.0,
            'risk_adjustment': 1.0,
            'volatility_penalty': 1.0
        }
        
        if regime == 'LOW_VOL':
            # Low volatility - can take larger positions
            adjustments['position_sizing_multiplier'] = 1.2 * confidence
            adjustments['risk_adjustment'] = 0.8
            adjustments['volatility_penalty'] = 0.8
            
        elif regime == 'HIGH_VOL':
            # High volatility - reduce position sizes
            adjustments['position_sizing_multiplier'] = 0.7 / confidence
            adjustments['risk_adjustment'] = 1.5  
            adjustments['volatility_penalty'] = 1.5
            
        else:  # NORMAL
            # Normal conditions - standard adjustments
            adjustments['position_sizing_multiplier'] = 1.0
            adjustments['risk_adjustment'] = 1.0
            adjustments['volatility_penalty'] = 1.0
            
        return adjustments

# Quick test function
def test_simple_regime():
    """Test the simple regime detector"""
    detector = SimpleRegimeDetector()
    regime_info = detector.get_market_regime()
    
    print("Simple Regime Detection Test:")
    print(f"Current Regime: {regime_info['regime']}")
    print(f"Confidence: {regime_info['confidence']:.2f}")
    print(f"Volatility: {regime_info['volatility']:.2%}")
    print(f"Description: {regime_info['description']}")
    
    adjustments = detector.get_regime_adjustments(regime_info)
    print(f"Position Sizing Multiplier: {adjustments['position_sizing_multiplier']:.2f}")
    
if __name__ == "__main__":
    test_simple_regime()