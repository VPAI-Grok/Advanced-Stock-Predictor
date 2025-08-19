"""
Regime-Aware Model Integration
Integration module that connects HMM regime detection with existing prediction models.

Features:
- Regime-aware ensemble modeling
- Dynamic model weighting based on regimes
- Regime-specific model selection
- Risk adjustment by market regime
- Portfolio optimization with regime constraints

Author: Advanced Stock Predictor Regime Integration Module
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
from datetime import datetime

# Import regime detection
try:
    from .regime_detection import RegimeDetectionSystem, RegimeConfig
    REGIME_DETECTION_AVAILABLE = True
except ImportError:
    REGIME_DETECTION_AVAILABLE = False
    print("⚠️  Warning: Regime detection not available")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RegimeIntegrationConfig:
    """Configuration for regime-aware model integration"""
    
    # Model weighting parameters
    REGIME_WEIGHT_FACTORS: Dict[str, float] = None
    CONFIDENCE_WEIGHT_FACTOR: float = 0.3
    REGIME_TRANSITION_DAMPING: float = 0.8
    
    # Risk adjustment parameters
    REGIME_RISK_MULTIPLIERS: Dict[str, float] = None
    VOLATILITY_SCALING_FACTOR: float = 1.5
    POSITION_SIZE_LIMITS: Dict[str, Tuple[float, float]] = None
    
    # Model selection parameters
    MIN_REGIME_CONFIDENCE: float = 0.6
    MODEL_ADAPTATION_WINDOW: int = 20
    ENSEMBLE_MIN_MODELS: int = 2
    
    def __post_init__(self):
        if self.REGIME_WEIGHT_FACTORS is None:
            self.REGIME_WEIGHT_FACTORS = {
                'BULL': {'ml_ensemble': 1.2, 'technical': 1.1, 'fundamental': 0.9},
                'BEAR': {'ml_ensemble': 0.8, 'technical': 1.3, 'fundamental': 1.2},
                'SIDEWAYS': {'ml_ensemble': 1.0, 'technical': 1.4, 'fundamental': 1.0},
                'CRISIS': {'ml_ensemble': 0.6, 'technical': 0.8, 'fundamental': 1.5},
                'RECOVERY': {'ml_ensemble': 1.1, 'technical': 1.2, 'fundamental': 1.1}
            }
        
        if self.REGIME_RISK_MULTIPLIERS is None:
            self.REGIME_RISK_MULTIPLIERS = {
                'BULL': 0.8,      # Lower risk adjustment in bull markets
                'BEAR': 1.5,      # Higher risk adjustment in bear markets
                'SIDEWAYS': 1.0,  # Normal risk adjustment
                'CRISIS': 2.0,    # Maximum risk adjustment in crisis
                'RECOVERY': 1.2   # Moderate risk adjustment in recovery
            }
        
        if self.POSITION_SIZE_LIMITS is None:
            self.POSITION_SIZE_LIMITS = {
                'BULL': (0.02, 0.15),      # 2% - 15%
                'BEAR': (0.01, 0.08),      # 1% - 8%
                'SIDEWAYS': (0.015, 0.10), # 1.5% - 10%
                'CRISIS': (0.005, 0.05),   # 0.5% - 5%
                'RECOVERY': (0.01, 0.12)   # 1% - 12%
            }

class RegimeAwarePredictor:
    """Regime-aware prediction wrapper for existing models"""
    
    def __init__(self, base_models: Dict[str, Any], 
                 regime_system: 'RegimeDetectionSystem',
                 config: RegimeIntegrationConfig = None):
        self.base_models = base_models
        self.regime_system = regime_system
        self.config = config or RegimeIntegrationConfig()
        
        # Regime-specific model performance tracking
        self.model_performance = {}
        self.regime_model_weights = {}
        
        logger.info("Regime-aware predictor initialized")
    
    def predict(self, symbol: str, features: pd.DataFrame) -> Dict:
        """
        Make regime-aware predictions
        
        Parameters
        ----------
        symbol : str
            Stock symbol
        features : pd.DataFrame
            Feature data
            
        Returns
        -------
        Dict
            Regime-aware predictions
        """
        try:
            # Get current regime
            current_regime = self.regime_system.get_current_regime()
            regime_analysis = self.regime_system.get_current_regime(return_analysis=True)
            regime_confidence = regime_analysis.get('confidence', 0.5)
            
            # Get base model predictions
            base_predictions = self._get_base_predictions(symbol, features)
            
            # Apply regime-aware weighting
            regime_weighted_prediction = self._apply_regime_weighting(
                base_predictions, current_regime, regime_confidence
            )
            
            # Apply regime-specific risk adjustments
            risk_adjusted_prediction = self._apply_regime_risk_adjustment(
                regime_weighted_prediction, current_regime, regime_confidence
            )
            
            # Calculate regime-aware position sizing
            position_sizing = self._calculate_regime_position_sizing(
                risk_adjusted_prediction, current_regime, symbol
            )
            
            # Compile final prediction
            final_prediction = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'current_regime': current_regime,
                'regime_confidence': regime_confidence,
                'base_predictions': base_predictions,
                'regime_weighted_prediction': regime_weighted_prediction,
                'risk_adjusted_prediction': risk_adjusted_prediction,
                'position_sizing': position_sizing,
                'regime_analysis': regime_analysis
            }
            
            return final_prediction
            
        except Exception as e:
            logger.error(f"Error in regime-aware prediction for {symbol}: {e}")
            return {'error': str(e), 'symbol': symbol}
    
    def _get_base_predictions(self, symbol: str, features: pd.DataFrame) -> Dict:
        """Get predictions from all base models"""
        predictions = {}
        
        try:
            for model_name, model in self.base_models.items():
                try:
                    if hasattr(model, 'predict_single_stock'):
                        # For advanced stock predictor style models
                        pred = model.predict_single_stock(symbol)
                        predictions[model_name] = pred
                    elif hasattr(model, 'predict'):
                        # For scikit-learn style models
                        if hasattr(model, 'predict_proba'):
                            # Classification model
                            pred_proba = model.predict_proba(features.tail(1))
                            pred = model.predict(features.tail(1))
                            predictions[model_name] = {
                                'prediction': pred[0] if len(pred) > 0 else 0,
                                'confidence': np.max(pred_proba) if len(pred_proba) > 0 else 0.5
                            }
                        else:
                            # Regression model
                            pred = model.predict(features.tail(1))
                            predictions[model_name] = {
                                'prediction': pred[0] if len(pred) > 0 else 0,
                                'confidence': 0.7  # Default confidence for regression
                            }
                    else:
                        logger.warning(f"Model {model_name} does not have predict method")
                        
                except Exception as e:
                    logger.warning(f"Error getting prediction from {model_name}: {e}")
                    predictions[model_name] = {'prediction': 0, 'confidence': 0}
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error getting base predictions: {e}")
            return {}
    
    def _apply_regime_weighting(self, base_predictions: Dict, 
                              current_regime: str, 
                              regime_confidence: float) -> Dict:
        """Apply regime-specific weighting to base predictions"""
        try:
            if current_regime not in self.config.REGIME_WEIGHT_FACTORS:
                current_regime = 'SIDEWAYS'  # Default fallback
            
            regime_weights = self.config.REGIME_WEIGHT_FACTORS[current_regime]
            
            weighted_predictions = {}
            total_weight = 0
            weighted_sum = 0
            weighted_confidence = 0
            
            for model_name, prediction_dict in base_predictions.items():
                if isinstance(prediction_dict, dict):
                    prediction = prediction_dict.get('prediction', 0)
                    confidence = prediction_dict.get('confidence', 0.5)
                else:
                    prediction = prediction_dict
                    confidence = 0.5
                
                # Map model names to regime weight categories
                weight_category = self._map_model_to_category(model_name)
                model_weight = regime_weights.get(weight_category, 1.0)
                
                # Adjust weight by regime confidence
                confidence_adjusted_weight = (model_weight * regime_confidence + 
                                            1.0 * (1 - regime_confidence))
                
                weighted_predictions[model_name] = {
                    'prediction': prediction,
                    'confidence': confidence,
                    'regime_weight': model_weight,
                    'final_weight': confidence_adjusted_weight
                }
                
                total_weight += confidence_adjusted_weight * confidence
                weighted_sum += prediction * confidence_adjusted_weight * confidence
                weighted_confidence += confidence * confidence_adjusted_weight
            
            # Calculate ensemble prediction
            ensemble_prediction = weighted_sum / total_weight if total_weight > 0 else 0
            ensemble_confidence = weighted_confidence / sum(
                p['final_weight'] for p in weighted_predictions.values()
            ) if weighted_predictions else 0
            
            return {
                'ensemble_prediction': ensemble_prediction,
                'ensemble_confidence': ensemble_confidence,
                'individual_predictions': weighted_predictions,
                'current_regime': current_regime,
                'regime_confidence': regime_confidence
            }
            
        except Exception as e:
            logger.error(f"Error applying regime weighting: {e}")
            return {}
    
    def _map_model_to_category(self, model_name: str) -> str:
        """Map model names to weight categories"""
        model_name_lower = model_name.lower()
        
        if any(keyword in model_name_lower for keyword in ['ml', 'ensemble', 'neural', 'xgb', 'rf']):
            return 'ml_ensemble'
        elif any(keyword in model_name_lower for keyword in ['technical', 'ta', 'momentum', 'rsi']):
            return 'technical'
        elif any(keyword in model_name_lower for keyword in ['fundamental', 'value', 'earnings']):
            return 'fundamental'
        else:
            return 'ml_ensemble'  # Default category
    
    def _apply_regime_risk_adjustment(self, weighted_prediction: Dict,
                                    current_regime: str,
                                    regime_confidence: float) -> Dict:
        """Apply regime-specific risk adjustments"""
        try:
            risk_multiplier = self.config.REGIME_RISK_MULTIPLIERS.get(current_regime, 1.0)
            
            # Get original prediction
            original_prediction = weighted_prediction.get('ensemble_prediction', 0)
            original_confidence = weighted_prediction.get('ensemble_confidence', 0.5)
            
            # Apply risk adjustment to prediction magnitude
            # In high-risk regimes, reduce prediction magnitude
            risk_adjusted_prediction = original_prediction * (2 - risk_multiplier) / 2
            
            # Adjust confidence based on regime uncertainty
            regime_confidence_penalty = 1.0 - (1.0 - regime_confidence) * 0.5
            risk_adjusted_confidence = original_confidence * regime_confidence_penalty
            
            # Calculate volatility adjustment
            volatility_adjustment = self._calculate_volatility_adjustment(current_regime)
            
            return {
                'risk_adjusted_prediction': risk_adjusted_prediction,
                'risk_adjusted_confidence': risk_adjusted_confidence,
                'risk_multiplier': risk_multiplier,
                'volatility_adjustment': volatility_adjustment,
                'original_prediction': original_prediction,
                'original_confidence': original_confidence,
                'regime_confidence_penalty': regime_confidence_penalty
            }
            
        except Exception as e:
            logger.error(f"Error applying regime risk adjustment: {e}")
            return weighted_prediction
    
    def _calculate_volatility_adjustment(self, current_regime: str) -> float:
        """Calculate volatility-based adjustment factor"""
        try:
            # Get expected volatility for regime
            regime_chars = self.regime_system.config.REGIME_CHARACTERISTICS.get(
                current_regime, {}
            )
            expected_vol = regime_chars.get('volatility_mean', 0.2)
            
            # Volatility adjustment factor (higher vol = lower confidence)
            vol_adjustment = 1.0 / (1.0 + expected_vol * self.config.VOLATILITY_SCALING_FACTOR)
            
            return vol_adjustment
            
        except Exception as e:
            logger.error(f"Error calculating volatility adjustment: {e}")
            return 1.0
    
    def _calculate_regime_position_sizing(self, risk_adjusted_prediction: Dict,
                                        current_regime: str,
                                        symbol: str) -> Dict:
        """Calculate regime-aware position sizing"""
        try:
            # Get position size limits for current regime
            min_size, max_size = self.config.POSITION_SIZE_LIMITS.get(
                current_regime, (0.01, 0.10)
            )
            
            # Base position size calculation
            prediction_magnitude = abs(risk_adjusted_prediction.get('risk_adjusted_prediction', 0))
            confidence = risk_adjusted_prediction.get('risk_adjusted_confidence', 0.5)
            
            # Kelly criterion approximation
            win_probability = (confidence + 1) / 2  # Convert confidence to win probability
            expected_return = prediction_magnitude
            
            # Simplified Kelly fraction (assuming unit loss)
            kelly_fraction = win_probability - (1 - win_probability) / expected_return if expected_return > 0 else 0
            kelly_fraction = max(0, min(0.25, kelly_fraction))  # Cap at 25%
            
            # Base position size
            base_position_size = kelly_fraction * confidence
            
            # Apply regime constraints
            regime_position_size = max(min_size, min(max_size, base_position_size))
            
            # Apply regime-specific adjustments
            regime_adjustment = self.regime_system.get_regime_aware_position_sizing(
                regime_position_size, current_regime
            )
            
            return {
                'recommended_position_size': regime_adjustment.get('adjusted_position_size', regime_position_size),
                'base_position_size': base_position_size,
                'regime_constrained_size': regime_position_size,
                'kelly_fraction': kelly_fraction,
                'regime_limits': {'min': min_size, 'max': max_size},
                'regime_adjustment_factor': regime_adjustment.get('adjustment_ratio', 1.0),
                'confidence_factor': confidence,
                'prediction_magnitude': prediction_magnitude
            }
            
        except Exception as e:
            logger.error(f"Error calculating regime position sizing: {e}")
            return {'recommended_position_size': 0.02}  # Default 2%

class RegimeAwarePortfolioOptimizer:
    """Portfolio optimization with regime constraints"""
    
    def __init__(self, regime_system: 'RegimeDetectionSystem',
                 config: RegimeIntegrationConfig = None):
        self.regime_system = regime_system
        self.config = config or RegimeIntegrationConfig()
        
    def optimize_portfolio(self, predictions: Dict[str, Dict],
                         current_allocation: Dict[str, float] = None) -> Dict:
        """
        Optimize portfolio allocation with regime awareness
        
        Parameters
        ----------
        predictions : Dict[str, Dict]
            Regime-aware predictions for each symbol
        current_allocation : Dict[str, float]
            Current portfolio allocation
            
        Returns
        -------
        Dict
            Optimized portfolio allocation
        """
        try:
            current_regime = self.regime_system.get_current_regime()
            regime_analysis = self.regime_system.get_current_regime(return_analysis=True)
            
            # Extract prediction data
            symbols = list(predictions.keys())
            expected_returns = []
            confidences = []
            position_sizes = []
            
            for symbol in symbols:
                pred_data = predictions[symbol]
                if 'error' not in pred_data:
                    expected_return = pred_data.get('risk_adjusted_prediction', {}).get('risk_adjusted_prediction', 0)
                    confidence = pred_data.get('risk_adjusted_prediction', {}).get('risk_adjusted_confidence', 0.5)
                    position_size = pred_data.get('position_sizing', {}).get('recommended_position_size', 0.02)
                    
                    expected_returns.append(expected_return)
                    confidences.append(confidence)
                    position_sizes.append(position_size)
                else:
                    expected_returns.append(0)
                    confidences.append(0)
                    position_sizes.append(0)
            
            # Apply regime-based portfolio constraints
            regime_allocation = self.regime_system.get_regime_based_portfolio_allocation(current_regime)
            
            # Optimize allocation
            optimized_weights = self._optimize_weights(
                symbols, expected_returns, confidences, position_sizes, regime_allocation
            )
            
            # Calculate portfolio metrics
            portfolio_metrics = self._calculate_portfolio_metrics(
                optimized_weights, expected_returns, confidences, current_regime
            )
            
            return {
                'optimized_weights': optimized_weights,
                'current_regime': current_regime,
                'regime_analysis': regime_analysis,
                'regime_allocation_guide': regime_allocation,
                'portfolio_metrics': portfolio_metrics,
                'individual_predictions': predictions
            }
            
        except Exception as e:
            logger.error(f"Error optimizing portfolio: {e}")
            return {}
    
    def _optimize_weights(self, symbols: List[str], 
                         expected_returns: List[float],
                         confidences: List[float],
                         position_sizes: List[float],
                         regime_allocation: Dict) -> Dict[str, float]:
        """Optimize portfolio weights with regime constraints"""
        try:
            n_assets = len(symbols)
            if n_assets == 0:
                return {}
            
            # Start with equal weights
            weights = np.ones(n_assets) / n_assets
            
            # Apply confidence weighting
            confidence_weights = np.array(confidences)
            confidence_weights = confidence_weights / confidence_weights.sum() if confidence_weights.sum() > 0 else weights
            
            # Apply expected return weighting
            return_scores = np.array([max(0, ret) for ret in expected_returns])
            return_weights = return_scores / return_scores.sum() if return_scores.sum() > 0 else weights
            
            # Combine weightings
            combined_weights = 0.4 * confidence_weights + 0.6 * return_weights
            
            # Apply position size constraints
            max_positions = np.array(position_sizes)
            combined_weights = np.minimum(combined_weights, max_positions)
            
            # Normalize
            if combined_weights.sum() > 0:
                combined_weights = combined_weights / combined_weights.sum()
            else:
                combined_weights = weights
            
            # Convert to dictionary
            optimized_weights = dict(zip(symbols, combined_weights))
            
            return optimized_weights
            
        except Exception as e:
            logger.error(f"Error optimizing weights: {e}")
            return dict(zip(symbols, [1/len(symbols)] * len(symbols)))
    
    def _calculate_portfolio_metrics(self, weights: Dict[str, float],
                                   expected_returns: List[float],
                                   confidences: List[float],
                                   current_regime: str) -> Dict:
        """Calculate portfolio-level metrics"""
        try:
            weight_values = list(weights.values())
            
            # Portfolio expected return
            portfolio_return = np.dot(weight_values, expected_returns) if expected_returns else 0
            
            # Portfolio confidence (weighted average)
            portfolio_confidence = np.dot(weight_values, confidences) if confidences else 0
            
            # Concentration metrics
            concentration = sum(w**2 for w in weight_values)  # Herfindahl index
            diversification_ratio = 1 / concentration if concentration > 0 else 0
            
            # Regime risk metrics
            regime_risk_multiplier = self.config.REGIME_RISK_MULTIPLIERS.get(current_regime, 1.0)
            risk_adjusted_return = portfolio_return / regime_risk_multiplier
            
            return {
                'portfolio_expected_return': portfolio_return,
                'portfolio_confidence': portfolio_confidence,
                'risk_adjusted_return': risk_adjusted_return,
                'concentration_index': concentration,
                'diversification_ratio': diversification_ratio,
                'regime_risk_multiplier': regime_risk_multiplier,
                'number_of_positions': len([w for w in weight_values if w > 0.001]),
                'largest_position': max(weight_values) if weight_values else 0
            }
            
        except Exception as e:
            logger.error(f"Error calculating portfolio metrics: {e}")
            return {}

class RegimeModelValidator:
    """Validation framework for regime-aware models"""
    
    def __init__(self, regime_system: 'RegimeDetectionSystem'):
        self.regime_system = regime_system
        
    def validate_regime_predictions(self, predictions_history: pd.DataFrame,
                                  actual_returns: pd.DataFrame) -> Dict:
        """
        Validate regime-aware prediction performance
        
        Parameters
        ----------
        predictions_history : pd.DataFrame
            Historical predictions with regime information
        actual_returns : pd.DataFrame
            Actual returns for validation
            
        Returns
        -------
        Dict
            Validation results by regime
        """
        try:
            validation_results = {}
            
            # Overall performance
            overall_performance = self._calculate_prediction_performance(
                predictions_history, actual_returns
            )
            validation_results['overall'] = overall_performance
            
            # Regime-specific performance
            regimes = self.regime_system.config.REGIME_NAMES
            for regime in regimes:
                regime_mask = predictions_history.get('regime', '') == regime
                if regime_mask.any():
                    regime_predictions = predictions_history[regime_mask]
                    regime_actuals = actual_returns[regime_mask]
                    
                    regime_performance = self._calculate_prediction_performance(
                        regime_predictions, regime_actuals
                    )
                    validation_results[regime] = regime_performance
            
            # Performance comparison
            validation_results['regime_comparison'] = self._compare_regime_performance(
                validation_results
            )
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Error validating regime predictions: {e}")
            return {}
    
    def _calculate_prediction_performance(self, predictions: pd.DataFrame,
                                        actuals: pd.DataFrame) -> Dict:
        """Calculate prediction performance metrics"""
        try:
            if predictions.empty or actuals.empty:
                return {}
            
            # Align data
            common_index = predictions.index.intersection(actuals.index)
            pred_aligned = predictions.loc[common_index]
            actual_aligned = actuals.loc[common_index]
            
            # Calculate metrics
            correlation = pred_aligned.corrwith(actual_aligned).mean()
            
            # Directional accuracy
            pred_direction = np.sign(pred_aligned)
            actual_direction = np.sign(actual_aligned)
            directional_accuracy = (pred_direction == actual_direction).mean().mean()
            
            # Mean squared error
            mse = ((pred_aligned - actual_aligned) ** 2).mean().mean()
            rmse = np.sqrt(mse)
            
            # Information ratio (excess return / tracking error)
            excess_returns = pred_aligned - actual_aligned
            information_ratio = excess_returns.mean().mean() / excess_returns.std().mean() if excess_returns.std().mean() > 0 else 0
            
            return {
                'correlation': correlation,
                'directional_accuracy': directional_accuracy,
                'rmse': rmse,
                'information_ratio': information_ratio,
                'n_observations': len(common_index)
            }
            
        except Exception as e:
            logger.error(f"Error calculating prediction performance: {e}")
            return {}
    
    def _compare_regime_performance(self, validation_results: Dict) -> Dict:
        """Compare performance across regimes"""
        try:
            regime_names = [k for k in validation_results.keys() if k != 'overall']
            
            comparison = {}
            
            # Best/worst regimes by metric
            for metric in ['correlation', 'directional_accuracy', 'information_ratio']:
                metric_values = {}
                for regime in regime_names:
                    if regime in validation_results and metric in validation_results[regime]:
                        metric_values[regime] = validation_results[regime][metric]
                
                if metric_values:
                    best_regime = max(metric_values, key=metric_values.get)
                    worst_regime = min(metric_values, key=metric_values.get)
                    
                    comparison[f'best_{metric}'] = {
                        'regime': best_regime,
                        'value': metric_values[best_regime]
                    }
                    comparison[f'worst_{metric}'] = {
                        'regime': worst_regime,
                        'value': metric_values[worst_regime]
                    }
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing regime performance: {e}")
            return {}

def create_regime_aware_system(base_models: Dict[str, Any],
                             config: RegimeIntegrationConfig = None) -> Dict:
    """
    Factory function to create a complete regime-aware trading system
    
    Parameters
    ----------
    base_models : Dict[str, Any]
        Dictionary of base prediction models
    config : RegimeIntegrationConfig
        Configuration for regime integration
        
    Returns
    -------
    Dict
        Complete regime-aware system components
    """
    try:
        if not REGIME_DETECTION_AVAILABLE:
            logger.error("Regime detection system not available")
            return {}
        
        logger.info("Creating regime-aware trading system...")
        
        # Initialize regime detection system
        regime_config = RegimeConfig()
        regime_system = RegimeDetectionSystem(regime_config)
        
        # Initialize integration components
        integration_config = config or RegimeIntegrationConfig()
        
        predictor = RegimeAwarePredictor(
            base_models=base_models,
            regime_system=regime_system,
            config=integration_config
        )
        
        optimizer = RegimeAwarePortfolioOptimizer(
            regime_system=regime_system,
            config=integration_config
        )
        
        validator = RegimeModelValidator(
            regime_system=regime_system
        )
        
        system = {
            'regime_system': regime_system,
            'predictor': predictor,
            'optimizer': optimizer,
            'validator': validator,
            'config': integration_config
        }
        
        logger.info("Regime-aware trading system created successfully")
        return system
        
    except Exception as e:
        logger.error(f"Error creating regime-aware system: {e}")
        return {}

def main():
    """Example usage of regime-aware integration"""
    
    try:
        print("=" * 80)
        print("REGIME-AWARE MODEL INTEGRATION")
        print("=" * 80)
        
        # Example base models (placeholder)
        base_models = {
            'ml_ensemble': type('MockModel', (), {
                'predict': lambda self, X: np.random.randn(len(X)),
                'predict_proba': lambda self, X: np.random.rand(len(X), 2)
            })(),
            'technical_analysis': type('MockModel', (), {
                'predict': lambda self, X: np.random.randn(len(X)) * 0.5
            })()
        }
        
        # Create regime-aware system
        print("\n1. Creating regime-aware trading system...")
        system = create_regime_aware_system(base_models)
        
        if system:
            print("✅ System created successfully")
            
            # Fit regime models (example)
            print("\n2. Fitting regime detection models...")
            fitting_results = system['regime_system'].fit_regime_models(period="1y")
            
            if fitting_results:
                print("✅ Regime models fitted successfully")
                
                # Example prediction
                print("\n3. Making regime-aware prediction...")
                example_features = pd.DataFrame({
                    'returns': np.random.randn(100) * 0.02,
                    'volatility': np.random.rand(100) * 0.3 + 0.1,
                    'volume': np.random.rand(100) * 1000000
                }, index=pd.date_range('2023-01-01', periods=100))
                
                prediction = system['predictor'].predict('AAPL', example_features)
                
                if 'error' not in prediction:
                    print("✅ Prediction generated successfully")
                    print(f"Current Regime: {prediction.get('current_regime', 'UNKNOWN')}")
                    print(f"Regime Confidence: {prediction.get('regime_confidence', 0)*100:.1f}%")
                    
                    position_size = prediction.get('position_sizing', {}).get('recommended_position_size', 0)
                    print(f"Recommended Position Size: {position_size*100:.2f}%")
                
                # Example portfolio optimization
                print("\n4. Testing portfolio optimization...")
                predictions = {'AAPL': prediction}
                portfolio = system['optimizer'].optimize_portfolio(predictions)
                
                if portfolio:
                    print("✅ Portfolio optimization completed")
                    metrics = portfolio.get('portfolio_metrics', {})
                    print(f"Portfolio Expected Return: {metrics.get('portfolio_expected_return', 0)*100:.2f}%")
                    print(f"Portfolio Confidence: {metrics.get('portfolio_confidence', 0)*100:.1f}%")
        
        print("\n" + "=" * 80)
        print("Regime-aware integration demo completed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error in regime-aware integration demo: {e}")
        raise

if __name__ == "__main__":
    main()