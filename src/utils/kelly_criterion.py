"""
Kelly Criterion Position Sizing System
Comprehensive implementation for optimal portfolio allocation and risk management.

Features:
- Full Kelly Formula for maximum long-term growth
- Fractional Kelly for conservative sizing (1/4, 1/2, 3/4 Kelly)
- Multi-Asset Kelly for portfolio optimization
- Dynamic Kelly with regime awareness
- Risk-adjusted Kelly with volatility and drawdown controls
- Monte Carlo validation and backtesting
- Integration with ML prediction confidence scores
- Extensive safety controls and edge case handling

Author: Advanced Stock Predictor Kelly Module
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.optimize as optimize
from sklearn.covariance import LedoitWolf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import yfinance as yf
from itertools import product
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class KellyConfig:
    """Configuration class for Kelly Criterion position sizing"""
    
    # Kelly Formula Parameters
    FULL_KELLY_MAX: float = 0.25  # Maximum full Kelly allocation (25%)
    FRACTIONAL_KELLY_FRACTIONS: List[float] = field(default_factory=lambda: [0.25, 0.50, 0.75])
    DEFAULT_KELLY_FRACTION: float = 0.50  # Default to half-Kelly for safety
    
    # Win Rate Estimation
    HISTORICAL_LOOKBACK_DAYS: int = 252  # 1 year for win rate calculation
    MIN_TRADES_FOR_WINRATE: int = 20  # Minimum trades to calculate reliable win rate
    CONFIDENCE_SCORE_THRESHOLD: float = 0.55  # Minimum ML confidence for trade consideration
    
    # Payoff Ratio Analysis
    PAYOFF_CONFIDENCE_INTERVAL: float = 0.90  # 90% confidence interval for payoff ratios
    PAYOFF_OUTLIER_THRESHOLD: float = 3.0  # Remove outliers beyond 3 standard deviations
    MIN_PAYOFF_RATIO: float = 1.1  # Minimum expected payoff ratio
    
    # Risk Controls
    MAX_SINGLE_POSITION: float = 0.15  # Maximum 15% in any single position
    MIN_POSITION_SIZE: float = 0.001  # Minimum 0.1% position
    MAX_PORTFOLIO_HEAT: float = 1.0  # Maximum total Kelly across all positions
    KELLY_CLIFF_THRESHOLD: float = 0.40  # Warn if Kelly > 40%
    
    # Dynamic Kelly Parameters
    VOLATILITY_LOOKBACK: int = 60  # Days for volatility regime detection
    HIGH_VOLATILITY_THRESHOLD: float = 1.5  # VIX multiple for high vol regime
    DRAWDOWN_REDUCTION_FACTOR: float = 0.5  # Reduce Kelly by 50% during drawdowns
    MAX_DRAWDOWN_THRESHOLD: float = 0.10  # 10% drawdown triggers reduction
    
    # Monte Carlo Validation
    MC_SIMULATIONS: int = 10000
    MC_SEED: int = 42
    MC_CONFIDENCE_LEVELS: List[float] = field(default_factory=lambda: [0.90, 0.95, 0.99])
    
    # Transaction Costs
    TRANSACTION_COST_BPS: float = 5.0  # 5 basis points transaction cost
    SLIPPAGE_BPS: float = 2.0  # 2 basis points slippage
    
    # Heat Map Parameters
    WIN_RATE_RANGE: Tuple[float, float] = (0.40, 0.70)
    PAYOFF_RATIO_RANGE: Tuple[float, float] = (1.0, 3.0)
    HEAT_MAP_RESOLUTION: int = 50

class WinRateEstimator:
    """Advanced win rate estimation from historical data and ML predictions"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def calculate_historical_win_rate(self, returns: pd.Series, 
                                    prediction_signals: pd.Series = None) -> Dict:
        """
        Calculate historical win rate from returns data
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        prediction_signals : pd.Series, optional
            Binary prediction signals (1=buy, 0=hold/sell)
            
        Returns
        -------
        Dict
            Win rate analysis results
        """
        try:
            if len(returns) < self.config.MIN_TRADES_FOR_WINRATE:
                return {
                    'win_rate': 0.5,
                    'confidence_interval': (0.4, 0.6),
                    'total_trades': len(returns),
                    'status': 'insufficient_data'
                }
            
            # Filter by prediction signals if provided
            if prediction_signals is not None:
                # Only consider returns where we had a buy signal
                valid_trades = prediction_signals == 1
                if valid_trades.sum() < self.config.MIN_TRADES_FOR_WINRATE:
                    return {
                        'win_rate': 0.5,
                        'confidence_interval': (0.4, 0.6),
                        'total_trades': valid_trades.sum(),
                        'status': 'insufficient_signals'
                    }
                returns = returns[valid_trades]
            
            # Calculate win rate
            winning_trades = (returns > 0).sum()
            total_trades = len(returns)
            win_rate = winning_trades / total_trades
            
            # Calculate confidence interval using binomial distribution
            confidence_interval = self._calculate_binomial_ci(
                winning_trades, total_trades, alpha=1-self.config.PAYOFF_CONFIDENCE_INTERVAL
            )
            
            # Calculate streak statistics
            streaks = self._calculate_streaks(returns > 0)
            
            return {
                'win_rate': win_rate,
                'confidence_interval': confidence_interval,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'losing_trades': total_trades - winning_trades,
                'status': 'valid',
                'streak_stats': streaks
            }
            
        except Exception as e:
            logger.error(f"Error calculating historical win rate: {e}")
            return {
                'win_rate': 0.5,
                'confidence_interval': (0.4, 0.6),
                'total_trades': 0,
                'status': 'error'
            }
    
    def estimate_ml_win_rate(self, ml_probabilities: pd.Series,
                           actual_returns: pd.Series = None,
                           confidence_threshold: float = None) -> Dict:
        """
        Estimate win rate from ML model confidence scores
        
        Parameters
        ----------
        ml_probabilities : pd.Series
            ML model prediction probabilities
        actual_returns : pd.Series, optional
            Actual returns for validation
        confidence_threshold : float, optional
            Minimum confidence threshold for predictions
            
        Returns
        -------
        Dict
            ML-based win rate estimation
        """
        try:
            if confidence_threshold is None:
                confidence_threshold = self.config.CONFIDENCE_SCORE_THRESHOLD
            
            # Filter high-confidence predictions
            high_conf_mask = ml_probabilities >= confidence_threshold
            high_conf_probs = ml_probabilities[high_conf_mask]
            
            if len(high_conf_probs) == 0:
                return {
                    'ml_win_rate': 0.5,
                    'confidence_threshold': confidence_threshold,
                    'high_conf_predictions': 0,
                    'status': 'no_high_confidence_predictions'
                }
            
            # Estimate win rate as average of high-confidence probabilities
            ml_win_rate = high_conf_probs.mean()
            
            # If we have actual returns, validate the ML predictions
            validation_results = {}
            if actual_returns is not None and len(actual_returns) == len(ml_probabilities):
                # Calculate actual win rate for high-confidence predictions
                high_conf_returns = actual_returns[high_conf_mask]
                if len(high_conf_returns) >= self.config.MIN_TRADES_FOR_WINRATE:
                    actual_wins = (high_conf_returns > 0).sum()
                    actual_win_rate = actual_wins / len(high_conf_returns)
                    
                    # Calculate calibration error
                    calibration_error = abs(ml_win_rate - actual_win_rate)
                    
                    validation_results = {
                        'actual_win_rate': actual_win_rate,
                        'calibration_error': calibration_error,
                        'is_well_calibrated': calibration_error < 0.05,
                        'validation_trades': len(high_conf_returns)
                    }
            
            # Adjust ML win rate based on confidence distribution
            confidence_std = high_conf_probs.std()
            confidence_adjustment = max(0.9, 1.0 - confidence_std)  # Reduce if high variance
            
            adjusted_ml_win_rate = ml_win_rate * confidence_adjustment
            
            return {
                'ml_win_rate': ml_win_rate,
                'adjusted_ml_win_rate': adjusted_ml_win_rate,
                'confidence_threshold': confidence_threshold,
                'high_conf_predictions': len(high_conf_probs),
                'confidence_std': confidence_std,
                'confidence_adjustment': confidence_adjustment,
                'validation_results': validation_results,
                'status': 'valid'
            }
            
        except Exception as e:
            logger.error(f"Error estimating ML win rate: {e}")
            return {
                'ml_win_rate': 0.5,
                'status': 'error'
            }
    
    def _calculate_binomial_ci(self, successes: int, trials: int, alpha: float = 0.05) -> Tuple[float, float]:
        """Calculate binomial confidence interval using Wilson score"""
        if trials == 0:
            return (0.0, 1.0)
        
        z = stats.norm.ppf(1 - alpha/2)
        p = successes / trials
        
        # Wilson score interval
        center = (p + z**2/(2*trials)) / (1 + z**2/trials)
        margin = z * np.sqrt((p*(1-p) + z**2/(4*trials)) / trials) / (1 + z**2/trials)
        
        lower = max(0, center - margin)
        upper = min(1, center + margin)
        
        return (lower, upper)
    
    def _calculate_streaks(self, wins: pd.Series) -> Dict:
        """Calculate winning and losing streak statistics"""
        try:
            streaks = []
            current_streak = 0
            current_type = None
            
            for win in wins:
                if current_type is None:
                    current_type = win
                    current_streak = 1
                elif win == current_type:
                    current_streak += 1
                else:
                    streaks.append((current_type, current_streak))
                    current_type = win
                    current_streak = 1
            
            if current_type is not None:
                streaks.append((current_type, current_streak))
            
            winning_streaks = [length for is_win, length in streaks if is_win]
            losing_streaks = [length for is_win, length in streaks if not is_win]
            
            return {
                'max_winning_streak': max(winning_streaks) if winning_streaks else 0,
                'max_losing_streak': max(losing_streaks) if losing_streaks else 0,
                'avg_winning_streak': np.mean(winning_streaks) if winning_streaks else 0,
                'avg_losing_streak': np.mean(losing_streaks) if losing_streaks else 0,
                'total_streaks': len(streaks)
            }
            
        except Exception:
            return {
                'max_winning_streak': 0,
                'max_losing_streak': 0,
                'avg_winning_streak': 0,
                'avg_losing_streak': 0,
                'total_streaks': 0
            }

class PayoffAnalyzer:
    """Advanced payoff ratio analysis with confidence intervals"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def calculate_payoff_ratio(self, returns: pd.Series,
                             prediction_signals: pd.Series = None,
                             remove_outliers: bool = True) -> Dict:
        """
        Calculate payoff ratio (average win / average loss) with confidence intervals
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        prediction_signals : pd.Series, optional
            Binary prediction signals
        remove_outliers : bool
            Whether to remove statistical outliers
            
        Returns
        -------
        Dict
            Payoff ratio analysis results
        """
        try:
            # Filter by prediction signals if provided
            if prediction_signals is not None:
                valid_trades = prediction_signals == 1
                if valid_trades.sum() < self.config.MIN_TRADES_FOR_WINRATE:
                    return self._default_payoff_result('insufficient_signals')
                returns = returns[valid_trades]
            
            if len(returns) < self.config.MIN_TRADES_FOR_WINRATE:
                return self._default_payoff_result('insufficient_data')
            
            # Remove outliers if requested
            if remove_outliers:
                returns = self._remove_outliers(returns)
                if len(returns) < self.config.MIN_TRADES_FOR_WINRATE:
                    return self._default_payoff_result('insufficient_data_after_outlier_removal')
            
            # Separate wins and losses
            wins = returns[returns > 0]
            losses = returns[returns < 0]
            
            if len(wins) == 0 or len(losses) == 0:
                return self._default_payoff_result('no_wins_or_losses')
            
            # Calculate payoff ratio
            avg_win = wins.mean()
            avg_loss = abs(losses.mean())  # Make positive
            payoff_ratio = avg_win / avg_loss if avg_loss > 0 else float('inf')
            
            # Calculate confidence intervals using bootstrap
            win_ci = self._bootstrap_confidence_interval(wins)
            loss_ci = self._bootstrap_confidence_interval(abs(losses))
            
            # Payoff ratio confidence interval using delta method approximation
            payoff_ci = self._calculate_payoff_ratio_ci(wins, losses)
            
            # Calculate additional statistics
            win_loss_ratio = len(wins) / len(losses)
            median_win = wins.median()
            median_loss = abs(losses.median())
            median_payoff_ratio = median_win / median_loss if median_loss > 0 else float('inf')
            
            # Risk-adjusted payoff (Sharpe-like ratio)
            risk_adjusted_payoff = avg_win / wins.std() if wins.std() > 0 else 0
            
            return {
                'payoff_ratio': payoff_ratio,
                'payoff_ratio_ci': payoff_ci,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'win_ci': win_ci,
                'loss_ci': loss_ci,
                'median_payoff_ratio': median_payoff_ratio,
                'median_win': median_win,
                'median_loss': median_loss,
                'win_loss_ratio': win_loss_ratio,
                'risk_adjusted_payoff': risk_adjusted_payoff,
                'total_trades': len(returns),
                'winning_trades': len(wins),
                'losing_trades': len(losses),
                'largest_win': wins.max(),
                'largest_loss': abs(losses.min()),
                'status': 'valid'
            }
            
        except Exception as e:
            logger.error(f"Error calculating payoff ratio: {e}")
            return self._default_payoff_result('error')
    
    def _remove_outliers(self, returns: pd.Series) -> pd.Series:
        """Remove statistical outliers using z-score method"""
        z_scores = np.abs(stats.zscore(returns))
        return returns[z_scores < self.config.PAYOFF_OUTLIER_THRESHOLD]
    
    def _bootstrap_confidence_interval(self, data: pd.Series, n_bootstrap: int = 1000) -> Tuple[float, float]:
        """Calculate bootstrap confidence interval"""
        try:
            bootstrap_means = []
            n_samples = len(data)
            
            np.random.seed(self.config.MC_SEED)
            for _ in range(n_bootstrap):
                bootstrap_sample = np.random.choice(data, size=n_samples, replace=True)
                bootstrap_means.append(np.mean(bootstrap_sample))
            
            alpha = 1 - self.config.PAYOFF_CONFIDENCE_INTERVAL
            lower = np.percentile(bootstrap_means, (alpha/2) * 100)
            upper = np.percentile(bootstrap_means, (1 - alpha/2) * 100)
            
            return (lower, upper)
            
        except Exception:
            return (data.mean(), data.mean())
    
    def _calculate_payoff_ratio_ci(self, wins: pd.Series, losses: pd.Series) -> Tuple[float, float]:
        """Calculate payoff ratio confidence interval using delta method"""
        try:
            # Simple approximation using bootstrap
            n_bootstrap = 1000
            payoff_ratios = []
            
            np.random.seed(self.config.MC_SEED)
            for _ in range(n_bootstrap):
                win_sample = np.random.choice(wins, size=len(wins), replace=True)
                loss_sample = np.random.choice(losses, size=len(losses), replace=True)
                
                avg_win = np.mean(win_sample)
                avg_loss = abs(np.mean(loss_sample))
                
                if avg_loss > 0:
                    payoff_ratios.append(avg_win / avg_loss)
            
            if payoff_ratios:
                alpha = 1 - self.config.PAYOFF_CONFIDENCE_INTERVAL
                lower = np.percentile(payoff_ratios, (alpha/2) * 100)
                upper = np.percentile(payoff_ratios, (1 - alpha/2) * 100)
                return (lower, upper)
            else:
                return (1.0, 1.0)
                
        except Exception:
            return (1.0, 1.0)
    
    def _default_payoff_result(self, status: str) -> Dict:
        """Return default payoff result for edge cases"""
        return {
            'payoff_ratio': 1.0,
            'payoff_ratio_ci': (0.8, 1.2),
            'avg_win': 0.01,
            'avg_loss': 0.01,
            'win_ci': (0.005, 0.015),
            'loss_ci': (0.005, 0.015),
            'median_payoff_ratio': 1.0,
            'median_win': 0.01,
            'median_loss': 0.01,
            'win_loss_ratio': 1.0,
            'risk_adjusted_payoff': 0.0,
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'largest_win': 0.0,
            'largest_loss': 0.0,
            'status': status
        }

class KellyCalculator:
    """Core Kelly Criterion calculation engine"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def calculate_kelly_fraction(self, win_rate: float, payoff_ratio: float,
                                edge_case_handling: bool = True) -> Dict:
        """
        Calculate Kelly fraction using the classical formula: f* = (bp - q) / b
        
        Parameters
        ----------
        win_rate : float
            Probability of winning (p)
        payoff_ratio : float
            Ratio of average win to average loss (b)
        edge_case_handling : bool
            Enable edge case handling and safety checks
            
        Returns
        -------
        Dict
            Kelly calculation results with safety analysis
        """
        try:
            # Validate inputs
            if not (0 <= win_rate <= 1):
                raise ValueError(f"Win rate must be between 0 and 1, got {win_rate}")
            
            if payoff_ratio <= 0:
                raise ValueError(f"Payoff ratio must be positive, got {payoff_ratio}")
            
            # Kelly formula components
            p = win_rate  # Probability of winning
            q = 1 - p     # Probability of losing
            b = payoff_ratio  # Payoff ratio (odds)
            
            # Calculate Kelly fraction: f* = (bp - q) / b
            kelly_numerator = (b * p) - q
            kelly_fraction = kelly_numerator / b
            
            # Edge case handling
            warnings = []
            recommendations = []
            
            if edge_case_handling:
                # Check for negative Kelly (no edge)
                if kelly_fraction <= 0:
                    warnings.append("Negative Kelly fraction - no statistical edge")
                    recommendations.append("Do not trade - negative expected value")
                
                # Check for Kelly cliff (very high Kelly)
                if kelly_fraction > self.config.KELLY_CLIFF_THRESHOLD:
                    warnings.append(f"Kelly fraction exceeds cliff threshold ({self.config.KELLY_CLIFF_THRESHOLD})")
                    recommendations.append("Consider fractional Kelly to reduce risk")
                
                # Check for unrealistic payoff ratio
                if payoff_ratio > 10:
                    warnings.append("Extremely high payoff ratio - verify data quality")
                
                # Check for win rate near 50%
                if 0.48 <= win_rate <= 0.52:
                    warnings.append("Win rate close to 50% - edge may not be statistically significant")
            
            # Apply maximum Kelly constraint
            constrained_kelly = min(kelly_fraction, self.config.FULL_KELLY_MAX)
            was_constrained = constrained_kelly < kelly_fraction
            
            if was_constrained:
                warnings.append(f"Kelly fraction constrained to maximum {self.config.FULL_KELLY_MAX}")
            
            # Calculate expected growth rate (log wealth)
            if kelly_fraction > 0:
                expected_growth = p * np.log(1 + b * kelly_fraction) + q * np.log(1 - kelly_fraction)
            else:
                expected_growth = 0
            
            # Risk metrics
            variance_growth = self._calculate_growth_variance(p, b, kelly_fraction)
            
            return {
                'kelly_fraction': kelly_fraction,
                'constrained_kelly': constrained_kelly,
                'was_constrained': was_constrained,
                'win_rate': win_rate,
                'payoff_ratio': payoff_ratio,
                'expected_growth': expected_growth,
                'variance_growth': variance_growth,
                'kelly_numerator': kelly_numerator,
                'warnings': warnings,
                'recommendations': recommendations,
                'status': 'valid' if kelly_fraction > 0 else 'negative_edge'
            }
            
        except Exception as e:
            logger.error(f"Error calculating Kelly fraction: {e}")
            return {
                'kelly_fraction': 0.0,
                'constrained_kelly': 0.0,
                'was_constrained': False,
                'win_rate': win_rate,
                'payoff_ratio': payoff_ratio,
                'expected_growth': 0.0,
                'variance_growth': 0.0,
                'kelly_numerator': 0.0,
                'warnings': ['Calculation error'],
                'recommendations': ['Manual review required'],
                'status': 'error'
            }
    
    def calculate_fractional_kelly(self, kelly_fraction: float, 
                                 fractions: List[float] = None) -> Dict:
        """
        Calculate fractional Kelly allocations for conservative sizing
        
        Parameters
        ----------
        kelly_fraction : float
            Full Kelly fraction
        fractions : List[float], optional
            List of fractional multipliers
            
        Returns
        -------
        Dict
            Fractional Kelly allocations and analysis
        """
        try:
            if fractions is None:
                fractions = self.config.FRACTIONAL_KELLY_FRACTIONS
            
            fractional_kellys = {}
            
            for fraction in fractions:
                fractional_kelly = kelly_fraction * fraction
                
                # Apply position size constraints
                constrained_fractional = max(
                    self.config.MIN_POSITION_SIZE,
                    min(fractional_kelly, self.config.MAX_SINGLE_POSITION)
                )
                
                fractional_kellys[f"kelly_{fraction}"] = {
                    'fraction': fraction,
                    'raw_allocation': fractional_kelly,
                    'constrained_allocation': constrained_fractional,
                    'was_constrained': constrained_fractional != fractional_kelly
                }
            
            # Recommended fractional Kelly (default)
            recommended_fraction = self.config.DEFAULT_KELLY_FRACTION
            recommended_kelly = kelly_fraction * recommended_fraction
            recommended_constrained = max(
                self.config.MIN_POSITION_SIZE,
                min(recommended_kelly, self.config.MAX_SINGLE_POSITION)
            )
            
            return {
                'full_kelly': kelly_fraction,
                'fractional_kellys': fractional_kellys,
                'recommended_fraction': recommended_fraction,
                'recommended_kelly': recommended_constrained,
                'fractions_tested': fractions
            }
            
        except Exception as e:
            logger.error(f"Error calculating fractional Kelly: {e}")
            return {
                'full_kelly': kelly_fraction,
                'fractional_kellys': {},
                'recommended_fraction': 0.5,
                'recommended_kelly': 0.0,
                'fractions_tested': []
            }
    
    def _calculate_growth_variance(self, p: float, b: float, f: float) -> float:
        """Calculate variance of logarithmic growth rate"""
        try:
            if f <= 0 or f >= 1:
                return float('inf')
            
            # E[log(1 + return)]
            expected_log_return = p * np.log(1 + b * f) + (1 - p) * np.log(1 - f)
            
            # E[log(1 + return)^2]
            expected_log_return_squared = p * (np.log(1 + b * f))**2 + (1 - p) * (np.log(1 - f))**2
            
            # Var[log(1 + return)] = E[X^2] - E[X]^2
            variance = expected_log_return_squared - expected_log_return**2
            
            return variance
            
        except Exception:
            return float('inf')

class MultiAssetKellyOptimizer:
    """Multi-asset Kelly optimization for portfolio allocation"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def optimize_portfolio_kelly(self, returns_data: pd.DataFrame,
                               win_rates: Dict[str, float],
                               payoff_ratios: Dict[str, float],
                               correlation_matrix: pd.DataFrame = None) -> Dict:
        """
        Optimize Kelly allocations across multiple assets considering correlations
        
        Parameters
        ----------
        returns_data : pd.DataFrame
            Historical returns for each asset
        win_rates : Dict[str, float]
            Win rates for each asset
        payoff_ratios : Dict[str, float]
            Payoff ratios for each asset
        correlation_matrix : pd.DataFrame, optional
            Asset correlation matrix
            
        Returns
        -------
        Dict
            Multi-asset Kelly optimization results
        """
        try:
            assets = list(returns_data.columns)
            n_assets = len(assets)
            
            if n_assets == 0:
                return {'status': 'no_assets'}
            
            # Calculate individual Kelly fractions
            individual_kellys = {}
            kelly_calc = KellyCalculator(self.config)
            
            for asset in assets:
                if asset in win_rates and asset in payoff_ratios:
                    kelly_result = kelly_calc.calculate_kelly_fraction(
                        win_rates[asset], payoff_ratios[asset]
                    )
                    individual_kellys[asset] = kelly_result['constrained_kelly']
                else:
                    individual_kellys[asset] = 0.0
            
            # If only one asset, return individual Kelly
            if n_assets == 1:
                asset = assets[0]
                return {
                    'optimal_allocations': {asset: individual_kellys[asset]},
                    'individual_kellys': individual_kellys,
                    'total_kelly': individual_kellys[asset],
                    'diversification_benefit': 0.0,
                    'status': 'single_asset'
                }
            
            # Calculate or estimate correlation matrix
            if correlation_matrix is None:
                correlation_matrix = returns_data.corr()
            
            # Multi-asset optimization
            optimal_allocations = self._optimize_multi_asset_kelly(
                assets, individual_kellys, correlation_matrix, returns_data
            )
            
            # Calculate total Kelly heat
            total_kelly = sum(optimal_allocations.values())
            
            # Apply portfolio heat constraint
            if total_kelly > self.config.MAX_PORTFOLIO_HEAT:
                scaling_factor = self.config.MAX_PORTFOLIO_HEAT / total_kelly
                optimal_allocations = {
                    asset: allocation * scaling_factor 
                    for asset, allocation in optimal_allocations.items()
                }
                total_kelly = self.config.MAX_PORTFOLIO_HEAT
            
            # Calculate diversification benefit
            sum_individual_kellys = sum(individual_kellys.values())
            diversification_benefit = (sum_individual_kellys - total_kelly) / sum_individual_kellys if sum_individual_kellys > 0 else 0
            
            return {
                'optimal_allocations': optimal_allocations,
                'individual_kellys': individual_kellys,
                'total_kelly': total_kelly,
                'diversification_benefit': diversification_benefit,
                'correlation_matrix': correlation_matrix,
                'status': 'optimized'
            }
            
        except Exception as e:
            logger.error(f"Error in multi-asset Kelly optimization: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _optimize_multi_asset_kelly(self, assets: List[str], 
                                  individual_kellys: Dict[str, float],
                                  correlation_matrix: pd.DataFrame,
                                  returns_data: pd.DataFrame) -> Dict[str, float]:
        """Optimize multi-asset Kelly using quadratic programming"""
        try:
            n_assets = len(assets)
            
            # Convert to arrays for optimization
            kelly_vector = np.array([individual_kellys[asset] for asset in assets])
            
            # Covariance matrix from correlations and volatilities
            volatilities = returns_data.std().values
            cov_matrix = np.outer(volatilities, volatilities) * correlation_matrix.values
            
            # Objective function: maximize expected growth while minimizing risk
            def objective(weights):
                portfolio_kelly = np.sum(weights)
                portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
                
                # Expected growth approximation
                expected_growth = np.sum(weights * kelly_vector * 0.1)  # Scale factor
                
                # Risk penalty
                risk_penalty = 0.5 * portfolio_variance
                
                # Maximize expected growth minus risk penalty
                return -(expected_growth - risk_penalty)
            
            # Constraints
            constraints = [
                {'type': 'ineq', 'fun': lambda x: self.config.MAX_PORTFOLIO_HEAT - np.sum(x)},  # Total Kelly <= max
                {'type': 'ineq', 'fun': lambda x: x},  # Non-negative weights
            ]
            
            # Bounds for individual positions
            bounds = [(0, min(individual_kellys[asset], self.config.MAX_SINGLE_POSITION)) 
                     for asset in assets]
            
            # Initial guess: proportional to individual Kellys
            x0 = kelly_vector * 0.5  # Start with half Kelly
            
            # Optimize
            result = optimize.minimize(
                objective, x0, method='SLSQP', bounds=bounds, constraints=constraints
            )
            
            if result.success:
                optimal_weights = result.x
                return {asset: weight for asset, weight in zip(assets, optimal_weights)}
            else:
                # Fallback: proportional allocation with scaling
                total_kelly = sum(individual_kellys.values())
                if total_kelly > self.config.MAX_PORTFOLIO_HEAT:
                    scale = self.config.MAX_PORTFOLIO_HEAT / total_kelly
                    return {asset: kelly * scale for asset, kelly in individual_kellys.items()}
                else:
                    return individual_kellys.copy()
                    
        except Exception as e:
            logger.error(f"Error in multi-asset Kelly optimization: {e}")
            # Return scaled individual Kellys as fallback
            total_kelly = sum(individual_kellys.values())
            if total_kelly > self.config.MAX_PORTFOLIO_HEAT:
                scale = self.config.MAX_PORTFOLIO_HEAT / total_kelly
                return {asset: kelly * scale for asset, kelly in individual_kellys.items()}
            else:
                return individual_kellys.copy()

class DynamicKellyManager:
    """Dynamic Kelly adjustment based on market conditions and performance"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        self.volatility_regime = 'normal'
        self.drawdown_state = 'normal'
        
    def adjust_kelly_for_regime(self, base_kelly: float, 
                              market_volatility: float = None,
                              portfolio_drawdown: float = None,
                              recent_performance: pd.Series = None) -> Dict:
        """
        Adjust Kelly fraction based on market regime and portfolio performance
        
        Parameters
        ----------
        base_kelly : float
            Base Kelly fraction to adjust
        market_volatility : float, optional
            Current market volatility (e.g., VIX level)
        portfolio_drawdown : float, optional
            Current portfolio drawdown
        recent_performance : pd.Series, optional
            Recent portfolio returns
            
        Returns
        -------
        Dict
            Regime-adjusted Kelly allocation
        """
        try:
            adjustments = []
            adjusted_kelly = base_kelly
            
            # Volatility regime adjustment
            if market_volatility is not None:
                vol_adjustment = self._calculate_volatility_adjustment(market_volatility)
                adjusted_kelly *= vol_adjustment['multiplier']
                adjustments.append(vol_adjustment)
            
            # Drawdown adjustment
            if portfolio_drawdown is not None:
                dd_adjustment = self._calculate_drawdown_adjustment(portfolio_drawdown)
                adjusted_kelly *= dd_adjustment['multiplier']
                adjustments.append(dd_adjustment)
            
            # Performance-based adjustment
            if recent_performance is not None:
                perf_adjustment = self._calculate_performance_adjustment(recent_performance)
                adjusted_kelly *= perf_adjustment['multiplier']
                adjustments.append(perf_adjustment)
            
            # Apply final constraints
            final_kelly = max(
                self.config.MIN_POSITION_SIZE,
                min(adjusted_kelly, self.config.MAX_SINGLE_POSITION)
            )
            
            return {
                'base_kelly': base_kelly,
                'adjusted_kelly': adjusted_kelly,
                'final_kelly': final_kelly,
                'adjustments': adjustments,
                'total_adjustment': final_kelly / base_kelly if base_kelly > 0 else 1.0
            }
            
        except Exception as e:
            logger.error(f"Error adjusting Kelly for regime: {e}")
            return {
                'base_kelly': base_kelly,
                'adjusted_kelly': base_kelly,
                'final_kelly': base_kelly,
                'adjustments': [],
                'total_adjustment': 1.0
            }
    
    def _calculate_volatility_adjustment(self, market_volatility: float) -> Dict:
        """Calculate volatility-based Kelly adjustment"""
        try:
            # Assume normal volatility around 20, high volatility > 30
            if market_volatility > 30:
                self.volatility_regime = 'high'
                multiplier = 0.6  # Reduce Kelly by 40% in high vol
                reason = f"High volatility regime (VIX: {market_volatility:.1f})"
            elif market_volatility > 25:
                self.volatility_regime = 'elevated'
                multiplier = 0.8  # Reduce Kelly by 20% in elevated vol
                reason = f"Elevated volatility regime (VIX: {market_volatility:.1f})"
            elif market_volatility < 15:
                self.volatility_regime = 'low'
                multiplier = 1.1  # Slightly increase Kelly in low vol
                reason = f"Low volatility regime (VIX: {market_volatility:.1f})"
            else:
                self.volatility_regime = 'normal'
                multiplier = 1.0  # No adjustment
                reason = f"Normal volatility regime (VIX: {market_volatility:.1f})"
            
            return {
                'type': 'volatility',
                'regime': self.volatility_regime,
                'multiplier': multiplier,
                'reason': reason,
                'volatility_level': market_volatility
            }
            
        except Exception:
            return {
                'type': 'volatility',
                'regime': 'normal',
                'multiplier': 1.0,
                'reason': 'Volatility adjustment error',
                'volatility_level': market_volatility
            }
    
    def _calculate_drawdown_adjustment(self, portfolio_drawdown: float) -> Dict:
        """Calculate drawdown-based Kelly adjustment"""
        try:
            # portfolio_drawdown should be negative (e.g., -0.05 for 5% drawdown)
            abs_drawdown = abs(portfolio_drawdown)
            
            if abs_drawdown > self.config.MAX_DRAWDOWN_THRESHOLD:
                self.drawdown_state = 'severe'
                multiplier = self.config.DRAWDOWN_REDUCTION_FACTOR
                reason = f"Severe drawdown ({abs_drawdown:.1%}) - reducing position sizes"
            elif abs_drawdown > self.config.MAX_DRAWDOWN_THRESHOLD * 0.5:
                self.drawdown_state = 'moderate'
                multiplier = 0.75  # Moderate reduction
                reason = f"Moderate drawdown ({abs_drawdown:.1%}) - reducing position sizes"
            else:
                self.drawdown_state = 'normal'
                multiplier = 1.0  # No adjustment
                reason = f"Normal drawdown level ({abs_drawdown:.1%})"
            
            return {
                'type': 'drawdown',
                'state': self.drawdown_state,
                'multiplier': multiplier,
                'reason': reason,
                'drawdown_level': portfolio_drawdown
            }
            
        except Exception:
            return {
                'type': 'drawdown',
                'state': 'normal',
                'multiplier': 1.0,
                'reason': 'Drawdown adjustment error',
                'drawdown_level': portfolio_drawdown
            }
    
    def _calculate_performance_adjustment(self, recent_performance: pd.Series) -> Dict:
        """Calculate performance-based Kelly adjustment"""
        try:
            if len(recent_performance) < 10:
                return {
                    'type': 'performance',
                    'multiplier': 1.0,
                    'reason': 'Insufficient performance data'
                }
            
            # Calculate recent Sharpe ratio (annualized)
            returns_mean = recent_performance.mean() * 252
            returns_std = recent_performance.std() * np.sqrt(252)
            sharpe_ratio = returns_mean / returns_std if returns_std > 0 else 0
            
            # Calculate hit rate (percentage of positive days)
            hit_rate = (recent_performance > 0).mean()
            
            # Adjustment based on recent performance
            if sharpe_ratio > 1.5 and hit_rate > 0.6:
                multiplier = 1.2  # Increase Kelly for good performance
                reason = f"Strong recent performance (Sharpe: {sharpe_ratio:.2f}, Hit rate: {hit_rate:.1%})"
            elif sharpe_ratio < 0 or hit_rate < 0.4:
                multiplier = 0.7  # Reduce Kelly for poor performance
                reason = f"Weak recent performance (Sharpe: {sharpe_ratio:.2f}, Hit rate: {hit_rate:.1%})"
            else:
                multiplier = 1.0  # No adjustment
                reason = f"Normal recent performance (Sharpe: {sharpe_ratio:.2f}, Hit rate: {hit_rate:.1%})"
            
            return {
                'type': 'performance',
                'multiplier': multiplier,
                'reason': reason,
                'sharpe_ratio': sharpe_ratio,
                'hit_rate': hit_rate
            }
            
        except Exception:
            return {
                'type': 'performance',
                'multiplier': 1.0,
                'reason': 'Performance adjustment error'
            }

class KellyHeatMapGenerator:
    """Generate Kelly heat maps and sensitivity analysis"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def generate_kelly_heat_map(self, win_rate_range: Tuple[float, float] = None,
                              payoff_ratio_range: Tuple[float, float] = None,
                              resolution: int = None) -> Dict:
        """
        Generate Kelly fraction heat map across win rate and payoff ratio ranges
        
        Parameters
        ----------
        win_rate_range : Tuple[float, float], optional
            Range of win rates to analyze
        payoff_ratio_range : Tuple[float, float], optional
            Range of payoff ratios to analyze
        resolution : int, optional
            Number of points in each dimension
            
        Returns
        -------
        Dict
            Heat map data and analysis
        """
        try:
            # Set defaults
            if win_rate_range is None:
                win_rate_range = self.config.WIN_RATE_RANGE
            if payoff_ratio_range is None:
                payoff_ratio_range = self.config.PAYOFF_RATIO_RANGE
            if resolution is None:
                resolution = self.config.HEAT_MAP_RESOLUTION
            
            # Generate parameter grids
            win_rates = np.linspace(win_rate_range[0], win_rate_range[1], resolution)
            payoff_ratios = np.linspace(payoff_ratio_range[0], payoff_ratio_range[1], resolution)
            
            # Initialize Kelly calculator
            kelly_calc = KellyCalculator(self.config)
            
            # Calculate Kelly fractions for each combination
            kelly_matrix = np.zeros((resolution, resolution))
            expected_growth_matrix = np.zeros((resolution, resolution))
            
            for i, win_rate in enumerate(win_rates):
                for j, payoff_ratio in enumerate(payoff_ratios):
                    kelly_result = kelly_calc.calculate_kelly_fraction(
                        win_rate, payoff_ratio, edge_case_handling=False
                    )
                    kelly_matrix[i, j] = kelly_result['kelly_fraction']
                    expected_growth_matrix[i, j] = kelly_result['expected_growth']
            
            # Find optimal points
            max_kelly_idx = np.unravel_index(np.argmax(kelly_matrix), kelly_matrix.shape)
            max_growth_idx = np.unravel_index(np.argmax(expected_growth_matrix), expected_growth_matrix.shape)
            
            optimal_kelly_point = {
                'win_rate': win_rates[max_kelly_idx[0]],
                'payoff_ratio': payoff_ratios[max_kelly_idx[1]],
                'kelly_fraction': kelly_matrix[max_kelly_idx]
            }
            
            optimal_growth_point = {
                'win_rate': win_rates[max_growth_idx[0]],
                'payoff_ratio': payoff_ratios[max_growth_idx[1]],
                'expected_growth': expected_growth_matrix[max_growth_idx]
            }
            
            return {
                'kelly_matrix': kelly_matrix,
                'expected_growth_matrix': expected_growth_matrix,
                'win_rates': win_rates,
                'payoff_ratios': payoff_ratios,
                'win_rate_range': win_rate_range,
                'payoff_ratio_range': payoff_ratio_range,
                'resolution': resolution,
                'optimal_kelly_point': optimal_kelly_point,
                'optimal_growth_point': optimal_growth_point
            }
            
        except Exception as e:
            logger.error(f"Error generating Kelly heat map: {e}")
            return {}
    
    def analyze_parameter_sensitivity(self, base_win_rate: float, 
                                    base_payoff_ratio: float,
                                    perturbation_range: float = 0.1) -> Dict:
        """
        Analyze sensitivity of Kelly fraction to parameter changes
        
        Parameters
        ----------
        base_win_rate : float
            Base win rate for sensitivity analysis
        base_payoff_ratio : float
            Base payoff ratio for sensitivity analysis
        perturbation_range : float
            Range of perturbation (±)
            
        Returns
        -------
        Dict
            Sensitivity analysis results
        """
        try:
            kelly_calc = KellyCalculator(self.config)
            
            # Base Kelly calculation
            base_result = kelly_calc.calculate_kelly_fraction(base_win_rate, base_payoff_ratio)
            base_kelly = base_result['kelly_fraction']
            
            # Win rate sensitivity
            win_rate_perturbations = np.linspace(
                max(0.01, base_win_rate - perturbation_range),
                min(0.99, base_win_rate + perturbation_range),
                21
            )
            
            win_rate_kellys = []
            for wr in win_rate_perturbations:
                result = kelly_calc.calculate_kelly_fraction(wr, base_payoff_ratio)
                win_rate_kellys.append(result['kelly_fraction'])
            
            # Payoff ratio sensitivity
            payoff_ratio_perturbations = np.linspace(
                max(0.1, base_payoff_ratio - perturbation_range),
                base_payoff_ratio + perturbation_range,
                21
            )
            
            payoff_ratio_kellys = []
            for pr in payoff_ratio_perturbations:
                result = kelly_calc.calculate_kelly_fraction(base_win_rate, pr)
                payoff_ratio_kellys.append(result['kelly_fraction'])
            
            # Calculate sensitivities (partial derivatives)
            win_rate_sensitivity = np.gradient(win_rate_kellys, win_rate_perturbations)
            payoff_sensitivity = np.gradient(payoff_ratio_kellys, payoff_ratio_perturbations)
            
            # Find sensitivity at base point
            base_idx_wr = len(win_rate_perturbations) // 2
            base_idx_pr = len(payoff_ratio_perturbations) // 2
            
            return {
                'base_win_rate': base_win_rate,
                'base_payoff_ratio': base_payoff_ratio,
                'base_kelly': base_kelly,
                'win_rate_perturbations': win_rate_perturbations,
                'win_rate_kellys': win_rate_kellys,
                'payoff_ratio_perturbations': payoff_ratio_perturbations,
                'payoff_ratio_kellys': payoff_ratio_kellys,
                'win_rate_sensitivity': win_rate_sensitivity[base_idx_wr],
                'payoff_ratio_sensitivity': payoff_sensitivity[base_idx_pr],
                'perturbation_range': perturbation_range
            }
            
        except Exception as e:
            logger.error(f"Error in sensitivity analysis: {e}")
            return {}

class MonteCarloKellyValidator:
    """Monte Carlo validation and simulation of Kelly strategy performance"""
    
    def __init__(self, config: KellyConfig):
        self.config = config
        
    def validate_kelly_strategy(self, win_rate: float, payoff_ratio: float,
                              kelly_fraction: float, n_simulations: int = None,
                              n_trades: int = 252) -> Dict:
        """
        Validate Kelly strategy using Monte Carlo simulation
        
        Parameters
        ----------
        win_rate : float
            Win rate for simulation
        payoff_ratio : float
            Payoff ratio for simulation
        kelly_fraction : float
            Kelly fraction to test
        n_simulations : int, optional
            Number of Monte Carlo simulations
        n_trades : int
            Number of trades per simulation
            
        Returns
        -------
        Dict
            Monte Carlo validation results
        """
        try:
            if n_simulations is None:
                n_simulations = self.config.MC_SIMULATIONS
            
            np.random.seed(self.config.MC_SEED)
            
            # Run simulations
            final_wealths = []
            max_drawdowns = []
            
            for _ in range(n_simulations):
                wealth_path = self._simulate_kelly_path(
                    win_rate, payoff_ratio, kelly_fraction, n_trades
                )
                
                final_wealths.append(wealth_path[-1])
                max_drawdowns.append(self._calculate_max_drawdown(wealth_path))
            
            final_wealths = np.array(final_wealths)
            max_drawdowns = np.array(max_drawdowns)
            
            # Calculate statistics
            results = {
                'n_simulations': n_simulations,
                'n_trades': n_trades,
                'kelly_fraction': kelly_fraction,
                'win_rate': win_rate,
                'payoff_ratio': payoff_ratio,
                
                # Final wealth statistics
                'mean_final_wealth': final_wealths.mean(),
                'median_final_wealth': np.median(final_wealths),
                'std_final_wealth': final_wealths.std(),
                'min_final_wealth': final_wealths.min(),
                'max_final_wealth': final_wealths.max(),
                
                # Drawdown statistics
                'mean_max_drawdown': max_drawdowns.mean(),
                'median_max_drawdown': np.median(max_drawdowns),
                'worst_max_drawdown': max_drawdowns.max(),
                
                # Risk metrics
                'probability_of_loss': (final_wealths < 1.0).mean(),
                'probability_of_ruin': (final_wealths < 0.1).mean(),  # 90% loss
                
                # Percentile analysis
                'wealth_percentiles': {},
                'drawdown_percentiles': {}
            }
            
            # Calculate percentiles
            for confidence in self.config.MC_CONFIDENCE_LEVELS:
                percentile = confidence * 100
                results['wealth_percentiles'][f'p{percentile}'] = np.percentile(final_wealths, percentile)
                results['drawdown_percentiles'][f'p{percentile}'] = np.percentile(max_drawdowns, 100 - percentile)
            
            # Expected growth rate
            log_returns = np.log(final_wealths)
            results['expected_log_growth'] = log_returns.mean() / n_trades
            results['volatility_log_growth'] = log_returns.std() / np.sqrt(n_trades)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in Monte Carlo validation: {e}")
            return {}
    
    def compare_kelly_vs_fixed(self, win_rate: float, payoff_ratio: float,
                             fixed_fractions: List[float] = None,
                             n_simulations: int = None) -> Dict:
        """
        Compare Kelly strategy vs fixed percentage allocations
        
        Parameters
        ----------
        win_rate : float
            Win rate for comparison
        payoff_ratio : float
            Payoff ratio for comparison
        fixed_fractions : List[float], optional
            Fixed fractions to compare against
        n_simulations : int, optional
            Number of simulations
            
        Returns
        -------
        Dict
            Comparison results
        """
        try:
            if fixed_fractions is None:
                fixed_fractions = [0.05, 0.10, 0.15, 0.20, 0.25]
            
            # Calculate optimal Kelly
            kelly_calc = KellyCalculator(self.config)
            kelly_result = kelly_calc.calculate_kelly_fraction(win_rate, payoff_ratio)
            optimal_kelly = kelly_result['constrained_kelly']
            
            # Test different fractions
            test_fractions = fixed_fractions + [optimal_kelly]
            results = {}
            
            for fraction in test_fractions:
                if fraction <= 0:
                    continue
                    
                validation_result = self.validate_kelly_strategy(
                    win_rate, payoff_ratio, fraction, n_simulations
                )
                
                strategy_name = 'optimal_kelly' if fraction == optimal_kelly else f'fixed_{fraction:.2f}'
                results[strategy_name] = validation_result
            
            # Compare performance metrics
            comparison = self._create_performance_comparison(results)
            
            return {
                'win_rate': win_rate,
                'payoff_ratio': payoff_ratio,
                'optimal_kelly': optimal_kelly,
                'strategy_results': results,
                'performance_comparison': comparison
            }
            
        except Exception as e:
            logger.error(f"Error comparing Kelly vs fixed: {e}")
            return {}
    
    def _simulate_kelly_path(self, win_rate: float, payoff_ratio: float,
                           kelly_fraction: float, n_trades: int) -> np.ndarray:
        """Simulate single Kelly strategy wealth path"""
        wealth = 1.0
        wealth_path = [wealth]
        
        for _ in range(n_trades):
            # Generate random outcome
            is_win = np.random.random() < win_rate
            
            if is_win:
                # Win: gain payoff_ratio * bet_size
                return_rate = payoff_ratio * kelly_fraction
            else:
                # Loss: lose bet_size
                return_rate = -kelly_fraction
            
            # Apply transaction costs
            transaction_cost = self.config.TRANSACTION_COST_BPS / 10000
            return_rate -= transaction_cost
            
            # Update wealth
            wealth *= (1 + return_rate)
            wealth = max(0, wealth)  # Prevent negative wealth
            wealth_path.append(wealth)
        
        return np.array(wealth_path)
    
    def _calculate_max_drawdown(self, wealth_path: np.ndarray) -> float:
        """Calculate maximum drawdown from wealth path"""
        peak = wealth_path[0]
        max_dd = 0
        
        for wealth in wealth_path:
            if wealth > peak:
                peak = wealth
            
            drawdown = (peak - wealth) / peak
            max_dd = max(max_dd, drawdown)
        
        return max_dd
    
    def _create_performance_comparison(self, results: Dict) -> Dict:
        """Create performance comparison table"""
        comparison_metrics = [
            'mean_final_wealth',
            'median_final_wealth', 
            'probability_of_loss',
            'mean_max_drawdown',
            'expected_log_growth'
        ]
        
        comparison = {}
        for metric in comparison_metrics:
            comparison[metric] = {}
            for strategy, result in results.items():
                comparison[metric][strategy] = result.get(metric, 0)
        
        # Find best strategy for each metric
        best_strategies = {}
        for metric in comparison_metrics:
            if metric in ['probability_of_loss', 'mean_max_drawdown']:
                # Lower is better
                best_strategy = min(comparison[metric].items(), key=lambda x: x[1])
            else:
                # Higher is better
                best_strategy = max(comparison[metric].items(), key=lambda x: x[1])
            
            best_strategies[metric] = best_strategy[0]
        
        comparison['best_strategies'] = best_strategies
        return comparison

class KellyPositionSizer:
    """Main Kelly Criterion position sizing system orchestrator"""
    
    def __init__(self, config: KellyConfig = None):
        self.config = config or KellyConfig()
        
        # Initialize components
        self.win_rate_estimator = WinRateEstimator(self.config)
        self.payoff_analyzer = PayoffAnalyzer(self.config)
        self.kelly_calculator = KellyCalculator(self.config)
        self.multi_asset_optimizer = MultiAssetKellyOptimizer(self.config)
        self.dynamic_manager = DynamicKellyManager(self.config)
        self.heat_map_generator = KellyHeatMapGenerator(self.config)
        self.monte_carlo_validator = MonteCarloKellyValidator(self.config)
        
        logger.info("Kelly Criterion Position Sizing System initialized")
    
    def calculate_position_size(self, symbol: str, 
                              ml_probability: float = None,
                              historical_returns: pd.Series = None,
                              prediction_signals: pd.Series = None,
                              market_conditions: Dict = None) -> Dict:
        """
        Calculate optimal position size using Kelly Criterion
        
        Parameters
        ----------
        symbol : str
            Asset symbol
        ml_probability : float, optional
            ML model prediction probability
        historical_returns : pd.Series, optional
            Historical returns for the asset
        prediction_signals : pd.Series, optional
            Historical prediction signals
        market_conditions : Dict, optional
            Current market conditions
            
        Returns
        -------
        Dict
            Complete position sizing analysis
        """
        try:
            logger.info(f"Calculating Kelly position size for {symbol}")
            
            # Step 1: Estimate win rate
            win_rate_results = self._estimate_win_rate(
                ml_probability, historical_returns, prediction_signals
            )
            
            # Step 2: Calculate payoff ratio
            payoff_results = self._calculate_payoff_ratio(
                historical_returns, prediction_signals
            )
            
            # Step 3: Calculate Kelly fraction
            kelly_results = self._calculate_kelly_fraction(
                win_rate_results, payoff_results
            )
            
            # Step 4: Apply dynamic adjustments
            dynamic_results = self._apply_dynamic_adjustments(
                kelly_results, market_conditions
            )
            
            # Step 5: Generate fractional Kelly options
            fractional_results = self.kelly_calculator.calculate_fractional_kelly(
                dynamic_results['final_kelly']
            )
            
            # Step 6: Risk assessment
            risk_assessment = self._assess_position_risk(
                kelly_results, dynamic_results, symbol
            )
            
            # Compile final results
            final_results = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'win_rate_analysis': win_rate_results,
                'payoff_analysis': payoff_results,
                'kelly_calculation': kelly_results,
                'dynamic_adjustments': dynamic_results,
                'fractional_kelly_options': fractional_results,
                'risk_assessment': risk_assessment,
                'recommended_position_size': fractional_results['recommended_kelly'],
                'position_sizing_confidence': self._calculate_confidence_score(
                    win_rate_results, payoff_results, kelly_results
                )
            }
            
            logger.info(f"Kelly position size calculated for {symbol}: {fractional_results['recommended_kelly']:.3f}")
            return final_results
            
        except Exception as e:
            logger.error(f"Error calculating position size for {symbol}: {e}")
            return self._create_fallback_result(symbol, e)
    
    def optimize_portfolio_allocation(self, symbols: List[str],
                                    ml_probabilities: Dict[str, float] = None,
                                    historical_data: Dict[str, pd.Series] = None,
                                    correlation_matrix: pd.DataFrame = None) -> Dict:
        """
        Optimize Kelly allocations across a portfolio of assets
        
        Parameters
        ----------
        symbols : List[str]
            List of asset symbols
        ml_probabilities : Dict[str, float], optional
            ML prediction probabilities for each asset
        historical_data : Dict[str, pd.Series], optional
            Historical returns for each asset
        correlation_matrix : pd.DataFrame, optional
            Asset correlation matrix
            
        Returns
        -------
        Dict
            Portfolio Kelly optimization results
        """
        try:
            logger.info(f"Optimizing portfolio Kelly allocation for {len(symbols)} assets")
            
            # Calculate individual Kelly fractions
            individual_kellys = {}
            win_rates = {}
            payoff_ratios = {}
            
            for symbol in symbols:
                position_result = self.calculate_position_size(
                    symbol=symbol,
                    ml_probability=ml_probabilities.get(symbol) if ml_probabilities else None,
                    historical_returns=historical_data.get(symbol) if historical_data else None
                )
                
                individual_kellys[symbol] = position_result['kelly_calculation']['constrained_kelly']
                win_rates[symbol] = position_result['win_rate_analysis'].get('final_win_rate', 0.5)
                payoff_ratios[symbol] = position_result['payoff_analysis'].get('payoff_ratio', 1.0)
            
            # Prepare returns data for optimization
            if historical_data:
                returns_df = pd.DataFrame(historical_data)
            else:
                # Create dummy returns data if not provided
                returns_df = pd.DataFrame({
                    symbol: np.random.normal(0.001, 0.02, 100) for symbol in symbols
                })
            
            # Multi-asset optimization
            portfolio_optimization = self.multi_asset_optimizer.optimize_portfolio_kelly(
                returns_df, win_rates, payoff_ratios, correlation_matrix
            )
            
            # Validate portfolio with Monte Carlo
            portfolio_validation = self._validate_portfolio_kelly(
                portfolio_optimization['optimal_allocations'], win_rates, payoff_ratios
            )
            
            return {
                'symbols': symbols,
                'individual_kellys': individual_kellys,
                'win_rates': win_rates,
                'payoff_ratios': payoff_ratios,
                'portfolio_optimization': portfolio_optimization,
                'portfolio_validation': portfolio_validation,
                'total_portfolio_heat': sum(portfolio_optimization.get('optimal_allocations', {}).values()),
                'diversification_benefit': portfolio_optimization.get('diversification_benefit', 0)
            }
            
        except Exception as e:
            logger.error(f"Error optimizing portfolio allocation: {e}")
            return {'error': str(e)}
    
    def generate_kelly_analysis_report(self, symbol: str,
                                     position_sizing_result: Dict = None) -> Dict:
        """
        Generate comprehensive Kelly analysis report
        
        Parameters
        ----------
        symbol : str
            Asset symbol
        position_sizing_result : Dict, optional
            Pre-calculated position sizing result
            
        Returns
        -------
        Dict
            Comprehensive analysis report
        """
        try:
            if position_sizing_result is None:
                position_sizing_result = self.calculate_position_size(symbol)
            
            # Extract key parameters
            kelly_calc = position_sizing_result['kelly_calculation']
            win_rate = kelly_calc.get('win_rate', 0.5)
            payoff_ratio = kelly_calc.get('payoff_ratio', 1.0)
            kelly_fraction = kelly_calc.get('kelly_fraction', 0.0)
            
            # Generate heat map
            heat_map_data = self.heat_map_generator.generate_kelly_heat_map()
            
            # Sensitivity analysis
            sensitivity_analysis = self.heat_map_generator.analyze_parameter_sensitivity(
                win_rate, payoff_ratio
            )
            
            # Monte Carlo validation
            mc_validation = self.monte_carlo_validator.validate_kelly_strategy(
                win_rate, payoff_ratio, kelly_fraction
            )
            
            # Kelly vs Fixed comparison
            kelly_comparison = self.monte_carlo_validator.compare_kelly_vs_fixed(
                win_rate, payoff_ratio
            )
            
            return {
                'symbol': symbol,
                'position_sizing_result': position_sizing_result,
                'heat_map_analysis': heat_map_data,
                'sensitivity_analysis': sensitivity_analysis,
                'monte_carlo_validation': mc_validation,
                'kelly_vs_fixed_comparison': kelly_comparison,
                'report_timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error generating Kelly analysis report: {e}")
            return {'error': str(e)}
    
    def _estimate_win_rate(self, ml_probability: float,
                          historical_returns: pd.Series,
                          prediction_signals: pd.Series) -> Dict:
        """Estimate win rate from available data sources"""
        results = {}
        
        # ML-based win rate
        if ml_probability is not None:
            ml_results = self.win_rate_estimator.estimate_ml_win_rate(
                pd.Series([ml_probability]), None
            )
            results['ml_win_rate'] = ml_results
        
        # Historical win rate
        if historical_returns is not None:
            hist_results = self.win_rate_estimator.calculate_historical_win_rate(
                historical_returns, prediction_signals
            )
            results['historical_win_rate'] = hist_results
        
        # Combine estimates
        final_win_rate = self._combine_win_rate_estimates(results)
        results['final_win_rate'] = final_win_rate
        
        return results
    
    def _calculate_payoff_ratio(self, historical_returns: pd.Series,
                               prediction_signals: pd.Series) -> Dict:
        """Calculate payoff ratio from historical data"""
        if historical_returns is not None:
            return self.payoff_analyzer.calculate_payoff_ratio(
                historical_returns, prediction_signals
            )
        else:
            # Default payoff ratio
            return self.payoff_analyzer._default_payoff_result('no_historical_data')
    
    def _calculate_kelly_fraction(self, win_rate_results: Dict,
                                 payoff_results: Dict) -> Dict:
        """Calculate Kelly fraction from win rate and payoff analysis"""
        win_rate = win_rate_results.get('final_win_rate', 0.5)
        payoff_ratio = payoff_results.get('payoff_ratio', 1.0)
        
        return self.kelly_calculator.calculate_kelly_fraction(win_rate, payoff_ratio)
    
    def _apply_dynamic_adjustments(self, kelly_results: Dict,
                                  market_conditions: Dict) -> Dict:
        """Apply dynamic Kelly adjustments based on market conditions"""
        base_kelly = kelly_results.get('constrained_kelly', 0.0)
        
        if market_conditions:
            return self.dynamic_manager.adjust_kelly_for_regime(
                base_kelly,
                market_conditions.get('volatility'),
                market_conditions.get('drawdown'),
                market_conditions.get('recent_performance')
            )
        else:
            return {
                'base_kelly': base_kelly,
                'adjusted_kelly': base_kelly,
                'final_kelly': base_kelly,
                'adjustments': [],
                'total_adjustment': 1.0
            }
    
    def _assess_position_risk(self, kelly_results: Dict,
                             dynamic_results: Dict, symbol: str) -> Dict:
        """Assess risk of the recommended position size"""
        kelly_fraction = dynamic_results.get('final_kelly', 0)
        
        risk_factors = []
        risk_level = 'LOW'
        
        # Check Kelly fraction magnitude
        if kelly_fraction > self.config.KELLY_CLIFF_THRESHOLD:
            risk_factors.append('High Kelly fraction - risk of significant losses')
            risk_level = 'HIGH'
        elif kelly_fraction > 0.20:
            risk_factors.append('Moderate Kelly fraction - monitor position closely')
            risk_level = 'MEDIUM'
        
        # Check for warnings from Kelly calculation
        kelly_warnings = kelly_results.get('warnings', [])
        if kelly_warnings:
            risk_factors.extend(kelly_warnings)
            if risk_level == 'LOW':
                risk_level = 'MEDIUM'
        
        # Check for negative Kelly
        if kelly_fraction <= 0:
            risk_factors.append('No statistical edge detected')
            risk_level = 'HIGH'
        
        return {
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'position_size': kelly_fraction,
            'max_single_position': self.config.MAX_SINGLE_POSITION,
            'within_limits': kelly_fraction <= self.config.MAX_SINGLE_POSITION,
            'recommendations': self._generate_risk_recommendations(risk_level, risk_factors)
        }
    
    def _combine_win_rate_estimates(self, results: Dict) -> float:
        """Combine multiple win rate estimates into final estimate"""
        estimates = []
        weights = []
        
        # ML estimate (if available)
        if 'ml_win_rate' in results:
            ml_data = results['ml_win_rate']
            if ml_data.get('status') == 'valid':
                estimates.append(ml_data.get('adjusted_ml_win_rate', 0.5))
                weights.append(0.6)  # Higher weight for ML estimate
        
        # Historical estimate (if available)
        if 'historical_win_rate' in results:
            hist_data = results['historical_win_rate']
            if hist_data.get('status') == 'valid':
                estimates.append(hist_data.get('win_rate', 0.5))
                weights.append(0.4)  # Lower weight for historical
        
        # Weighted average or default
        if estimates:
            total_weight = sum(weights)
            final_win_rate = sum(est * weight for est, weight in zip(estimates, weights)) / total_weight
        else:
            final_win_rate = 0.5  # Default neutral win rate
        
        return final_win_rate
    
    def _validate_portfolio_kelly(self, allocations: Dict[str, float],
                                 win_rates: Dict[str, float],
                                 payoff_ratios: Dict[str, float]) -> Dict:
        """Validate portfolio Kelly allocation using Monte Carlo"""
        try:
            # Simple portfolio simulation (equal contribution from each asset)
            if not allocations:
                return {'status': 'no_allocations'}
            
            # Use average win rate and payoff ratio for portfolio validation
            avg_win_rate = np.mean(list(win_rates.values()))
            avg_payoff_ratio = np.mean(list(payoff_ratios.values()))
            total_kelly = sum(allocations.values())
            
            return self.monte_carlo_validator.validate_kelly_strategy(
                avg_win_rate, avg_payoff_ratio, total_kelly
            )
            
        except Exception as e:
            logger.error(f"Error validating portfolio Kelly: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _calculate_confidence_score(self, win_rate_results: Dict,
                                  payoff_results: Dict,
                                  kelly_results: Dict) -> float:
        """Calculate confidence score for position sizing recommendation"""
        confidence_factors = []
        
        # Win rate confidence
        if 'historical_win_rate' in win_rate_results:
            hist_data = win_rate_results['historical_win_rate']
            if hist_data.get('total_trades', 0) >= self.config.MIN_TRADES_FOR_WINRATE:
                confidence_factors.append(0.8)  # Good historical data
            else:
                confidence_factors.append(0.4)  # Limited historical data
        
        # Payoff ratio confidence
        payoff_status = payoff_results.get('status', 'error')
        if payoff_status == 'valid':
            confidence_factors.append(0.8)
        elif payoff_status in ['insufficient_data', 'insufficient_signals']:
            confidence_factors.append(0.3)
        else:
            confidence_factors.append(0.1)
        
        # Kelly calculation confidence
        kelly_status = kelly_results.get('status', 'error')
        if kelly_status == 'valid' and not kelly_results.get('warnings', []):
            confidence_factors.append(0.9)
        elif kelly_status == 'valid':
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.2)
        
        # Overall confidence (geometric mean for conservative estimate)
        if confidence_factors:
            confidence = np.prod(confidence_factors) ** (1.0 / len(confidence_factors))
        else:
            confidence = 0.1
        
        return confidence
    
    def _generate_risk_recommendations(self, risk_level: str, risk_factors: List[str]) -> List[str]:
        """Generate risk-based recommendations"""
        recommendations = []
        
        if risk_level == 'HIGH':
            recommendations.append("Consider significantly reducing position size or avoiding this trade")
            recommendations.append("Conduct additional analysis to verify edge exists")
            
        elif risk_level == 'MEDIUM':
            recommendations.append("Use fractional Kelly (1/4 or 1/2) for conservative sizing")
            recommendations.append("Monitor position closely and be prepared to reduce size")
            
        else:  # LOW risk
            recommendations.append("Position size appears reasonable within risk parameters")
            recommendations.append("Continue monitoring for changes in market conditions")
        
        # Specific recommendations based on risk factors
        for factor in risk_factors:
            if 'High Kelly fraction' in factor:
                recommendations.append("Consider using 1/4 Kelly to reduce volatility")
            elif 'No statistical edge' in factor:
                recommendations.append("Do not take position - no positive expected value")
            elif 'negative Kelly' in factor:
                recommendations.append("Consider contrarian strategy or avoid trade entirely")
        
        return list(set(recommendations))  # Remove duplicates
    
    def _create_fallback_result(self, symbol: str, error: Exception) -> Dict:
        """Create fallback result when calculation fails"""
        return {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'win_rate_analysis': {'final_win_rate': 0.5, 'status': 'error'},
            'payoff_analysis': {'payoff_ratio': 1.0, 'status': 'error'},
            'kelly_calculation': {'kelly_fraction': 0.0, 'constrained_kelly': 0.0, 'status': 'error'},
            'dynamic_adjustments': {'final_kelly': 0.0, 'adjustments': []},
            'fractional_kelly_options': {'recommended_kelly': 0.0},
            'risk_assessment': {
                'risk_level': 'HIGH',
                'risk_factors': ['Calculation error'],
                'recommendations': ['Manual review required']
            },
            'recommended_position_size': 0.0,
            'position_sizing_confidence': 0.0,
            'error': str(error)
        }

def main():
    """Example usage of the Kelly Criterion Position Sizing System"""
    
    # Configuration
    config = KellyConfig()
    kelly_sizer = KellyPositionSizer(config)
    
    print("=" * 80)
    print("KELLY CRITERION POSITION SIZING SYSTEM")
    print("=" * 80)
    
    # Example 1: Single asset position sizing
    print("\n1. Single Asset Position Sizing Example")
    print("-" * 50)
    
    # Simulate some data for AAPL
    np.random.seed(42)
    historical_returns = pd.Series(np.random.normal(0.001, 0.02, 252))  # Daily returns
    prediction_signals = pd.Series((np.random.random(252) > 0.4).astype(int))  # 60% buy signals
    
    # Calculate position size
    result = kelly_sizer.calculate_position_size(
        symbol='AAPL',
        ml_probability=0.65,  # 65% ML confidence
        historical_returns=historical_returns,
        prediction_signals=prediction_signals
    )
    
    print(f"Symbol: {result['symbol']}")
    print(f"Recommended Position Size: {result['recommended_position_size']:.3f}")
    print(f"Confidence Score: {result['position_sizing_confidence']:.3f}")
    print(f"Risk Level: {result['risk_assessment']['risk_level']}")
    
    # Example 2: Portfolio optimization
    print("\n2. Portfolio Optimization Example")
    print("-" * 50)
    
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA']
    ml_probs = {'AAPL': 0.65, 'MSFT': 0.58, 'GOOGL': 0.62, 'TSLA': 0.72}
    
    # Generate dummy historical data
    historical_data = {}
    for symbol in symbols:
        historical_data[symbol] = pd.Series(np.random.normal(0.001, 0.02, 252))
    
    portfolio_result = kelly_sizer.optimize_portfolio_allocation(
        symbols=symbols,
        ml_probabilities=ml_probs,
        historical_data=historical_data
    )
    
    print("Optimal Portfolio Allocations:")
    allocations = portfolio_result.get('portfolio_optimization', {}).get('optimal_allocations', {})
    for symbol, allocation in allocations.items():
        print(f"  {symbol}: {allocation:.3f}")
    
    print(f"Total Portfolio Heat: {portfolio_result.get('total_portfolio_heat', 0):.3f}")
    print(f"Diversification Benefit: {portfolio_result.get('diversification_benefit', 0):.3f}")
    
    # Example 3: Comprehensive analysis report
    print("\n3. Comprehensive Kelly Analysis Report")
    print("-" * 50)
    
    analysis_report = kelly_sizer.generate_kelly_analysis_report('AAPL', result)
    
    # Monte Carlo validation results
    mc_results = analysis_report.get('monte_carlo_validation', {})
    if mc_results:
        print(f"Monte Carlo Validation (10k simulations):")
        print(f"  Mean Final Wealth: {mc_results.get('mean_final_wealth', 0):.3f}")
        print(f"  Probability of Loss: {mc_results.get('probability_of_loss', 0):.3f}")
        print(f"  Mean Max Drawdown: {mc_results.get('mean_max_drawdown', 0):.3f}")
    
    # Kelly vs Fixed comparison
    comparison = analysis_report.get('kelly_vs_fixed_comparison', {})
    if comparison:
        print(f"\nKelly vs Fixed Allocation Comparison:")
        best_strategies = comparison.get('performance_comparison', {}).get('best_strategies', {})
        for metric, strategy in best_strategies.items():
            print(f"  Best {metric}: {strategy}")
    
    print("\n" + "=" * 80)
    print("Kelly Criterion analysis completed!")
    print("=" * 80)

if __name__ == "__main__":
    main()