"""
Portfolio Risk Management System
Comprehensive VaR, CVaR, and institutional-grade risk analytics for stock portfolio management.

Features:
- Historical, Parametric, and Monte Carlo VaR
- Conditional Value at Risk (Expected Shortfall)
- Dynamic correlation analysis
- Risk decomposition and attribution
- Stress testing and scenario analysis
- Position sizing and risk budgeting
- Real-time risk monitoring

Author: Advanced Stock Predictor Risk Management Module
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf, EmpiricalCovariance
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import yfinance as yf
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional dependency - arch package for GARCH modeling
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    logger.warning("arch package not available - GARCH volatility modeling will use simple historical volatility fallback")

@dataclass
class RiskConfig:
    """Configuration class for portfolio risk management"""
    
    # VaR Configuration
    VAR_CONFIDENCE_LEVELS: List[float] = field(default_factory=lambda: [0.95, 0.99, 0.999])
    VAR_HORIZONS: List[int] = field(default_factory=lambda: [1, 5, 20])  # Days
    
    # Monte Carlo Parameters
    MC_SIMULATIONS: int = 10000
    MC_SEED: int = 42
    
    # Portfolio Parameters
    MAX_POSITION_SIZE: float = 0.10  # 10% maximum single position
    MIN_POSITION_SIZE: float = 0.001  # 0.1% minimum position
    REBALANCE_THRESHOLD: float = 0.05  # 5% drift threshold
    
    # Risk Limits
    PORTFOLIO_VAR_LIMIT: float = 0.02  # 2% daily VaR limit
    SECTOR_CONCENTRATION_LIMIT: float = 0.25  # 25% sector limit
    MAX_SECTOR_WEIGHT: float = 0.25  # Max allowed weight per sector
    CORRELATION_THRESHOLD: float = 0.7  # High correlation threshold
    
    # Volatility Forecasting
    EWMA_LAMBDA: float = 0.94  # RiskMetrics standard
    GARCH_P: int = 1
    GARCH_Q: int = 1
    
    # Data Parameters
    LOOKBACK_PERIOD: int = 252  # Trading days
    MIN_OBSERVATIONS: int = 60  # Minimum for calculations
    
    # Stress Testing
    # Rebalancing / Costs
    MAX_TURNOVER: float = 0.20  # Max 20% turnover per rebalance
    TRANSACTION_COST_BPS: float = 10.0  # 10 bps per round-trip estimate
    STRESS_SCENARIOS: Dict = field(default_factory=lambda: {
        'market_crash': {'equity_shock': -0.20, 'vol_multiplier': 2.0},
        'volatility_spike': {'equity_shock': -0.05, 'vol_multiplier': 3.0},
        'sector_rotation': {'sector_shocks': {'TECH': -0.15, 'FINANCE': 0.10}},
        'black_monday': {'equity_shock': -0.22, 'vol_multiplier': 2.5},
        'flash_crash': {'equity_shock': -0.09, 'vol_multiplier': 4.0}
    })

class DataManager:
    """Handles data fetching and preprocessing for risk calculations"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.data_cache = {}
        
    def fetch_price_data(self, symbols: List[str], period: str = "1y") -> pd.DataFrame:
        """
        Fetch historical price data for multiple symbols
        
        Parameters
        ----------
        symbols : List[str]
            List of stock symbols
        period : str
            Period for data fetching ('1y', '2y', etc.)
            
        Returns
        -------
        pd.DataFrame
            DataFrame with adjusted close prices
        """
        try:
            # Create cache key
            cache_key = f"{'_'.join(sorted(symbols))}_{period}"
            
            if cache_key in self.data_cache:
                logger.info(f"Using cached data for {len(symbols)} symbols")
                return self.data_cache[cache_key]
            
            logger.info(f"Fetching price data for {len(symbols)} symbols...")
            
            # Fetch data using yfinance
            tickers = yf.Tickers(' '.join(symbols))
            data = tickers.history(period=period, auto_adjust=True)
            
            if data.empty:
                raise ValueError("No data fetched")
            
            # Extract adjusted close prices
            prices = data['Close'].dropna()
            
            # Remove symbols with insufficient data
            min_obs = self.config.MIN_OBSERVATIONS
            valid_symbols = []
            
            for symbol in symbols:
                if symbol in prices.columns and prices[symbol].count() >= min_obs:
                    valid_symbols.append(symbol)
                else:
                    logger.warning(f"Insufficient data for {symbol}, excluding from analysis")
            
            prices = prices[valid_symbols]
            
            # Cache the results
            self.data_cache[cache_key] = prices
            
            logger.info(f"Successfully fetched data for {len(valid_symbols)} symbols")
            return prices
            
        except Exception as e:
            logger.error(f"Error fetching price data: {e}")
            raise
    
    def calculate_returns(self, prices: pd.DataFrame, 
                         return_type: str = 'simple') -> pd.DataFrame:
        """
        Calculate returns from price data
        
        Parameters
        ----------
        prices : pd.DataFrame
            Price data
        return_type : str
            Type of returns ('simple' or 'log')
            
        Returns
        -------
        pd.DataFrame
            Returns data
        """
        try:
            if return_type == 'log':
                returns = np.log(prices / prices.shift(1))
            else:
                returns = prices.pct_change()
            
            return returns.dropna()
            
        except Exception as e:
            logger.error(f"Error calculating returns: {e}")
            raise
    
    def get_market_data(self, market_symbol: str = "^GSPC") -> pd.DataFrame:
        """Get market index data for beta calculations"""
        try:
            market_data = yf.download(market_symbol, period="2y", auto_adjust=True)
            return market_data['Close']
        except Exception as e:
            logger.error(f"Error fetching market data: {e}")
            return pd.DataFrame()

class VaRCalculator:
    """Value at Risk calculation engine"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
    
    def historical_var(self, returns: pd.Series, 
                      confidence_level: float = 0.95,
                      horizon: int = 1) -> float:
        """
        Calculate Historical VaR
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        confidence_level : float
            Confidence level (0.95, 0.99, etc.)
        horizon : int
            Time horizon in days
            
        Returns
        -------
        float
            Historical VaR
        """
        try:
            if len(returns) < self.config.MIN_OBSERVATIONS:
                raise ValueError(f"Insufficient data: {len(returns)} < {self.config.MIN_OBSERVATIONS}")
            
            # Remove outliers (optional)
            returns_clean = returns[np.abs(returns) < returns.std() * 4]
            
            # Calculate percentile
            alpha = 1 - confidence_level
            var_percentile = np.percentile(returns_clean, alpha * 100)
            
            # Scale for horizon
            horizon_var = var_percentile * np.sqrt(horizon)
            
            return -horizon_var  # VaR is typically reported as positive loss
            
        except Exception as e:
            logger.error(f"Error calculating historical VaR: {e}")
            return np.nan
    
    def parametric_var(self, returns: pd.Series,
                      confidence_level: float = 0.95,
                      horizon: int = 1,
                      distribution: str = 'normal') -> float:
        """
        Calculate Parametric VaR assuming normal or t-distribution
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        confidence_level : float
            Confidence level
        horizon : int
            Time horizon in days
        distribution : str
            Distribution assumption ('normal' or 't')
            
        Returns
        -------
        float
            Parametric VaR
        """
        try:
            if len(returns) < self.config.MIN_OBSERVATIONS:
                return np.nan
            
            mean = returns.mean()
            std = returns.std()
            
            if distribution == 'normal':
                # Normal distribution
                z_score = stats.norm.ppf(1 - confidence_level)
                var = -(mean + z_score * std) * np.sqrt(horizon)
                
            elif distribution == 't':
                # t-distribution (more conservative for fat tails)
                df = len(returns) - 1
                t_score = stats.t.ppf(1 - confidence_level, df)
                var = -(mean + t_score * std) * np.sqrt(horizon)
                
            else:
                raise ValueError(f"Unknown distribution: {distribution}")
            
            return var
            
        except Exception as e:
            logger.error(f"Error calculating parametric VaR: {e}")
            return np.nan
    
    def monte_carlo_var(self, returns: pd.Series,
                       confidence_level: float = 0.95,
                       horizon: int = 1,
                       n_simulations: int = None) -> Tuple[float, np.ndarray]:
        """
        Calculate Monte Carlo VaR
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        confidence_level : float
            Confidence level
        horizon : int
            Time horizon in days
        n_simulations : int
            Number of Monte Carlo simulations
            
        Returns
        -------
        Tuple[float, np.ndarray]
            VaR and simulation results
        """
        try:
            if n_simulations is None:
                n_simulations = self.config.MC_SIMULATIONS
            
            if len(returns) < self.config.MIN_OBSERVATIONS:
                return np.nan, np.array([])
            
            # Set random seed for reproducibility
            np.random.seed(self.config.MC_SEED)
            
            # Calculate parameters
            mean = returns.mean()
            std = returns.std()
            
            # Generate random scenarios
            random_returns = np.random.normal(mean, std, (n_simulations, horizon))
            
            # Calculate cumulative returns for each simulation
            cumulative_returns = np.sum(random_returns, axis=1)
            
            # Calculate VaR
            alpha = 1 - confidence_level
            var = -np.percentile(cumulative_returns, alpha * 100)
            
            return var, cumulative_returns
            
        except Exception as e:
            logger.error(f"Error calculating Monte Carlo VaR: {e}")
            return np.nan, np.array([])
    
    def portfolio_var(self, returns: pd.DataFrame, weights: pd.Series,
                     confidence_level: float = 0.95,
                     horizon: int = 1,
                     method: str = 'parametric') -> Dict:
        """
        Calculate portfolio VaR using different methods
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        weights : pd.Series
            Portfolio weights
        confidence_level : float
            Confidence level
        horizon : int
            Time horizon
        method : str
            VaR calculation method
            
        Returns
        -------
        Dict
            Portfolio VaR results
        """
        try:
            # Align weights with returns
            common_assets = returns.columns.intersection(weights.index)
            returns_aligned = returns[common_assets]
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()  # Normalize
            
            # Calculate portfolio returns
            portfolio_returns = (returns_aligned * weights_aligned).sum(axis=1)
            
            # Calculate VaR based on method
            if method == 'historical':
                var = self.historical_var(portfolio_returns, confidence_level, horizon)
            elif method == 'parametric':
                var = self.parametric_var(portfolio_returns, confidence_level, horizon)
            elif method == 'monte_carlo':
                var, simulations = self.monte_carlo_var(portfolio_returns, confidence_level, horizon)
            else:
                raise ValueError(f"Unknown VaR method: {method}")
            
            # Calculate component VaR (marginal contribution)
            component_var = self._calculate_component_var(
                returns_aligned, weights_aligned, confidence_level, horizon
            )
            
            return {
                'portfolio_var': var,
                'component_var': component_var,
                'portfolio_volatility': portfolio_returns.std() * np.sqrt(252),
                'method': method,
                'confidence_level': confidence_level,
                'horizon': horizon
            }
            
        except Exception as e:
            logger.error(f"Error calculating portfolio VaR: {e}")
            return {}
    
    def _calculate_component_var(self, returns: pd.DataFrame, weights: pd.Series,
                               confidence_level: float, horizon: int) -> pd.Series:
        """Calculate component VaR for risk decomposition"""
        try:
            # Calculate covariance matrix
            cov_matrix = returns.cov() * 252  # Annualized
            
            # Portfolio variance
            portfolio_var = np.dot(weights, np.dot(cov_matrix, weights))
            portfolio_vol = np.sqrt(portfolio_var)
            
            # Marginal VaR
            marginal_var = np.dot(cov_matrix, weights) / portfolio_vol
            
            # Component VaR
            component_var = weights * marginal_var
            
            # Scale by VaR multiplier
            z_score = stats.norm.ppf(confidence_level)
            var_multiplier = z_score * np.sqrt(horizon / 252)
            
            return component_var * var_multiplier
            
        except Exception as e:
            logger.error(f"Error calculating component VaR: {e}")
            return pd.Series()

class CVaRCalculator:
    """Conditional Value at Risk (Expected Shortfall) calculator"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
    
    def calculate_cvar(self, returns: pd.Series,
                      confidence_level: float = 0.95,
                      horizon: int = 1) -> float:
        """
        Calculate Conditional Value at Risk (Expected Shortfall)
        
        Parameters
        ----------
        returns : pd.Series
            Historical returns
        confidence_level : float
            Confidence level
        horizon : int
            Time horizon in days
            
        Returns
        -------
        float
            CVaR (Expected Shortfall)
        """
        try:
            if len(returns) < self.config.MIN_OBSERVATIONS:
                return np.nan
            
            # Calculate VaR threshold
            alpha = 1 - confidence_level
            var_threshold = np.percentile(returns, alpha * 100)
            
            # Calculate expected value of losses beyond VaR
            tail_losses = returns[returns <= var_threshold]
            
            if len(tail_losses) == 0:
                return np.nan
            
            cvar = -tail_losses.mean() * np.sqrt(horizon)
            
            return cvar
            
        except Exception as e:
            logger.error(f"Error calculating CVaR: {e}")
            return np.nan
    
    def portfolio_cvar(self, returns: pd.DataFrame, weights: pd.Series,
                      confidence_level: float = 0.95,
                      horizon: int = 1) -> Dict:
        """Calculate portfolio CVaR"""
        try:
            # Calculate portfolio returns
            common_assets = returns.columns.intersection(weights.index)
            returns_aligned = returns[common_assets]
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()
            
            portfolio_returns = (returns_aligned * weights_aligned).sum(axis=1)
            
            # Calculate CVaR
            cvar = self.calculate_cvar(portfolio_returns, confidence_level, horizon)
            
            # Calculate marginal CVaR for each asset
            marginal_cvar = {}
            epsilon = 0.001  # Small perturbation for numerical derivative
            
            for asset in common_assets:
                # Perturb weight slightly
                perturbed_weights = weights_aligned.copy()
                perturbed_weights[asset] += epsilon
                perturbed_weights = perturbed_weights / perturbed_weights.sum()
                
                # Calculate perturbed portfolio returns
                perturbed_returns = (returns_aligned * perturbed_weights).sum(axis=1)
                perturbed_cvar = self.calculate_cvar(perturbed_returns, confidence_level, horizon)
                
                # Calculate marginal CVaR
                marginal_cvar[asset] = (perturbed_cvar - cvar) / epsilon
            
            return {
                'portfolio_cvar': cvar,
                'marginal_cvar': pd.Series(marginal_cvar),
                'confidence_level': confidence_level,
                'horizon': horizon
            }
            
        except Exception as e:
            logger.error(f"Error calculating portfolio CVaR: {e}")
            return {}

class CorrelationAnalyzer:
    """Dynamic correlation analysis and monitoring"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
    
    def calculate_correlation_matrix(self, returns: pd.DataFrame,
                                   method: str = 'pearson',
                                   window: int = None) -> pd.DataFrame:
        """
        Calculate correlation matrix with various methods
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        method : str
            Correlation method ('pearson', 'spearman', 'kendall')
        window : int
            Rolling window size (None for full period)
            
        Returns
        -------
        pd.DataFrame
            Correlation matrix
        """
        try:
            if window is None:
                return returns.corr(method=method)
            else:
                return returns.rolling(window).corr(method=method)
                
        except Exception as e:
            logger.error(f"Error calculating correlation matrix: {e}")
            return pd.DataFrame()
    
    def dynamic_correlation(self, returns: pd.DataFrame,
                          window: int = 60) -> Dict:
        """
        Calculate rolling correlation statistics
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        window : int
            Rolling window size
            
        Returns
        -------
        Dict
            Dynamic correlation statistics
        """
        try:
            n_assets = len(returns.columns)
            rolling_corr = returns.rolling(window).corr()
            
            # Extract correlation time series for each pair
            correlation_series = {}
            correlation_stats = {}
            
            for i, asset1 in enumerate(returns.columns):
                for j, asset2 in enumerate(returns.columns):
                    if i < j:  # Avoid duplicates
                        pair = f"{asset1}_{asset2}"
                        corr_ts = rolling_corr.loc[rolling_corr.index.get_level_values(1) == asset1, asset2]
                        
                        correlation_series[pair] = corr_ts
                        correlation_stats[pair] = {
                            'mean': corr_ts.mean(),
                            'std': corr_ts.std(),
                            'min': corr_ts.min(),
                            'max': corr_ts.max(),
                            'current': corr_ts.iloc[-1] if len(corr_ts) > 0 else np.nan
                        }
            
            # Calculate average correlation
            latest_corr = returns.corr()
            upper_triangle = latest_corr.where(
                np.triu(np.ones(latest_corr.shape), k=1).astype(bool)
            )
            avg_correlation = upper_triangle.stack().mean()
            
            # Identify highly correlated pairs
            high_corr_pairs = []
            for pair, stats in correlation_stats.items():
                if abs(stats['current']) > self.config.CORRELATION_THRESHOLD:
                    high_corr_pairs.append({
                        'pair': pair,
                        'correlation': stats['current']
                    })
            
            return {
                'correlation_series': correlation_series,
                'correlation_stats': correlation_stats,
                'average_correlation': avg_correlation,
                'high_correlation_pairs': high_corr_pairs,
                'latest_correlation_matrix': latest_corr
            }
            
        except Exception as e:
            logger.error(f"Error calculating dynamic correlation: {e}")
            return {}
    
    def correlation_risk_assessment(self, returns: pd.DataFrame,
                                  weights: pd.Series) -> Dict:
        """
        Assess portfolio concentration risk from correlations
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        weights : pd.Series
            Portfolio weights
            
        Returns
        -------
        Dict
            Correlation risk assessment
        """
        try:
            # Calculate correlation matrix
            corr_matrix = returns.corr()
            
            # Align weights
            common_assets = returns.columns.intersection(weights.index)
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()
            
            # Calculate portfolio concentration metrics
            # Effective number of assets (diversification ratio)
            portfolio_variance = np.dot(weights_aligned, np.dot(corr_matrix, weights_aligned))
            effective_assets = 1 / portfolio_variance
            
            # Concentration risk score
            concentration_score = 1 - (effective_assets / len(common_assets))
            
            # Identify problematic correlations
            weighted_corr_exposure = {}
            
            for i, asset1 in enumerate(common_assets):
                for j, asset2 in enumerate(common_assets):
                    if i < j:
                        correlation = corr_matrix.loc[asset1, asset2]
                        weight_product = weights_aligned[asset1] * weights_aligned[asset2]
                        exposure = correlation * weight_product
                        
                        if abs(exposure) > 0.01:  # 1% threshold
                            weighted_corr_exposure[f"{asset1}_{asset2}"] = {
                                'correlation': correlation,
                                'weight_product': weight_product,
                                'risk_contribution': exposure
                            }
            
            return {
                'effective_number_of_assets': effective_assets,
                'concentration_score': concentration_score,
                'portfolio_correlation_risk': portfolio_variance,
                'weighted_correlation_exposures': weighted_corr_exposure,
                'diversification_ratio': effective_assets / len(common_assets)
            }
            
        except Exception as e:
            logger.error(f"Error in correlation risk assessment: {e}")
            return {}

class StressTester:
    """Scenario analysis and stress testing framework"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
    
    def scenario_analysis(self, returns: pd.DataFrame, weights: pd.Series,
                         scenarios: Dict = None) -> Dict:
        """
        Perform scenario analysis on portfolio
        
        Parameters
        ----------
        returns : pd.DataFrame
            Historical returns
        weights : pd.Series
            Portfolio weights
        scenarios : Dict
            Custom scenarios (uses default if None)
            
        Returns
        -------
        Dict
            Scenario analysis results
        """
        try:
            if scenarios is None:
                scenarios = self.config.STRESS_SCENARIOS
            
            # Align data
            common_assets = returns.columns.intersection(weights.index)
            returns_aligned = returns[common_assets]
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()
            
            scenario_results = {}
            
            for scenario_name, scenario_params in scenarios.items():
                logger.info(f"Running scenario: {scenario_name}")
                
                # Apply scenario shocks
                shocked_returns = self._apply_scenario_shocks(
                    returns_aligned, scenario_params
                )
                
                # Calculate portfolio impact
                if shocked_returns is not None:
                    portfolio_shock = (shocked_returns * weights_aligned).sum()
                    
                    scenario_results[scenario_name] = {
                        'portfolio_impact': portfolio_shock,
                        'individual_impacts': shocked_returns,
                        'scenario_parameters': scenario_params
                    }
            
            return scenario_results
            
        except Exception as e:
            logger.error(f"Error in scenario analysis: {e}")
            return {}
    
    def _apply_scenario_shocks(self, returns: pd.DataFrame,
                              scenario_params: Dict) -> pd.Series:
        """Apply scenario shocks to returns"""
        try:
            shocked_returns = pd.Series(0.0, index=returns.columns)
            
            # Apply equity shock (market-wide)
            if 'equity_shock' in scenario_params:
                shocked_returns += scenario_params['equity_shock']
            
            # Apply sector-specific shocks
            if 'sector_shocks' in scenario_params:
                for sector, shock in scenario_params['sector_shocks'].items():
                    # This would require sector mapping - simplified for now
                    sector_assets = [col for col in returns.columns if sector.upper() in col.upper()]
                    shocked_returns[sector_assets] += shock
            
            # Apply individual asset shocks
            if 'asset_shocks' in scenario_params:
                for asset, shock in scenario_params['asset_shocks'].items():
                    if asset in shocked_returns.index:
                        shocked_returns[asset] += shock
            
            return shocked_returns
            
        except Exception as e:
            logger.error(f"Error applying scenario shocks: {e}")
            return None
    
    def tail_risk_analysis(self, returns: pd.DataFrame, weights: pd.Series,
                          percentiles: List[float] = [1, 5, 10]) -> Dict:
        """
        Analyze tail risk characteristics
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        weights : pd.Series
            Portfolio weights
        percentiles : List[float]
            Percentiles to analyze
            
        Returns
        -------
        Dict
            Tail risk analysis results
        """
        try:
            # Calculate portfolio returns
            common_assets = returns.columns.intersection(weights.index)
            returns_aligned = returns[common_assets]
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()
            
            portfolio_returns = (returns_aligned * weights_aligned).sum(axis=1)
            
            tail_metrics = {}
            
            # Calculate tail percentiles
            for p in percentiles:
                tail_metrics[f'percentile_{p}'] = np.percentile(portfolio_returns, p)
            
            # Calculate skewness and kurtosis
            tail_metrics['skewness'] = portfolio_returns.skew()
            tail_metrics['kurtosis'] = portfolio_returns.kurtosis()
            tail_metrics['excess_kurtosis'] = portfolio_returns.kurtosis() - 3
            
            # Jarque-Bera test for normality
            jb_stat, jb_pvalue = stats.jarque_bera(portfolio_returns.dropna())
            tail_metrics['jarque_bera_stat'] = jb_stat
            tail_metrics['jarque_bera_pvalue'] = jb_pvalue
            tail_metrics['is_normal'] = jb_pvalue > 0.05
            
            # Calculate maximum drawdown
            cumulative_returns = (1 + portfolio_returns).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            max_drawdown = drawdown.min()
            
            tail_metrics['max_drawdown'] = max_drawdown
            tail_metrics['drawdown_series'] = drawdown
            
            return tail_metrics
            
        except Exception as e:
            logger.error(f"Error in tail risk analysis: {e}")
            return {}

class PositionSizer:
    """Risk-based position sizing and portfolio optimization"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
    
    def volatility_targeting(self, returns: pd.DataFrame,
                           target_volatility: float = 0.15,
                           method: str = 'equal_risk') -> pd.Series:
        """
        Calculate position sizes based on volatility targeting
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        target_volatility : float
            Target portfolio volatility (annualized)
        method : str
            Position sizing method
            
        Returns
        -------
        pd.Series
            Optimal position sizes
        """
        try:
            # Calculate asset volatilities
            asset_vols = returns.std() * np.sqrt(252)
            
            if method == 'equal_risk':
                # Equal risk contribution
                risk_budgets = pd.Series(1.0 / len(returns.columns), index=returns.columns)
                weights = risk_budgets / asset_vols
                weights = weights / weights.sum()
                
            elif method == 'inverse_volatility':
                # Inverse volatility weighting
                weights = 1 / asset_vols
                weights = weights / weights.sum()
                
            elif method == 'risk_parity':
                # Risk parity optimization
                weights = self._optimize_risk_parity(returns)
                
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Scale to target volatility
            portfolio_vol = self._calculate_portfolio_volatility(returns, weights)
            volatility_scalar = target_volatility / portfolio_vol
            
            # Apply position size limits
            weights = weights * volatility_scalar
            weights = np.clip(weights, self.config.MIN_POSITION_SIZE, self.config.MAX_POSITION_SIZE)
            weights = weights / weights.sum()  # Renormalize
            
            return weights
            
        except Exception as e:
            logger.error(f"Error in volatility targeting: {e}")
            return pd.Series()
    
    def risk_budgeting(self, returns: pd.DataFrame,
                      risk_budgets: Dict[str, float]) -> pd.Series:
        """
        Allocate positions based on risk budgets
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        risk_budgets : Dict[str, float]
            Risk budget allocation per asset
            
        Returns
        -------
        pd.Series
            Risk-budgeted weights
        """
        try:
            # Convert risk budgets to Series
            budgets = pd.Series(risk_budgets)
            budgets = budgets / budgets.sum()  # Normalize to 1
            
            # Calculate covariance matrix
            cov_matrix = returns.cov() * 252
            
            # Optimize for risk budgets
            def objective(weights):
                portfolio_var = np.dot(weights, np.dot(cov_matrix, weights))
                marginal_contrib = np.dot(cov_matrix, weights) / np.sqrt(portfolio_var)
                contrib = weights * marginal_contrib / portfolio_var
                
                # Minimize squared differences from target budgets
                return np.sum((contrib - budgets) ** 2)
            
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},  # Weights sum to 1
            ]
            
            # Bounds
            bounds = [(self.config.MIN_POSITION_SIZE, self.config.MAX_POSITION_SIZE) 
                     for _ in range(len(returns.columns))]
            
            # Initial guess
            x0 = np.array([1.0 / len(returns.columns)] * len(returns.columns))
            
            # Optimize
            result = minimize(objective, x0, method='SLSQP', 
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                weights = pd.Series(result.x, index=returns.columns)
                return weights / weights.sum()
            else:
                logger.warning("Risk budgeting optimization failed, using equal weights")
                return pd.Series(1.0 / len(returns.columns), index=returns.columns)
                
        except Exception as e:
            logger.error(f"Error in risk budgeting: {e}")
            return pd.Series()
    
    def _optimize_risk_parity(self, returns: pd.DataFrame) -> pd.Series:
        """Optimize for equal risk contribution (risk parity)"""
        try:
            cov_matrix = returns.cov() * 252
            
            def risk_parity_objective(weights):
                portfolio_var = np.dot(weights, np.dot(cov_matrix, weights))
                marginal_contrib = np.dot(cov_matrix, weights)
                contrib = weights * marginal_contrib / portfolio_var
                
                # Equal risk contribution means all contributions equal 1/n
                target = 1.0 / len(weights)
                return np.sum((contrib - target) ** 2)
            
            constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
            bounds = [(0.01, 0.40) for _ in range(len(returns.columns))]
            x0 = np.array([1.0 / len(returns.columns)] * len(returns.columns))
            
            result = minimize(risk_parity_objective, x0, method='SLSQP',
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                return pd.Series(result.x, index=returns.columns)
            else:
                return pd.Series(1.0 / len(returns.columns), index=returns.columns)
                
        except Exception as e:
            logger.error(f"Error in risk parity optimization: {e}")
            return pd.Series(1.0 / len(returns.columns), index=returns.columns)

    def _optimize_hrp(self, returns: pd.DataFrame) -> pd.Series:
        """Hierarchical Risk Parity (HRP) allocation via recursive bisection."""
        try:
            # Compute correlation and distance matrix
            corr = returns.corr().fillna(0)
            dist = np.sqrt(0.5 * (1 - corr))
            # Convert to condensed distance for linkage
            condensed = squareform(dist.values, checks=False)
            link = linkage(condensed, method='single')
            # Quasi-diagonalization
            sort_ix = self._get_quasi_diag(link, corr.index.tolist())
            # Recursive bisection to get weights
            cov = returns.cov() * 252
            weights = self._recursive_bisection(cov, sort_ix)
            weights = pd.Series(weights, index=corr.index[sort_ix])
            weights = weights / weights.sum()
            return weights
        except Exception as e:
            logger.error(f"Error in HRP optimization: {e}")
            return pd.Series(1.0 / len(returns.columns), index=returns.columns)

    def _get_quasi_diag(self, link, labels):
        """Quasi-diagonalize linkage matrix to get sorted asset indices."""
        # Linkage leaves are 0..N-1
        sort_ix = [int(link[-1, 0]), int(link[-1, 1])]
        num_items = link.shape[0] + 1
        while max(sort_ix) >= num_items:
            sort_ix = sum((
                ([int(link[i - num_items, 0]), int(link[i - num_items, 1])] if i >= num_items else [i])
                for i in sort_ix
            ), [])
        # Map to label indices order
        return sort_ix

    def _recursive_bisection(self, cov: pd.DataFrame, sort_ix: list) -> np.ndarray:
        """Allocate weights by inverse-variance at each split."""
        weights = np.ones(len(sort_ix))
        clusters = [sort_ix]
        while len(clusters) > 0:
            clusters = [c[i:j] for c in clusters for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
            for c in range(0, len(clusters), 2):
                if c + 1 >= len(clusters):
                    continue
                c0 = clusters[c]
                c1 = clusters[c + 1]
                if len(c0) == 0 or len(c1) == 0:
                    continue
                w0 = self._inverse_variance_weights(cov, c0)
                w1 = self._inverse_variance_weights(cov, c1)
                var0 = np.dot(w0, np.dot(cov.values[np.ix_(c0, c0)], w0))
                var1 = np.dot(w1, np.dot(cov.values[np.ix_(c1, c1)], w1))
                alloc0 = 1 - var0 / (var0 + var1)
                alloc1 = 1 - alloc0
                weights[c0] *= alloc0
                weights[c1] *= alloc1
        return weights

    def _inverse_variance_weights(self, cov: pd.DataFrame, cluster_idx: list) -> np.ndarray:
        sub_cov = cov.values[np.ix_(cluster_idx, cluster_idx)]
        iv = 1 / np.diag(sub_cov)
        w = iv / iv.sum()
        return w
    
    def _calculate_portfolio_volatility(self, returns: pd.DataFrame, 
                                      weights: pd.Series) -> float:
        """Calculate portfolio volatility"""
        try:
            cov_matrix = returns.cov() * 252
            portfolio_var = np.dot(weights, np.dot(cov_matrix, weights))
            return np.sqrt(portfolio_var)
        except:
            return 0.0

class RiskMonitor:
    """Real-time risk monitoring and alerting system"""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.alerts = []
    
    def generate_risk_report(self, returns: pd.DataFrame, weights: pd.Series,
                           portfolio_value: float = 1000000) -> Dict:
        """
        Generate comprehensive risk report
        
        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns
        weights : pd.Series
            Portfolio weights
        portfolio_value : float
            Total portfolio value
            
        Returns
        -------
        Dict
            Comprehensive risk report
        """
        try:
            logger.info("Generating comprehensive risk report...")
            
            # Initialize calculators
            var_calc = VaRCalculator(self.config)
            cvar_calc = CVaRCalculator(self.config)
            corr_analyzer = CorrelationAnalyzer(self.config)
            stress_tester = StressTester(self.config)
            
            report = {
                'timestamp': datetime.now().isoformat(),
                'portfolio_value': portfolio_value,
                'num_positions': len(weights[weights > 0]),
                'summary_metrics': {},
                'var_analysis': {},
                'cvar_analysis': {},
                'correlation_analysis': {},
                'stress_test_results': {},
                'risk_alerts': [],
                'position_analysis': {}
            }
            
            # Calculate portfolio returns
            common_assets = returns.columns.intersection(weights.index)
            returns_aligned = returns[common_assets]
            weights_aligned = weights[common_assets]
            weights_aligned = weights_aligned / weights_aligned.sum()
            
            portfolio_returns = (returns_aligned * weights_aligned).sum(axis=1)
            
            # Summary metrics
            report['summary_metrics'] = {
                'portfolio_volatility': portfolio_returns.std() * np.sqrt(252),
                'portfolio_return_ytd': portfolio_returns.mean() * 252,
                'sharpe_ratio': (portfolio_returns.mean() * 252) / (portfolio_returns.std() * np.sqrt(252)),
                'skewness': portfolio_returns.skew(),
                'kurtosis': portfolio_returns.kurtosis()
            }
            
            # VaR Analysis
            logger.info("Calculating VaR metrics...")
            var_results = {}
            for confidence in self.config.VAR_CONFIDENCE_LEVELS:
                for horizon in self.config.VAR_HORIZONS:
                    key = f"var_{int(confidence*100)}_{horizon}d"
                    
                    # Calculate different VaR methods
                    hist_var = var_calc.historical_var(portfolio_returns, confidence, horizon)
                    param_var = var_calc.parametric_var(portfolio_returns, confidence, horizon)
                    mc_var, _ = var_calc.monte_carlo_var(portfolio_returns, confidence, horizon)
                    
                    var_results[key] = {
                        'historical': hist_var,
                        'parametric': param_var,
                        'monte_carlo': mc_var,
                        'dollar_amount': hist_var * portfolio_value
                    }
            
            report['var_analysis'] = var_results
            
            # CVaR Analysis
            logger.info("Calculating CVaR metrics...")
            cvar_results = {}
            for confidence in self.config.VAR_CONFIDENCE_LEVELS:
                key = f"cvar_{int(confidence*100)}"
                cvar = cvar_calc.calculate_cvar(portfolio_returns, confidence, 1)
                cvar_results[key] = {
                    'cvar': cvar,
                    'dollar_amount': cvar * portfolio_value
                }
            
            report['cvar_analysis'] = cvar_results
            
            # Correlation Analysis
            logger.info("Analyzing correlations...")
            correlation_results = corr_analyzer.dynamic_correlation(returns_aligned)
            risk_assessment = corr_analyzer.correlation_risk_assessment(returns_aligned, weights_aligned)
            
            report['correlation_analysis'] = {
                'average_correlation': correlation_results.get('average_correlation', 0),
                'high_correlation_pairs': correlation_results.get('high_correlation_pairs', []),
                'effective_assets': risk_assessment.get('effective_number_of_assets', len(weights_aligned)),
                'concentration_score': risk_assessment.get('concentration_score', 0),
                'diversification_ratio': risk_assessment.get('diversification_ratio', 1)
            }
            
            # Stress Testing
            logger.info("Running stress tests...")
            stress_results = stress_tester.scenario_analysis(returns_aligned, weights_aligned)
            tail_risk = stress_tester.tail_risk_analysis(returns_aligned, weights_aligned)
            
            report['stress_test_results'] = {
                'scenarios': stress_results,
                'max_drawdown': tail_risk.get('max_drawdown', 0),
                'tail_percentiles': {k: v for k, v in tail_risk.items() if 'percentile' in k}
            }
            
            # Position Analysis
            position_metrics = {}
            for asset in weights_aligned.index:
                asset_returns = returns_aligned[asset]
                position_metrics[asset] = {
                    'weight': weights_aligned[asset],
                    'volatility': asset_returns.std() * np.sqrt(252),
                    'var_95_1d': var_calc.historical_var(asset_returns, 0.95, 1),
                    'dollar_exposure': weights_aligned[asset] * portfolio_value
                }
            
            report['position_analysis'] = position_metrics
            
            # Risk Alerts
            report['risk_alerts'] = self._generate_risk_alerts(report)
            
            logger.info("Risk report generation completed")
            return report
            
        except Exception as e:
            logger.error(f"Error generating risk report: {e}")
            return {}
    
    def _generate_risk_alerts(self, report: Dict) -> List[Dict]:
        """Generate risk alerts based on limits"""
        alerts = []
        
        try:
            # VaR limit alerts
            var_95_1d = report.get('var_analysis', {}).get('var_95_1', {}).get('historical', 0)
            if var_95_1d > self.config.PORTFOLIO_VAR_LIMIT:
                alerts.append({
                    'level': 'HIGH',
                    'type': 'VAR_BREACH',
                    'message': f"Portfolio VaR ({var_95_1d:.3f}) exceeds limit ({self.config.PORTFOLIO_VAR_LIMIT:.3f})",
                    'timestamp': datetime.now().isoformat()
                })
            
            # Concentration alerts
            concentration = report.get('correlation_analysis', {}).get('concentration_score', 0)
            if concentration > 0.7:
                alerts.append({
                    'level': 'MEDIUM',
                    'type': 'CONCENTRATION_RISK',
                    'message': f"High portfolio concentration detected (score: {concentration:.3f})",
                    'timestamp': datetime.now().isoformat()
                })
            
            # Position size alerts
            position_analysis = report.get('position_analysis', {})
            for asset, metrics in position_analysis.items():
                if metrics['weight'] > self.config.MAX_POSITION_SIZE:
                    alerts.append({
                        'level': 'HIGH',
                        'type': 'POSITION_SIZE_BREACH',
                        'message': f"{asset} position ({metrics['weight']:.3f}) exceeds maximum ({self.config.MAX_POSITION_SIZE:.3f})",
                        'timestamp': datetime.now().isoformat(),
                        'recommended_action': f"Reduce {asset} position to {self.config.MAX_POSITION_SIZE:.3f} maximum"
                    })
            
            # High correlation alerts
            high_corr_pairs = report.get('correlation_analysis', {}).get('high_correlation_pairs', [])
            if len(high_corr_pairs) > 0:
                alerts.append({
                    'level': 'MEDIUM',
                    'type': 'HIGH_CORRELATION',
                    'message': f"Found {len(high_corr_pairs)} highly correlated pairs",
                    'details': high_corr_pairs,
                    'timestamp': datetime.now().isoformat()
                })
            
        except Exception as e:
            logger.error(f"Error generating alerts: {e}")
        
        return alerts
    
    def create_risk_dashboard_data(self, report: Dict) -> Dict:
        """Create data structure for risk dashboard visualization"""
        try:
            dashboard_data = {
                'summary_cards': [
                    {
                        'title': 'Portfolio VaR (95%, 1d)',
                        'value': f"{report.get('var_analysis', {}).get('var_95_1', {}).get('historical', 0):.3f}",
                        'format': 'percentage',
                        'alert_level': 'high' if report.get('var_analysis', {}).get('var_95_1', {}).get('historical', 0) > 0.02 else 'normal'
                    },
                    {
                        'title': 'Portfolio Volatility',
                        'value': f"{report.get('summary_metrics', {}).get('portfolio_volatility', 0)*100:.1f}%",
                        'format': 'percentage'
                    },
                    {
                        'title': 'Effective Assets',
                        'value': f"{report.get('correlation_analysis', {}).get('effective_assets', 0):.1f}",
                        'format': 'number'
                    },
                    {
                        'title': 'Max Drawdown',
                        'value': f"{report.get('stress_test_results', {}).get('max_drawdown', 0)*100:.1f}%",
                        'format': 'percentage'
                    }
                ],
                'risk_alerts': report.get('risk_alerts', []),
                'var_analysis': report.get('var_analysis', {}),
                'position_heatmap': self._create_position_heatmap_data(report),
                'stress_test_chart': self._create_stress_test_chart_data(report)
            }
            
            return dashboard_data
            
        except Exception as e:
            logger.error(f"Error creating dashboard data: {e}")
            return {}
    
    def _create_position_heatmap_data(self, report: Dict) -> List[Dict]:
        """Create position heatmap data"""
        try:
            position_data = []
            position_analysis = report.get('position_analysis', {})
            
            for asset, metrics in position_analysis.items():
                position_data.append({
                    'asset': asset,
                    'weight': metrics['weight'],
                    'volatility': metrics['volatility'],
                    'var': metrics['var_95_1d'],
                    'risk_score': metrics['weight'] * metrics['volatility']  # Simple risk score
                })
            
            return sorted(position_data, key=lambda x: x['risk_score'], reverse=True)
            
        except Exception as e:
            logger.error(f"Error creating heatmap data: {e}")
            return []
    
    def _create_stress_test_chart_data(self, report: Dict) -> Dict:
        """Create stress test chart data"""
        try:
            stress_results = report.get('stress_test_results', {}).get('scenarios', {})
            
            chart_data = {
                'scenarios': [],
                'impacts': []
            }
            
            for scenario, results in stress_results.items():
                chart_data['scenarios'].append(scenario.replace('_', ' ').title())
                chart_data['impacts'].append(results.get('portfolio_impact', 0) * 100)
            
            return chart_data
            
        except Exception as e:
            logger.error(f"Error creating stress test chart data: {e}")
            return {}

class PortfolioRiskManager:
    """Main portfolio risk management orchestrator"""
    
    def __init__(self, config: RiskConfig = None):
        self.config = config or RiskConfig()
        self.data_manager = DataManager(self.config)
        self.var_calculator = VaRCalculator(self.config)
        self.cvar_calculator = CVaRCalculator(self.config)
        self.correlation_analyzer = CorrelationAnalyzer(self.config)
        self.stress_tester = StressTester(self.config)
        self.position_sizer = PositionSizer(self.config)
        self.risk_monitor = RiskMonitor(self.config)
        
        logger.info("Portfolio Risk Manager initialized")
    
    def analyze_portfolio_risk(self, symbols: List[str], weights: Dict[str, float],
                             portfolio_value: float = 1000000) -> Dict:
        """
        Complete portfolio risk analysis
        
        Parameters
        ----------
        symbols : List[str]
            List of portfolio symbols
        weights : Dict[str, float]
            Portfolio weights
        portfolio_value : float
            Total portfolio value
            
        Returns
        -------
        Dict
            Comprehensive risk analysis results
        """
        try:
            logger.info(f"Starting portfolio risk analysis for {len(symbols)} symbols")
            
            # Fetch data
            prices = self.data_manager.fetch_price_data(symbols)
            returns = self.data_manager.calculate_returns(prices)
            
            if returns.empty:
                raise ValueError("No return data available")
            
            # Convert weights to Series
            weights_series = pd.Series(weights)
            
            # Generate comprehensive risk report
            risk_report = self.risk_monitor.generate_risk_report(
                returns, weights_series, portfolio_value
            )
            
            # Add optimization suggestions
            risk_report['optimization_suggestions'] = self._generate_optimization_suggestions(
                returns, weights_series, risk_report
            )
            
            logger.info("Portfolio risk analysis completed successfully")
            return risk_report
            
        except Exception as e:
            logger.error(f"Error in portfolio risk analysis: {e}")
            raise
    
    def optimize_portfolio_weights(self, symbols: List[str],
                                 optimization_method: str = 'risk_parity',
                                 target_volatility: float = 0.15) -> Dict:
        """
        Optimize portfolio weights using risk-based methods
        
        Parameters
        ----------
        symbols : List[str]
            Portfolio symbols
        optimization_method : str
            Optimization method
        target_volatility : float
            Target portfolio volatility
            
        Returns
        -------
        Dict
            Optimized weights and analysis
        """
        try:
            logger.info(f"Optimizing portfolio weights using {optimization_method}")
            
            # Fetch data
            prices = self.data_manager.fetch_price_data(symbols)
            returns = self.data_manager.calculate_returns(prices)
            
            # Optimize weights
            if optimization_method == 'risk_parity':
                optimal_weights = self.position_sizer._optimize_risk_parity(returns)
            elif optimization_method == 'hrp':
                optimal_weights = self.position_sizer._optimize_hrp(returns)
            elif optimization_method == 'volatility_targeting':
                optimal_weights = self.position_sizer.volatility_targeting(
                    returns, target_volatility
                )
            else:
                raise ValueError(f"Unknown optimization method: {optimization_method}")
            
            # Analyze optimized portfolio
            current_weights = pd.Series(1.0 / len(symbols), index=symbols)  # Equal weights baseline
            
            current_analysis = self.analyze_portfolio_risk(symbols, current_weights.to_dict())
            optimized_weights = self._apply_constraints_and_turnover(symbols, optimal_weights)
            optimized_analysis = self.analyze_portfolio_risk(symbols, optimized_weights.to_dict())
            
            return {
                'optimization_method': optimization_method,
                'original_weights': current_weights.to_dict(),
                'optimized_weights': optimized_weights.to_dict(),
                'current_risk_metrics': current_analysis['summary_metrics'],
                'optimized_risk_metrics': optimized_analysis['summary_metrics'],
                'improvement_metrics': {
                    'volatility_reduction': (current_analysis['summary_metrics']['portfolio_volatility'] - 
                                           optimized_analysis['summary_metrics']['portfolio_volatility']),
                    'sharpe_improvement': (optimized_analysis['summary_metrics']['sharpe_ratio'] - 
                                         current_analysis['summary_metrics']['sharpe_ratio'])
                },
                'constraints': {
                    'max_sector_weight': self.config.MAX_SECTOR_WEIGHT,
                    'max_turnover': self.config.MAX_TURNOVER,
                    'transaction_cost_bps': self.config.TRANSACTION_COST_BPS
                }
            }
            
        except Exception as e:
            logger.error(f"Error in portfolio optimization: {e}")
            raise
    
    def _generate_optimization_suggestions(self, returns: pd.DataFrame,
                                         weights: pd.Series,
                                         risk_report: Dict) -> List[str]:
        """Generate portfolio optimization suggestions"""
        suggestions = []
        
        try:
            # High concentration suggestion
            concentration = risk_report.get('correlation_analysis', {}).get('concentration_score', 0)
            if concentration > 0.7:
                suggestions.append(
                    "Consider reducing position concentration - current concentration score is high"
                )
            
            # VaR breach suggestion
            var_95 = risk_report.get('var_analysis', {}).get('var_95_1', {}).get('historical', 0)
            if var_95 > self.config.PORTFOLIO_VAR_LIMIT:
                suggestions.append(
                    "Portfolio VaR exceeds limits - consider reducing position sizes or increasing diversification"
                )
            
            # Low diversification suggestion
            effective_assets = risk_report.get('correlation_analysis', {}).get('effective_assets', len(weights))
            if effective_assets < len(weights) * 0.5:
                suggestions.append(
                    "Portfolio shows low effective diversification - consider rebalancing to reduce correlations"
                )
            
            # Volatility suggestion
            portfolio_vol = risk_report.get('summary_metrics', {}).get('portfolio_volatility', 0)
            if portfolio_vol > 0.25:
                suggestions.append(
                    "Portfolio volatility is high - consider volatility targeting or risk parity optimization"
                )
            
            # Position size suggestions
            position_analysis = risk_report.get('position_analysis', {})
            oversized_positions = [asset for asset, metrics in position_analysis.items() 
                                 if metrics['weight'] > self.config.MAX_POSITION_SIZE]
            
            if oversized_positions:
                suggestions.append(
                    f"Reduce position sizes for: {', '.join(oversized_positions)}"
                )
            
        except Exception as e:
            logger.error(f"Error generating optimization suggestions: {e}")
        
        return suggestions

    def _apply_constraints_and_turnover(self, symbols: List[str], proposed_weights: pd.Series) -> pd.Series:
        """Apply sector caps and turnover constraint to proposed weights.
        Note: This simplified version does not have sector map; it enforces turnover and basic normalization.
        """
        try:
            weights = proposed_weights.copy()
            weights = weights / weights.sum()
            # Turnover constraint relative to equal-weight baseline
            current = pd.Series(1.0 / len(symbols), index=symbols)
            turnover = (weights - current).abs().sum()
            if turnover > self.config.MAX_TURNOVER:
                scale = self.config.MAX_TURNOVER / max(turnover, 1e-8)
                weights = current + (weights - current) * scale
                weights = weights.clip(lower=self.config.MIN_POSITION_SIZE, upper=self.config.MAX_POSITION_SIZE)
                weights = weights / weights.sum()
            return weights
        except Exception as e:
            logger.warning(f"Failed to apply constraints/turnover: {e}")
            return proposed_weights
    
    def save_risk_report(self, risk_report: Dict, filename: str = None) -> str:
        """Save risk report to file"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"portfolio_risk_report_{timestamp}.json"
            
            # Create reports directory
            reports_dir = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "risk_reports")
            os.makedirs(reports_dir, exist_ok=True)
            
            filepath = os.path.join(reports_dir, filename)
            
            # Convert numpy types to native Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            # Deep convert the report
            import json
            json_str = json.dumps(risk_report, default=convert_numpy, indent=2)
            
            with open(filepath, 'w') as f:
                f.write(json_str)
            
            logger.info(f"Risk report saved to: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving risk report: {e}")
            raise

def main():
    """Example usage of the Portfolio Risk Manager"""
    
    # Example portfolio
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NFLX', 'NVDA']
    weights = {
        'AAPL': 0.20,
        'MSFT': 0.15,
        'GOOGL': 0.15,
        'AMZN': 0.12,
        'TSLA': 0.10,
        'META': 0.10,
        'NFLX': 0.08,
        'NVDA': 0.10
    }
    
    # Initialize risk manager
    config = RiskConfig()
    risk_manager = PortfolioRiskManager(config)
    
    try:
        print("=" * 80)
        print("PORTFOLIO RISK MANAGEMENT SYSTEM")
        print("=" * 80)
        
        # Analyze current portfolio
        print("\n1. Analyzing current portfolio risk...")
        risk_report = risk_manager.analyze_portfolio_risk(symbols, weights, 1000000)
        
        # Display key metrics
        print("\nKey Risk Metrics:")
        print("-" * 40)
        summary = risk_report.get('summary_metrics', {})
        print(f"Portfolio Volatility: {summary.get('portfolio_volatility', 0)*100:.2f}%")
        print(f"Sharpe Ratio: {summary.get('sharpe_ratio', 0):.3f}")
        
        var_analysis = risk_report.get('var_analysis', {})
        var_95_1d = var_analysis.get('var_95_1', {}).get('historical', 0)
        print(f"VaR (95%, 1d): {var_95_1d*100:.2f}%")
        print(f"VaR Dollar Amount: ${var_95_1d * 1000000:,.0f}")
        
        correlation_analysis = risk_report.get('correlation_analysis', {})
        print(f"Effective Assets: {correlation_analysis.get('effective_assets', 0):.1f}")
        print(f"Concentration Score: {correlation_analysis.get('concentration_score', 0):.3f}")
        
        # Display alerts
        alerts = risk_report.get('risk_alerts', [])
        if alerts:
            print(f"\nRisk Alerts ({len(alerts)}):")
            print("-" * 40)
            for alert in alerts:
                print(f"[{alert['level']}] {alert['message']}")
        
        # Display optimization suggestions
        suggestions = risk_report.get('optimization_suggestions', [])
        if suggestions:
            print(f"\nOptimization Suggestions:")
            print("-" * 40)
            for i, suggestion in enumerate(suggestions, 1):
                print(f"{i}. {suggestion}")
        
        # Optimize portfolio
        print(f"\n2. Optimizing portfolio weights...")
        optimization_result = risk_manager.optimize_portfolio_weights(
            symbols, 'risk_parity', target_volatility=0.15
        )
        
        print("\nOptimization Results:")
        print("-" * 40)
        print("Original vs Optimized Weights:")
        
        original = optimization_result['original_weights']
        optimized = optimization_result['optimized_weights']
        
        for symbol in symbols:
            orig_w = original.get(symbol, 0)
            opt_w = optimized.get(symbol, 0)
            change = opt_w - orig_w
            print(f"{symbol}: {orig_w:.3f} -> {opt_w:.3f} ({change:+.3f})")
        
        improvement = optimization_result['improvement_metrics']
        print(f"\nVolatility Reduction: {improvement['volatility_reduction']*100:.2f}%")
        print(f"Sharpe Ratio Improvement: {improvement['sharpe_improvement']:+.3f}")
        
        # Save report
        print(f"\n3. Saving risk report...")
        filepath = risk_manager.save_risk_report(risk_report)
        print(f"Report saved to: {filepath}")
        
        print("\n" + "=" * 80)
        print("Portfolio risk analysis completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error in portfolio risk analysis: {e}")
        raise

if __name__ == "__main__":
    main()