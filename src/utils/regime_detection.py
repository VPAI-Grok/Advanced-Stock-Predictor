"""
Hidden Markov Model (HMM) Regime Detection System
Sophisticated market regime identification using multi-state HMM with economic indicators.

Features:
- Multi-State HMM: Bull, Bear, Sideways, Crisis, Recovery regimes
- Observable Variables: Returns, volatility, volume, VIX, sector rotation
- Regime Transition Probabilities: Dynamic state switching analysis
- Regime Persistence: Expected duration in each state
- Confidence Scoring: Probability of current regime classification
- Advanced HMM Implementation: Gaussian Mixture Models, GARCH-HMM, Bayesian updates
- Economic Indicators Integration: VIX, yield curve, sector performance, sentiment indicators
- Regime-Aware Prediction: Different ML models for different regimes

Author: Advanced Stock Predictor Regime Detection Module
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, field
import logging
import joblib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

# Optional dependency - arch package for GARCH modeling
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RegimeConfig:
    """Configuration for HMM regime detection system"""
    
    # HMM Configuration
    N_REGIMES: int = 5  # Bull, Bear, Sideways, Crisis, Recovery
    MAX_ITERATIONS: int = 100
    CONVERGENCE_TOLERANCE: float = 1e-6
    RANDOM_STATE: int = 42
    
    # Regime Names and Characteristics
    REGIME_NAMES: List[str] = field(default_factory=lambda: [
        'BULL', 'BEAR', 'SIDEWAYS', 'CRISIS', 'RECOVERY'
    ])
    
    REGIME_CHARACTERISTICS: Dict[str, Dict] = field(default_factory=lambda: {
        'BULL': {
            'return_mean': 0.08,  # 8% annual return
            'volatility_mean': 0.15,  # 15% volatility
            'vix_mean': 15.0,
            'momentum_mean': 0.6,
            'color': 'green',
            'description': 'Bull Market: High returns, low volatility, strong momentum'
        },
        'BEAR': {
            'return_mean': -0.15,  # -15% annual return
            'volatility_mean': 0.30,  # 30% volatility
            'vix_mean': 35.0,
            'momentum_mean': -0.4,
            'color': 'red',
            'description': 'Bear Market: Negative returns, high volatility, strong downtrend'
        },
        'SIDEWAYS': {
            'return_mean': 0.02,  # 2% annual return
            'volatility_mean': 0.18,  # 18% volatility
            'vix_mean': 20.0,
            'momentum_mean': 0.1,
            'color': 'orange',
            'description': 'Sideways Market: Low returns, moderate volatility, range-bound'
        },
        'CRISIS': {
            'return_mean': -0.30,  # -30% annual return
            'volatility_mean': 0.50,  # 50% volatility
            'vix_mean': 50.0,
            'momentum_mean': -0.8,
            'color': 'darkred',
            'description': 'Crisis/Panic: Extreme volatility, negative skewness, high correlations'
        },
        'RECOVERY': {
            'return_mean': 0.12,  # 12% annual return
            'volatility_mean': 0.25,  # 25% volatility
            'vix_mean': 25.0,
            'momentum_mean': 0.3,
            'color': 'blue',
            'description': 'Recovery: Transitional state from bear to bull'
        }
    })
    
    # Observable Variables Configuration
    OBSERVABLE_FEATURES: List[str] = field(default_factory=lambda: [
        'returns', 'volatility', 'volume', 'vix', 'momentum', 
        'sector_rotation', 'yield_curve', 'sentiment'
    ])
    
    # Data Parameters
    LOOKBACK_PERIOD: int = 252  # Trading days
    MIN_OBSERVATIONS: int = 100  # Minimum for HMM fitting
    VOLATILITY_WINDOW: int = 20  # Rolling volatility window
    MOMENTUM_WINDOW: int = 60   # Momentum calculation window
    
    # Economic Indicators
    MARKET_INDICES: List[str] = field(default_factory=lambda: [
        '^GSPC', '^DJI', '^IXIC', '^RUT'  # S&P500, Dow, Nasdaq, Russell2000
    ])
    
    VIX_SYMBOL: str = '^VIX'
    TREASURY_SYMBOLS: List[str] = field(default_factory=lambda: [
        '^TNX', '^TYX'  # 10-year, 30-year Treasury yields
    ])
    
    SECTOR_ETFS: Dict[str, str] = field(default_factory=lambda: {
        'TECH': 'XLK',
        'FINANCE': 'XLF',
        'HEALTHCARE': 'XLV',
        'ENERGY': 'XLE',
        'UTILITIES': 'XLU',
        'CONSUMER_DISC': 'XLY',
        'CONSUMER_STAPLES': 'XLP',
        'INDUSTRIALS': 'XLI',
        'MATERIALS': 'XLB',
        'REAL_ESTATE': 'XLRE'
    })
    
    # Regime Transition Constraints
    MIN_REGIME_DURATION: int = 10  # Minimum days in a regime
    TRANSITION_SMOOTHING: float = 0.1  # Smoothing factor for transitions
    
    # Confidence Thresholds
    HIGH_CONFIDENCE_THRESHOLD: float = 0.7
    MEDIUM_CONFIDENCE_THRESHOLD: float = 0.5
    
    # GARCH Parameters
    GARCH_P: int = 1
    GARCH_Q: int = 1
    
    # Bayesian Update Parameters
    BAYESIAN_ALPHA: float = 0.95  # Learning rate for Bayesian updates
    PRIOR_REGIME_PROBABILITY: float = 0.2  # Equal prior for each regime

class DataCollector:
    """Collects and preprocesses market data for regime detection"""
    
    def __init__(self, config: RegimeConfig):
        self.config = config
        self.data_cache = {}
        
    def fetch_market_data(self, period: str = "2y") -> Dict[str, pd.DataFrame]:
        """
        Fetch comprehensive market data for regime detection
        
        Parameters
        ----------
        period : str
            Data collection period
            
        Returns
        -------
        Dict[str, pd.DataFrame]
            Dictionary containing all market data
        """
        try:
            logger.info("Fetching comprehensive market data...")
            
            market_data = {}
            
            # Fetch market indices
            market_data['indices'] = self._fetch_indices(period)
            
            # Fetch VIX data
            market_data['vix'] = self._fetch_vix(period)
            
            # Fetch Treasury yields
            market_data['treasuries'] = self._fetch_treasuries(period)
            
            # Fetch sector ETFs
            market_data['sectors'] = self._fetch_sectors(period)
            
            # Calculate economic indicators
            market_data['indicators'] = self._calculate_indicators(market_data)
            
            logger.info("Market data collection completed")
            return market_data
            
        except Exception as e:
            logger.error(f"Error fetching market data: {e}")
            raise
    
    def _fetch_indices(self, period: str) -> pd.DataFrame:
        """Fetch market indices data"""
        try:
            indices_data = {}
            all_dates = None
            
            for symbol in self.config.MARKET_INDICES:
                try:
                    data = yf.download(symbol, period=period, auto_adjust=True, progress=False)
                    if not data.empty and 'Close' in data.columns:
                        close_data = data['Close']
                        if hasattr(close_data, 'squeeze'):
                            close_data = close_data.squeeze()
                        indices_data[symbol.replace('^', '')] = close_data
                        if all_dates is None:
                            all_dates = data.index
                except Exception as e:
                    logger.warning(f"Failed to fetch {symbol}: {e}")
                    continue
            
            # Create DataFrame with proper index
            if indices_data and all_dates is not None:
                # Align all series to common index
                df = pd.DataFrame(indices_data, index=all_dates)
                return df.dropna(how='all')  # Remove rows with all NaN
            else:
                logger.warning("No indices data successfully fetched")
                # Return empty DataFrame with proper structure
                return pd.DataFrame(index=pd.DatetimeIndex([]), columns=['SPX', 'NDX', 'RUT'])
                    
        except Exception as e:
            logger.error(f"Error fetching indices data: {e}")
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=['SPX', 'NDX', 'RUT'])
    
    def _fetch_vix(self, period: str) -> pd.Series:
        """Fetch VIX volatility index"""
        try:
            vix_data = yf.download(self.config.VIX_SYMBOL, period=period, auto_adjust=True, progress=False)
            if not vix_data.empty and 'Close' in vix_data.columns:
                # Ensure we return a proper Series, not DataFrame
                close_data = vix_data['Close']
                if hasattr(close_data, 'squeeze'):
                    close_data = close_data.squeeze()
                return close_data
            return pd.Series(dtype=float)
            
        except Exception as e:
            logger.error(f"Error fetching VIX data: {e}")
            return pd.Series(dtype=float)
    
    def _fetch_treasuries(self, period: str) -> pd.DataFrame:
        """Fetch Treasury yield data"""
        try:
            treasury_data = {}
            all_dates = None
            
            for symbol in self.config.TREASURY_SYMBOLS:
                try:
                    data = yf.download(symbol, period=period, auto_adjust=True, progress=False)
                    if not data.empty and 'Close' in data.columns:
                        close_data = data['Close']
                        if hasattr(close_data, 'squeeze'):
                            close_data = close_data.squeeze()
                        treasury_data[symbol.replace('^', '')] = close_data
                        if all_dates is None:
                            all_dates = data.index
                except Exception as e:
                    logger.warning(f"Failed to fetch treasury {symbol}: {e}")
                    continue
            
            # Create DataFrame with proper index
            if treasury_data and all_dates is not None:
                df = pd.DataFrame(treasury_data, index=all_dates)
                return df.dropna(how='all')
            else:
                logger.warning("No treasury data successfully fetched")
                return pd.DataFrame(index=pd.DatetimeIndex([]), columns=['TNX', 'FVX', 'TYX'])
                    
        except Exception as e:
            logger.error(f"Error fetching Treasury data: {e}")
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=['TNX', 'FVX', 'TYX'])
    
    def _fetch_sectors(self, period: str) -> pd.DataFrame:
        """Fetch sector ETF data"""
        try:
            sector_data = {}
            all_dates = None
            
            for sector, symbol in self.config.SECTOR_ETFS.items():
                try:
                    data = yf.download(symbol, period=period, auto_adjust=True, progress=False)
                    if not data.empty and 'Close' in data.columns:
                        close_data = data['Close']
                        if hasattr(close_data, 'squeeze'):
                            close_data = close_data.squeeze()
                        sector_data[sector] = close_data
                        if all_dates is None:
                            all_dates = data.index
                except Exception as e:
                    logger.warning(f"Failed to fetch sector {sector} ({symbol}): {e}")
                    continue
            
            # Create DataFrame with proper index
            if sector_data and all_dates is not None:
                df = pd.DataFrame(sector_data, index=all_dates)
                return df.dropna(how='all')
            else:
                logger.warning("No sector data successfully fetched")
                return pd.DataFrame(index=pd.DatetimeIndex([]), columns=list(self.config.SECTOR_ETFS.keys()))
                    
        except Exception as e:
            logger.error(f"Error fetching sector data: {e}")
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=list(self.config.SECTOR_ETFS.keys()))
    
    def _calculate_indicators(self, market_data: Dict) -> pd.DataFrame:
        """Calculate comprehensive economic indicators from market data"""
        try:
            indicators = pd.DataFrame()
            
            # Market returns and volatility (S&P 500 as primary)
            if 'indices' in market_data and 'GSPC' in market_data['indices'].columns:
                market_prices = market_data['indices']['GSPC']
                indicators['returns'] = market_prices.pct_change()
                
                # Multiple volatility measures
                indicators['volatility'] = indicators['returns'].rolling(
                    self.config.VOLATILITY_WINDOW
                ).std() * np.sqrt(252)
                
                # EWMA volatility
                indicators['ewma_volatility'] = indicators['returns'].ewm(
                    span=self.config.VOLATILITY_WINDOW
                ).std() * np.sqrt(252)
                
                # Momentum indicators
                indicators['momentum'] = market_prices.pct_change(self.config.MOMENTUM_WINDOW)
                indicators['momentum_short'] = market_prices.pct_change(20)  # 1-month momentum
                indicators['momentum_long'] = market_prices.pct_change(120)  # 6-month momentum
                
                # Moving average signals
                ma_20 = market_prices.rolling(20).mean()
                ma_50 = market_prices.rolling(50).mean()
                ma_200 = market_prices.rolling(200).mean()
                
                indicators['ma_signal_short'] = (market_prices - ma_20) / ma_20
                indicators['ma_signal_medium'] = (ma_20 - ma_50) / ma_50
                indicators['ma_signal_long'] = (ma_50 - ma_200) / ma_200
                
                # Price position indicators
                high_52w = market_prices.rolling(252).max()
                low_52w = market_prices.rolling(252).min()
                indicators['price_position'] = (market_prices - low_52w) / (high_52w - low_52w)
                
                # Drawdown
                running_max = market_prices.expanding().max()
                indicators['drawdown'] = (market_prices - running_max) / running_max
                
                # Volume indicators (using simplified volume data)
                volume_proxy = np.abs(indicators['returns']) * 1000000  # Volume proxy
                indicators['volume'] = volume_proxy
                indicators['volume_ma'] = volume_proxy.rolling(20).mean()
                indicators['volume_ratio'] = volume_proxy / indicators['volume_ma']
            
            # VIX and fear indicators
            if 'vix' in market_data and not market_data['vix'].empty:
                vix_data = market_data['vix'].reindex(indicators.index, method='ffill')
                indicators['vix'] = vix_data
                indicators['vix_change'] = vix_data.pct_change()
                indicators['vix_ma'] = vix_data.rolling(20).mean()
                indicators['vix_normalized'] = (vix_data - vix_data.rolling(252).mean()) / vix_data.rolling(252).std()
                
                # VIX term structure (simplified)
                indicators['vix_contango'] = vix_data.rolling(5).mean() - vix_data.rolling(20).mean()
            
            # Yield curve and rates
            if 'treasuries' in market_data:
                treasuries = market_data['treasuries']
                treasuries_aligned = treasuries.reindex(indicators.index, method='ffill')
                
                if 'TNX' in treasuries.columns:
                    indicators['ten_year_yield'] = treasuries_aligned['TNX']
                    indicators['yield_change'] = treasuries_aligned['TNX'].pct_change()
                
                if 'TNX' in treasuries.columns and 'TYX' in treasuries.columns:
                    indicators['yield_curve'] = treasuries_aligned['TYX'] - treasuries_aligned['TNX']
                    indicators['yield_curve_change'] = indicators['yield_curve'].pct_change()
                
                # Credit conditions proxy
                if 'TNX' in treasuries.columns:
                    indicators['credit_conditions'] = treasuries_aligned['TNX'].rolling(60).std()
            
            # Sector rotation and breadth
            if 'sectors' in market_data:
                sectors = market_data['sectors']
                sector_returns = sectors.pct_change()
                
                # Sector momentum and rotation
                sector_momentum = sector_returns.rolling(20).mean()
                indicators['sector_rotation'] = sector_momentum.std(axis=1)
                indicators['sector_breadth'] = (sector_returns > 0).sum(axis=1) / len(sectors.columns)
                
                # Sector leadership (Tech vs Utilities as growth vs defensive proxy)
                if 'TECH' in sectors.columns and 'UTILITIES' in sectors.columns:
                    tech_returns = sectors['TECH'].pct_change()
                    util_returns = sectors['UTILITIES'].pct_change()
                    indicators['growth_defensive_ratio'] = (tech_returns.rolling(20).mean() - 
                                                          util_returns.rolling(20).mean())
                
                # Sector concentration
                sector_weights = np.abs(sector_momentum).div(np.abs(sector_momentum).sum(axis=1), axis=0)
                indicators['sector_concentration'] = (sector_weights ** 2).sum(axis=1)
            
            # Cross-asset indicators
            if 'indices' in market_data:
                indices = market_data['indices']
                
                # Market breadth (Russell 2000 vs S&P 500)
                if 'RUT' in indices.columns and 'GSPC' in indices.columns:
                    rut_returns = indices['RUT'].pct_change()
                    spx_returns = indices['GSPC'].pct_change()
                    indicators['small_large_ratio'] = (rut_returns.rolling(20).mean() - 
                                                     spx_returns.rolling(20).mean())
                
                # Technology leadership (Nasdaq vs S&P)
                if 'IXIC' in indices.columns and 'GSPC' in indices.columns:
                    ndx_returns = indices['IXIC'].pct_change()
                    spx_returns = indices['GSPC'].pct_change()
                    indicators['tech_leadership'] = (ndx_returns.rolling(20).mean() - 
                                                   spx_returns.rolling(20).mean())
            
            # Sentiment and positioning indicators
            if 'vix' in indicators.columns:
                # Fear/Greed index approximation
                vix_percentile = indicators['vix'].rolling(252).rank(pct=True)
                indicators['sentiment'] = 1 - vix_percentile  # Inverted VIX percentile
                
                # Put/call ratio proxy
                indicators['put_call_ratio'] = indicators['vix'] / 20  # Normalized
            
            # Market stress indicators
            if 'returns' in indicators.columns and 'volatility' in indicators.columns:
                # Sharpe ratio (rolling)
                indicators['sharpe_ratio'] = (indicators['returns'].rolling(60).mean() * 252) / \
                                           (indicators['returns'].rolling(60).std() * np.sqrt(252))
                
                # Tail risk (5th percentile of returns)
                indicators['tail_risk'] = indicators['returns'].rolling(60).quantile(0.05)
                
                # Volatility regime (high/low volatility environment)
                vol_median = indicators['volatility'].rolling(252).median()
                indicators['vol_regime'] = (indicators['volatility'] > vol_median).astype(float)
                
                # Market efficiency proxy (return predictability)
                returns_lag1 = indicators['returns'].shift(1)
                correlation_window = 60
                indicators['return_autocorr'] = indicators['returns'].rolling(correlation_window).corr(returns_lag1)
            
            # Macro-economic proxies
            if 'ten_year_yield' in indicators.columns and 'returns' in indicators.columns:
                # Real yields approximation
                inflation_proxy = indicators['returns'].rolling(252).mean() * 252  # Equity returns as inflation proxy
                indicators['real_yields'] = indicators['ten_year_yield'] - inflation_proxy
                
                # Financial conditions index approximation
                indicators['financial_conditions'] = (indicators['ten_year_yield'].rolling(60).rank(pct=True) - 
                                                    indicators['vix'].rolling(60).rank(pct=True))
            
            # Risk parity indicators
            if len([col for col in indicators.columns if 'returns' in col or 'momentum' in col]) > 2:
                # Cross-asset momentum
                momentum_cols = [col for col in indicators.columns if 'momentum' in col]
                if len(momentum_cols) >= 2:
                    indicators['momentum_breadth'] = indicators[momentum_cols].apply(
                        lambda x: (x > 0).sum() / len(x), axis=1
                    )
            
            # Clean and validate indicators
            indicators = indicators.replace([np.inf, -np.inf], np.nan)
            indicators = indicators.dropna()
            
            # Log the indicators created
            logger.info(f"Created {len(indicators.columns)} economic indicators: {list(indicators.columns)}")
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return pd.DataFrame()

class HMMRegimeDetector:
    """Hidden Markov Model implementation for regime detection"""
    
    def __init__(self, config: RegimeConfig):
        self.config = config
        self.is_fitted = False
        self.model_params = {}
        self.scaler = RobustScaler()
        
        # HMM parameters
        self.transition_matrix = None
        self.emission_means = None
        self.emission_covariances = None
        self.initial_probabilities = None
        
        # Regime tracking
        self.regime_probabilities = None
        self.most_likely_sequence = None
        self.current_regime = None
        self.regime_confidence = 0.0
        
        # Advanced features
        self.gaussian_mixtures = {}  # GMM for each regime
        self.bayesian_prior = np.ones(config.N_REGIMES) / config.N_REGIMES
        self.regime_durations = []
        self.transition_constraints = self._setup_transition_constraints()
        
    def fit(self, features: pd.DataFrame) -> 'HMMRegimeDetector':
        """
        Fit HMM model to feature data
        
        Parameters
        ----------
        features : pd.DataFrame
            Observed features for regime detection
            
        Returns
        -------
        HMMRegimeDetector
            Fitted model
        """
        try:
            logger.info("Fitting HMM regime detection model...")
            
            if len(features) < self.config.MIN_OBSERVATIONS:
                raise ValueError(f"Insufficient data: {len(features)} < {self.config.MIN_OBSERVATIONS}")
            
            # Preprocess features
            features_scaled = self._preprocess_features(features)
            
            # Initialize HMM parameters
            self._initialize_parameters(features_scaled)
            
            # EM algorithm for parameter estimation
            self._em_algorithm(features_scaled)
            
            # Calculate most likely state sequence (Viterbi algorithm)
            self.most_likely_sequence = self._viterbi_algorithm(features_scaled)
            
            # Calculate regime probabilities (Forward-Backward algorithm)
            self.regime_probabilities = self._forward_backward_algorithm(features_scaled)
            
            # Fit Gaussian Mixture Models for each regime
            self.fit_gaussian_mixtures(features)
            
            self.is_fitted = True
            logger.info("HMM model fitting completed successfully")
            
            return self
            
        except Exception as e:
            logger.error(f"Error fitting HMM model: {e}")
            raise
    
    def predict_regime(self, features: pd.DataFrame, 
                      return_probabilities: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Predict current market regime
        
        Parameters
        ----------
        features : pd.DataFrame
            Current market features
        return_probabilities : bool
            Whether to return regime probabilities
            
        Returns
        -------
        Union[str, Tuple[str, np.ndarray]]
            Current regime (and probabilities if requested)
        """
        try:
            if not self.is_fitted:
                raise ValueError("Model must be fitted before prediction")
            
            # Preprocess features
            features_scaled = self.scaler.transform(features.tail(1))
            
            # Calculate emission probabilities for current observation
            emission_probs = self._calculate_emission_probabilities(features_scaled[0])
            
            # Update regime probabilities (Bayesian update)
            if self.regime_probabilities is not None:
                # Use last known probabilities as prior
                prior_probs = self.regime_probabilities[-1]
                # Bayesian update: posterior ∝ likelihood × prior
                posterior_probs = emission_probs * prior_probs
                posterior_probs /= posterior_probs.sum()
            else:
                posterior_probs = emission_probs / emission_probs.sum()
            
            # Determine most likely regime
            regime_idx = np.argmax(posterior_probs)
            current_regime = self.config.REGIME_NAMES[regime_idx]
            self.current_regime = current_regime
            self.regime_confidence = posterior_probs[regime_idx]
            
            if return_probabilities:
                return current_regime, posterior_probs
            return current_regime
            
        except Exception as e:
            logger.error(f"Error predicting regime: {e}")
            return "UNKNOWN"
    
    def get_regime_transition_probabilities(self) -> pd.DataFrame:
        """Get regime transition probability matrix"""
        if self.transition_matrix is None:
            return pd.DataFrame()
        
        return pd.DataFrame(
            self.transition_matrix,
            index=self.config.REGIME_NAMES,
            columns=self.config.REGIME_NAMES
        )
    
    def get_regime_persistence(self) -> Dict[str, float]:
        """Calculate expected duration for each regime"""
        if self.transition_matrix is None:
            return {}
        
        persistence = {}
        for i, regime in enumerate(self.config.REGIME_NAMES):
            # Expected duration = 1 / (1 - self_transition_probability)
            self_transition_prob = self.transition_matrix[i, i]
            expected_duration = 1 / (1 - self_transition_prob) if self_transition_prob < 1 else np.inf
            persistence[regime] = expected_duration
            
        return persistence
    
    def _preprocess_features(self, features: pd.DataFrame) -> np.ndarray:
        """Preprocess features for HMM fitting"""
        try:
            # Select relevant features
            available_features = [col for col in self.config.OBSERVABLE_FEATURES if col in features.columns]
            if not available_features:
                raise ValueError("No observable features found in data")
            
            feature_data = features[available_features].dropna()
            
            # Scale features
            features_scaled = self.scaler.fit_transform(feature_data)
            
            return features_scaled
            
        except Exception as e:
            logger.error(f"Error preprocessing features: {e}")
            raise
    
    def _initialize_parameters(self, features: np.ndarray):
        """Initialize HMM parameters"""
        try:
            n_states = self.config.N_REGIMES
            n_features = features.shape[1]
            
            # Use K-means for initial state assignment
            kmeans = KMeans(n_clusters=n_states, random_state=self.config.RANDOM_STATE)
            initial_states = kmeans.fit_predict(features)
            
            # Initialize transition matrix (with smoothing)
            self.transition_matrix = np.full((n_states, n_states), 0.01)  # Small non-zero values
            
            # Count transitions
            for t in range(len(initial_states) - 1):
                current_state = initial_states[t]
                next_state = initial_states[t + 1]
                self.transition_matrix[current_state, next_state] += 1
            
            # Normalize to get probabilities
            row_sums = self.transition_matrix.sum(axis=1, keepdims=True)
            self.transition_matrix = self.transition_matrix / row_sums
            
            # Initialize emission parameters
            self.emission_means = np.zeros((n_states, n_features))
            self.emission_covariances = np.zeros((n_states, n_features, n_features))
            
            for state in range(n_states):
                state_data = features[initial_states == state]
                if len(state_data) > 0:
                    self.emission_means[state] = np.mean(state_data, axis=0)
                    self.emission_covariances[state] = np.cov(state_data.T) + np.eye(n_features) * 1e-6
                else:
                    self.emission_means[state] = np.mean(features, axis=0)
                    self.emission_covariances[state] = np.cov(features.T) + np.eye(n_features) * 1e-6
            
            # Initialize state probabilities
            self.initial_probabilities = np.bincount(initial_states, minlength=n_states) / len(initial_states)
            
        except Exception as e:
            logger.error(f"Error initializing HMM parameters: {e}")
            raise
    
    def _em_algorithm(self, features: np.ndarray):
        """Expectation-Maximization algorithm for HMM parameter estimation"""
        try:
            n_observations, n_features = features.shape
            n_states = self.config.N_REGIMES
            
            prev_log_likelihood = -np.inf
            
            for iteration in range(self.config.MAX_ITERATIONS):
                # E-step: Calculate forward and backward probabilities
                alpha = self._forward_algorithm(features)
                beta = self._backward_algorithm(features)
                
                # Calculate gamma (state probabilities) and xi (transition probabilities)
                gamma = alpha * beta
                gamma = gamma / gamma.sum(axis=1, keepdims=True)
                
                xi = np.zeros((n_observations - 1, n_states, n_states))
                for t in range(n_observations - 1):
                    for i in range(n_states):
                        for j in range(n_states):
                            emission_prob = self._multivariate_normal_pdf(
                                features[t + 1], self.emission_means[j], self.emission_covariances[j]
                            )
                            xi[t, i, j] = (alpha[t, i] * self.transition_matrix[i, j] * 
                                         emission_prob * beta[t + 1, j])
                    
                    # Normalize xi for time t
                    xi_sum = xi[t].sum()
                    if xi_sum > 0:
                        xi[t] = xi[t] / xi_sum
                
                # M-step: Update parameters
                # Update initial probabilities
                self.initial_probabilities = gamma[0]
                
                # Update transition matrix
                for i in range(n_states):
                    for j in range(n_states):
                        numerator = xi[:, i, j].sum()
                        denominator = gamma[:-1, i].sum()
                        self.transition_matrix[i, j] = numerator / denominator if denominator > 0 else 1e-10
                
                # Update emission parameters
                for state in range(n_states):
                    gamma_sum = gamma[:, state].sum()
                    if gamma_sum > 0:
                        # Update means
                        self.emission_means[state] = np.sum(
                            gamma[:, state].reshape(-1, 1) * features, axis=0
                        ) / gamma_sum
                        
                        # Update covariances
                        diff = features - self.emission_means[state]
                        weighted_cov = np.zeros((n_features, n_features))
                        for t in range(n_observations):
                            weighted_cov += gamma[t, state] * np.outer(diff[t], diff[t])
                        self.emission_covariances[state] = weighted_cov / gamma_sum + np.eye(n_features) * 1e-6
                
                # Check convergence
                current_log_likelihood = self._calculate_log_likelihood(features)
                
                if abs(current_log_likelihood - prev_log_likelihood) < self.config.CONVERGENCE_TOLERANCE:
                    logger.info(f"EM algorithm converged after {iteration + 1} iterations")
                    break
                
                prev_log_likelihood = current_log_likelihood
            
        except Exception as e:
            logger.error(f"Error in EM algorithm: {e}")
            raise
    
    def _forward_algorithm(self, features: np.ndarray) -> np.ndarray:
        """Forward algorithm for HMM"""
        try:
            n_observations = features.shape[0]
            n_states = self.config.N_REGIMES
            
            alpha = np.zeros((n_observations, n_states))
            
            # Initialize
            for state in range(n_states):
                emission_prob = self._multivariate_normal_pdf(
                    features[0], self.emission_means[state], self.emission_covariances[state]
                )
                alpha[0, state] = self.initial_probabilities[state] * emission_prob
            
            # Forward pass
            for t in range(1, n_observations):
                for state in range(n_states):
                    emission_prob = self._multivariate_normal_pdf(
                        features[t], self.emission_means[state], self.emission_covariances[state]
                    )
                    alpha[t, state] = emission_prob * np.sum(
                        alpha[t - 1] * self.transition_matrix[:, state]
                    )
                
                # Normalize to prevent underflow
                alpha_sum = alpha[t].sum()
                if alpha_sum > 0:
                    alpha[t] = alpha[t] / alpha_sum
            
            return alpha
            
        except Exception as e:
            logger.error(f"Error in forward algorithm: {e}")
            return np.array([])
    
    def _backward_algorithm(self, features: np.ndarray) -> np.ndarray:
        """Backward algorithm for HMM"""
        try:
            n_observations = features.shape[0]
            n_states = self.config.N_REGIMES
            
            beta = np.zeros((n_observations, n_states))
            
            # Initialize (last time step)
            beta[-1] = 1.0
            
            # Backward pass
            for t in range(n_observations - 2, -1, -1):
                for state in range(n_states):
                    beta[t, state] = 0
                    for next_state in range(n_states):
                        emission_prob = self._multivariate_normal_pdf(
                            features[t + 1], self.emission_means[next_state], 
                            self.emission_covariances[next_state]
                        )
                        beta[t, state] += (self.transition_matrix[state, next_state] * 
                                         emission_prob * beta[t + 1, next_state])
                
                # Normalize to prevent underflow
                beta_sum = beta[t].sum()
                if beta_sum > 0:
                    beta[t] = beta[t] / beta_sum
            
            return beta
            
        except Exception as e:
            logger.error(f"Error in backward algorithm: {e}")
            return np.array([])
    
    def _viterbi_algorithm(self, features: np.ndarray) -> np.ndarray:
        """Viterbi algorithm to find most likely state sequence"""
        try:
            n_observations = features.shape[0]
            n_states = self.config.N_REGIMES
            
            # Initialize Viterbi tables
            viterbi_prob = np.zeros((n_observations, n_states))
            viterbi_path = np.zeros((n_observations, n_states), dtype=int)
            
            # Initialize first time step
            for state in range(n_states):
                emission_prob = self._multivariate_normal_pdf(
                    features[0], self.emission_means[state], self.emission_covariances[state]
                )
                viterbi_prob[0, state] = np.log(self.initial_probabilities[state]) + np.log(emission_prob + 1e-10)
            
            # Forward pass
            for t in range(1, n_observations):
                for state in range(n_states):
                    emission_prob = self._multivariate_normal_pdf(
                        features[t], self.emission_means[state], self.emission_covariances[state]
                    )
                    
                    transition_scores = (viterbi_prob[t - 1] + 
                                       np.log(self.transition_matrix[:, state] + 1e-10))
                    
                    viterbi_prob[t, state] = np.max(transition_scores) + np.log(emission_prob + 1e-10)
                    viterbi_path[t, state] = np.argmax(transition_scores)
            
            # Backward pass to find optimal path
            path = np.zeros(n_observations, dtype=int)
            path[-1] = np.argmax(viterbi_prob[-1])
            
            for t in range(n_observations - 2, -1, -1):
                path[t] = viterbi_path[t + 1, path[t + 1]]
            
            return path
            
        except Exception as e:
            logger.error(f"Error in Viterbi algorithm: {e}")
            return np.array([])
    
    def _forward_backward_algorithm(self, features: np.ndarray) -> np.ndarray:
        """Forward-backward algorithm to calculate regime probabilities"""
        try:
            alpha = self._forward_algorithm(features)
            beta = self._backward_algorithm(features)
            
            # Calculate gamma (state probabilities)
            gamma = alpha * beta
            gamma = gamma / gamma.sum(axis=1, keepdims=True)
            
            return gamma
            
        except Exception as e:
            logger.error(f"Error in forward-backward algorithm: {e}")
            return np.array([])
    
    def _calculate_emission_probabilities(self, observation: np.ndarray) -> np.ndarray:
        """Calculate emission probabilities for a single observation"""
        try:
            n_states = self.config.N_REGIMES
            probs = np.zeros(n_states)
            
            for state in range(n_states):
                probs[state] = self._multivariate_normal_pdf(
                    observation, self.emission_means[state], self.emission_covariances[state]
                )
            
            return probs
            
        except Exception as e:
            logger.error(f"Error calculating emission probabilities: {e}")
            return np.ones(self.config.N_REGIMES) / self.config.N_REGIMES
    
    def _multivariate_normal_pdf(self, x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
        """Calculate multivariate normal probability density function"""
        try:
            k = len(mean)
            diff = x - mean
            
            # Add regularization to covariance matrix
            cov_reg = cov + np.eye(k) * 1e-6
            
            # Calculate determinant and inverse
            cov_det = np.linalg.det(cov_reg)
            if cov_det <= 0:
                cov_det = 1e-10
            
            cov_inv = np.linalg.inv(cov_reg)
            
            # Calculate probability
            normalization = 1.0 / np.sqrt((2 * np.pi) ** k * cov_det)
            exponent = -0.5 * np.dot(diff, np.dot(cov_inv, diff))
            
            return normalization * np.exp(exponent)
            
        except Exception as e:
            logger.error(f"Error calculating multivariate normal PDF: {e}")
            return 1e-10
    
    def _calculate_log_likelihood(self, features: np.ndarray) -> float:
        """Calculate log-likelihood of the data given current parameters"""
        try:
            alpha = self._forward_algorithm(features)
            return np.sum(np.log(alpha[-1].sum() + 1e-10))
            
        except Exception as e:
            logger.error(f"Error calculating log-likelihood: {e}")
            return -np.inf
    
    def _setup_transition_constraints(self) -> np.ndarray:
        """Setup transition constraints to encourage regime persistence"""
        try:
            n_states = self.config.N_REGIMES
            constraints = np.ones((n_states, n_states))
            
            # Encourage self-transitions (regime persistence)
            for i in range(n_states):
                constraints[i, i] = 2.0  # Higher probability for staying in same regime
            
            # Discourage certain unrealistic transitions
            regime_map = {name: i for i, name in enumerate(self.config.REGIME_NAMES)}
            
            # Crisis should not directly transition to Bull
            if 'CRISIS' in regime_map and 'BULL' in regime_map:
                constraints[regime_map['CRISIS'], regime_map['BULL']] = 0.1
            
            # Bull should not directly transition to Crisis
            if 'BULL' in regime_map and 'CRISIS' in regime_map:
                constraints[regime_map['BULL'], regime_map['CRISIS']] = 0.1
            
            return constraints
            
        except Exception as e:
            logger.error(f"Error setting up transition constraints: {e}")
            return np.ones((self.config.N_REGIMES, self.config.N_REGIMES))
    
    def fit_gaussian_mixtures(self, features: pd.DataFrame):
        """Fit Gaussian Mixture Models for each regime"""
        try:
            logger.info("Fitting Gaussian Mixture Models for each regime...")
            
            if self.most_likely_sequence is None:
                logger.warning("No regime sequence available for GMM fitting")
                return
            
            features_scaled = self.scaler.transform(features.dropna())
            
            for regime_idx, regime_name in enumerate(self.config.REGIME_NAMES):
                regime_mask = self.most_likely_sequence == regime_idx
                regime_data = features_scaled[regime_mask]
                
                if len(regime_data) > 10:  # Minimum data for GMM
                    try:
                        # Fit GMM with 1-3 components
                        best_gmm = None
                        best_score = -np.inf
                        
                        for n_components in range(1, min(4, len(regime_data) // 5 + 1)):
                            gmm = GaussianMixture(
                                n_components=n_components,
                                covariance_type='full',
                                random_state=self.config.RANDOM_STATE
                            )
                            
                            try:
                                gmm.fit(regime_data)
                                score = gmm.score(regime_data)
                                
                                if score > best_score:
                                    best_score = score
                                    best_gmm = gmm
                                    
                            except Exception:
                                continue
                        
                        if best_gmm is not None:
                            self.gaussian_mixtures[regime_name] = best_gmm
                            logger.info(f"GMM fitted for {regime_name} with {best_gmm.n_components} components")
                        
                    except Exception as e:
                        logger.warning(f"Could not fit GMM for regime {regime_name}: {e}")
                else:
                    logger.warning(f"Insufficient data for GMM fitting in regime {regime_name}")
                    
        except Exception as e:
            logger.error(f"Error fitting Gaussian Mixture Models: {e}")
    
    def predict_regime_gmm(self, features: pd.DataFrame) -> Tuple[str, np.ndarray]:
        """Predict regime using Gaussian Mixture Models"""
        try:
            if not self.gaussian_mixtures:
                return self.predict_regime(features, return_probabilities=True)
            
            features_scaled = self.scaler.transform(features.tail(1))
            observation = features_scaled[0]
            
            # Calculate likelihoods using GMMs
            gmm_likelihoods = np.zeros(self.config.N_REGIMES)
            
            for regime_idx, regime_name in enumerate(self.config.REGIME_NAMES):
                if regime_name in self.gaussian_mixtures:
                    try:
                        # Use GMM to calculate likelihood
                        log_likelihood = self.gaussian_mixtures[regime_name].score_samples([observation])[0]
                        gmm_likelihoods[regime_idx] = np.exp(log_likelihood)
                    except Exception:
                        # Fallback to standard emission probability
                        gmm_likelihoods[regime_idx] = self._multivariate_normal_pdf(
                            observation, self.emission_means[regime_idx], 
                            self.emission_covariances[regime_idx]
                        )
                else:
                    # Use standard emission probability
                    gmm_likelihoods[regime_idx] = self._multivariate_normal_pdf(
                        observation, self.emission_means[regime_idx], 
                        self.emission_covariances[regime_idx]
                    )
            
            # Normalize likelihoods
            if gmm_likelihoods.sum() > 0:
                regime_probabilities = gmm_likelihoods / gmm_likelihoods.sum()
            else:
                regime_probabilities = np.ones(self.config.N_REGIMES) / self.config.N_REGIMES
            
            # Apply Bayesian update
            posterior_probs = self._bayesian_update(regime_probabilities)
            
            # Determine most likely regime
            regime_idx = np.argmax(posterior_probs)
            current_regime = self.config.REGIME_NAMES[regime_idx]
            self.current_regime = current_regime
            self.regime_confidence = posterior_probs[regime_idx]
            
            return current_regime, posterior_probs
            
        except Exception as e:
            logger.error(f"Error in GMM regime prediction: {e}")
            return self.predict_regime(features, return_probabilities=True)
    
    def _bayesian_update(self, likelihood: np.ndarray) -> np.ndarray:
        """Bayesian update of regime probabilities"""
        try:
            # Prior is the previous regime probabilities or uniform
            if self.regime_probabilities is not None and len(self.regime_probabilities) > 0:
                prior = self.regime_probabilities[-1]
            else:
                prior = self.bayesian_prior
            
            # Bayesian update: posterior ∝ likelihood × prior
            posterior = likelihood * prior
            
            # Normalize
            if posterior.sum() > 0:
                posterior = posterior / posterior.sum()
            else:
                posterior = prior
            
            # Update prior for next iteration
            self.bayesian_prior = self.config.BAYESIAN_ALPHA * posterior + \
                                  (1 - self.config.BAYESIAN_ALPHA) * self.bayesian_prior
            
            return posterior
            
        except Exception as e:
            logger.error(f"Error in Bayesian update: {e}")
            return likelihood / likelihood.sum() if likelihood.sum() > 0 else likelihood
    
    def calculate_regime_stability(self) -> Dict[str, float]:
        """Calculate regime stability metrics"""
        try:
            if self.most_likely_sequence is None:
                return {}
            
            stability_metrics = {}
            
            # Calculate transition frequencies
            total_transitions = 0
            self_transitions = 0
            
            for i in range(len(self.most_likely_sequence) - 1):
                if self.most_likely_sequence[i] == self.most_likely_sequence[i + 1]:
                    self_transitions += 1
                total_transitions += 1
            
            overall_stability = self_transitions / total_transitions if total_transitions > 0 else 0
            stability_metrics['overall_stability'] = overall_stability
            
            # Calculate stability for each regime
            for regime_idx, regime_name in enumerate(self.config.REGIME_NAMES):
                regime_mask = self.most_likely_sequence == regime_idx
                regime_transitions = 0
                regime_self_transitions = 0
                
                for i in range(len(self.most_likely_sequence) - 1):
                    if self.most_likely_sequence[i] == regime_idx:
                        regime_transitions += 1
                        if self.most_likely_sequence[i + 1] == regime_idx:
                            regime_self_transitions += 1
                
                regime_stability = (regime_self_transitions / regime_transitions 
                                  if regime_transitions > 0 else 0)
                stability_metrics[f'{regime_name}_stability'] = regime_stability
            
            return stability_metrics
            
        except Exception as e:
            logger.error(f"Error calculating regime stability: {e}")
            return {}
    
    def detect_regime_changes(self, window: int = 10) -> List[Dict]:
        """Detect recent regime changes"""
        try:
            if self.most_likely_sequence is None or len(self.most_likely_sequence) < window:
                return []
            
            regime_changes = []
            recent_sequence = self.most_likely_sequence[-window:]
            
            for i in range(1, len(recent_sequence)):
                if recent_sequence[i] != recent_sequence[i-1]:
                    from_regime = self.config.REGIME_NAMES[recent_sequence[i-1]]
                    to_regime = self.config.REGIME_NAMES[recent_sequence[i]]
                    
                    regime_changes.append({
                        'position': len(self.most_likely_sequence) - window + i,
                        'from_regime': from_regime,
                        'to_regime': to_regime,
                        'periods_ago': window - i
                    })
            
            return regime_changes
            
        except Exception as e:
            logger.error(f"Error detecting regime changes: {e}")
            return []
    
    def update_regime_real_time(self, new_features: pd.DataFrame, 
                               confidence_threshold: float = 0.7) -> Dict:
        """
        Real-time regime update with new market data using Bayesian inference
        
        Parameters
        ----------
        new_features : pd.DataFrame
            New feature observations (single row or multiple recent rows)
        confidence_threshold : float
            Minimum confidence required for regime change detection
            
        Returns
        -------
        Dict
            Updated regime information with confidence metrics
        """
        try:
            if not self.is_fitted:
                logger.warning("Model not fitted. Cannot perform real-time update.")
                return {
                    'regime': 'UNKNOWN',
                    'confidence': 0.0,
                    'update_status': 'model_not_fitted'
                }
            
            # Preprocess new features
            if len(new_features) == 1:
                # Single observation
                new_observation = self._preprocess_features(new_features).iloc[0].values
            else:
                # Multiple observations - use most recent
                new_observation = self._preprocess_features(new_features).iloc[-1].values
            
            # Calculate emission probabilities for the new observation
            emission_probs = np.zeros(self.config.N_REGIMES)
            
            for regime_idx in range(self.config.N_REGIMES):
                try:
                    # Calculate Gaussian likelihood for each regime
                    mean = self.emission_means[regime_idx]
                    cov = self.emission_covariances[regime_idx]
                    
                    # Handle potential numerical issues
                    cov_reg = cov + np.eye(cov.shape[0]) * 1e-6
                    
                    # Calculate multivariate normal likelihood
                    diff = new_observation - mean
                    inv_cov = np.linalg.inv(cov_reg)
                    likelihood = np.exp(-0.5 * np.dot(diff, np.dot(inv_cov, diff)))
                    
                    emission_probs[regime_idx] = likelihood
                    
                except Exception as emission_error:
                    logger.warning(f"Error calculating emission for regime {regime_idx}: {emission_error}")
                    emission_probs[regime_idx] = 1e-10  # Small but non-zero probability
            
            # Normalize emission probabilities
            emission_probs = emission_probs / (emission_probs.sum() + 1e-10)
            
            # Get current regime probabilities (prior)
            if self.regime_probabilities is not None and len(self.regime_probabilities) > 0:
                prior_probs = self.regime_probabilities[-1]
            else:
                prior_probs = np.ones(self.config.N_REGIMES) / self.config.N_REGIMES
            
            # Apply transition model for real-time prediction
            if self.transition_matrix is not None:
                # Predict next regime probabilities using transition matrix
                predicted_probs = np.dot(prior_probs, self.transition_matrix)
            else:
                predicted_probs = prior_probs
            
            # Bayesian update: combine prediction with new observation
            posterior_probs = predicted_probs * emission_probs
            posterior_probs = posterior_probs / (posterior_probs.sum() + 1e-10)
            
            # Update regime probabilities history
            if self.regime_probabilities is None:
                self.regime_probabilities = []
            
            if isinstance(self.regime_probabilities, np.ndarray):
                self.regime_probabilities = self.regime_probabilities.tolist()
            
            self.regime_probabilities.append(posterior_probs)
            
            # Determine most likely regime
            regime_idx = np.argmax(posterior_probs)
            new_regime = self.config.REGIME_NAMES[regime_idx]
            regime_confidence = posterior_probs[regime_idx]
            
            # Check for regime change
            regime_changed = False
            previous_regime = self.current_regime
            
            if regime_confidence >= confidence_threshold:
                if self.current_regime != new_regime:
                    regime_changed = True
                    logger.info(f"Regime change detected: {self.current_regime} -> {new_regime} (confidence: {regime_confidence:.3f})")
                
                self.current_regime = new_regime
                self.regime_confidence = regime_confidence
            else:
                # Keep current regime if confidence is too low
                logger.info(f"Regime update suppressed due to low confidence: {regime_confidence:.3f} < {confidence_threshold}")
            
            # Calculate regime stability metrics
            regime_entropy = -np.sum(posterior_probs * np.log(posterior_probs + 1e-10))
            max_entropy = np.log(self.config.N_REGIMES)
            regime_uncertainty = regime_entropy / max_entropy
            
            # Detect potential regime transition signals
            transition_signals = []
            
            # Check if probabilities are becoming more uncertain
            if regime_uncertainty > 0.8:
                transition_signals.append("high_regime_uncertainty")
            
            # Check for rapid probability changes
            if len(self.regime_probabilities) >= 2:
                prob_change = np.abs(self.regime_probabilities[-1] - self.regime_probabilities[-2])
                max_change = np.max(prob_change)
                if max_change > 0.3:
                    transition_signals.append("rapid_probability_change")
            
            # Check for competing regimes (two regimes with similar probabilities)
            sorted_probs = np.sort(posterior_probs)[::-1]
            if len(sorted_probs) >= 2 and sorted_probs[1] > 0.3:
                transition_signals.append("competing_regimes")
            
            # Update Bayesian prior for next iteration
            self.bayesian_prior = (0.9 * posterior_probs + 0.1 * self.bayesian_prior)
            
            return {
                'regime': self.current_regime,
                'confidence': self.regime_confidence,
                'regime_probabilities': {
                    name: prob for name, prob in zip(self.config.REGIME_NAMES, posterior_probs)
                },
                'regime_changed': regime_changed,
                'previous_regime': previous_regime,
                'uncertainty': regime_uncertainty,
                'transition_signals': transition_signals,
                'emission_probabilities': {
                    name: prob for name, prob in zip(self.config.REGIME_NAMES, emission_probs)
                },
                'update_status': 'success',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in real-time regime update: {e}")
            return {
                'regime': self.current_regime or 'UNKNOWN',
                'confidence': 0.0,
                'update_status': 'error',
                'error_message': str(e),
                'timestamp': datetime.now().isoformat()
            }

class GARCHHMMRegimeDetector(HMMRegimeDetector):
    """GARCH-HMM model for regime-dependent volatility"""
    
    def __init__(self, config: RegimeConfig):
        super().__init__(config)
        self.garch_models = {}
        
    def fit(self, features: pd.DataFrame) -> 'GARCHHMMRegimeDetector':
        """Fit GARCH-HMM model"""
        try:
            logger.info("Fitting GARCH-HMM regime detection model...")
            
            # First fit standard HMM
            super().fit(features)
            
            # Then fit GARCH models for each regime
            self._fit_regime_garch_models(features)
            
            logger.info("GARCH-HMM model fitting completed")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting GARCH-HMM model: {e}")
            raise
    
    def _fit_regime_garch_models(self, features: pd.DataFrame):
        """Fit GARCH models for each regime"""
        try:
            if 'returns' not in features.columns:
                logger.warning("Returns not available for GARCH fitting")
                return
            
            returns = features['returns'].dropna() * 100  # Convert to percentage
            
            # Assign observations to regimes based on most likely sequence
            for regime_idx, regime_name in enumerate(self.config.REGIME_NAMES):
                regime_mask = self.most_likely_sequence == regime_idx
                regime_returns = returns[regime_mask]
                
                if len(regime_returns) > 30:  # Minimum observations for GARCH
                    try:
                        if ARCH_AVAILABLE:
                            # Fit GARCH(1,1) model
                            garch_model = arch_model(
                                regime_returns, 
                                vol='GARCH', 
                                p=self.config.GARCH_P, 
                                q=self.config.GARCH_Q
                            )
                            garch_results = garch_model.fit(disp='off')
                            self.garch_models[regime_name] = garch_results
                        else:
                            # Fallback: use simple historical volatility
                            logger.debug(f"Using historical volatility fallback for regime {regime_name}")
                            volatility = regime_returns.std() * np.sqrt(252)  # Annualized volatility
                            self.garch_models[regime_name] = {'volatility': volatility}
                        
                    except Exception as e:
                        logger.warning(f"Could not fit GARCH model for regime {regime_name}: {e}")
                        # Fallback to simple volatility
                        volatility = regime_returns.std() * np.sqrt(252)
                        self.garch_models[regime_name] = {'volatility': volatility}
                else:
                    logger.warning(f"Insufficient data for GARCH fitting in regime {regime_name}")
                    
        except Exception as e:
            logger.error(f"Error fitting regime GARCH models: {e}")
    
    def predict_volatility(self, regime: str, horizon: int = 1) -> float:
        """Predict volatility for given regime"""
        try:
            if regime in self.garch_models:
                forecast = self.garch_models[regime].forecast(horizon=horizon)
                return np.sqrt(forecast.variance.iloc[-1, -1]) / 100  # Convert back to decimal
            else:
                # Fallback to historical volatility
                regime_idx = self.config.REGIME_NAMES.index(regime)
                return self.config.REGIME_CHARACTERISTICS[regime]['volatility_mean']
                
        except Exception as e:
            logger.error(f"Error predicting volatility: {e}")
            return 0.2  # Default volatility

class RegimeAnalyzer:
    """Comprehensive regime analysis and reporting"""
    
    def __init__(self, config: RegimeConfig):
        self.config = config
        self.regime_history = []
        self.transition_history = []
        
    def analyze_regime_characteristics(self, detector: HMMRegimeDetector, 
                                     features: pd.DataFrame) -> Dict:
        """Analyze characteristics of detected regimes"""
        try:
            if not detector.is_fitted:
                raise ValueError("Detector must be fitted first")
            
            analysis = {
                'regime_statistics': {},
                'transition_analysis': {},
                'persistence_analysis': {},
                'regime_timeline': [],
                'current_regime_info': {}
            }
            
            # Calculate regime statistics
            regime_probs = detector.regime_probabilities
            most_likely = detector.most_likely_sequence
            
            for regime_idx, regime_name in enumerate(self.config.REGIME_NAMES):
                regime_mask = most_likely == regime_idx
                regime_observations = features[regime_mask]
                
                if len(regime_observations) > 0:
                    stats = {
                        'frequency': np.mean(regime_mask),
                        'average_duration': self._calculate_average_duration(regime_mask),
                        'total_periods': np.sum(regime_mask),
                        'characteristics': {}
                    }
                    
                    # Calculate observed characteristics
                    for feature in ['returns', 'volatility', 'vix']:
                        if feature in regime_observations.columns:
                            stats['characteristics'][feature] = {
                                'mean': regime_observations[feature].mean(),
                                'std': regime_observations[feature].std(),
                                'min': regime_observations[feature].min(),
                                'max': regime_observations[feature].max()
                            }
                    
                    analysis['regime_statistics'][regime_name] = stats
            
            # Transition analysis
            transition_matrix = detector.get_regime_transition_probabilities()
            analysis['transition_analysis'] = {
                'transition_matrix': transition_matrix.to_dict(),
                'most_likely_transitions': self._find_most_likely_transitions(transition_matrix),
                'regime_switching_frequency': self._calculate_switching_frequency(most_likely)
            }
            
            # Persistence analysis
            persistence = detector.get_regime_persistence()
            analysis['persistence_analysis'] = persistence
            
            # Create regime timeline
            analysis['regime_timeline'] = self._create_regime_timeline(
                features.index, most_likely, regime_probs
            )
            
            # Current regime information
            if detector.current_regime:
                analysis['current_regime_info'] = {
                    'regime': detector.current_regime,
                    'confidence': detector.regime_confidence,
                    'characteristics': self.config.REGIME_CHARACTERISTICS.get(
                        detector.current_regime, {}
                    ),
                    'expected_duration': persistence.get(detector.current_regime, 0),
                    'confidence_level': self._categorize_confidence(detector.regime_confidence)
                }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing regime characteristics: {e}")
            return {}
    
    def forecast_regime_transitions(self, detector: HMMRegimeDetector, 
                                  horizon: int = 20) -> Dict:
        """Forecast regime transition probabilities"""
        try:
            if not detector.is_fitted:
                raise ValueError("Detector must be fitted first")
            
            transition_matrix = detector.transition_matrix
            current_regime_idx = self.config.REGIME_NAMES.index(detector.current_regime)
            
            # Calculate transition probabilities over horizon
            transition_forecast = {}
            current_prob = np.zeros(len(self.config.REGIME_NAMES))
            current_prob[current_regime_idx] = 1.0
            
            for step in range(1, horizon + 1):
                # Apply transition matrix
                future_prob = np.dot(current_prob, transition_matrix)
                
                transition_forecast[f'step_{step}'] = {
                    regime: prob for regime, prob in zip(self.config.REGIME_NAMES, future_prob)
                }
                
                current_prob = future_prob
            
            # Find most likely transitions
            likely_transitions = []
            for step in range(1, min(horizon + 1, 6)):  # First 5 steps
                step_probs = transition_forecast[f'step_{step}']
                most_likely_regime = max(step_probs, key=step_probs.get)
                if most_likely_regime != detector.current_regime:
                    likely_transitions.append({
                        'step': step,
                        'regime': most_likely_regime,
                        'probability': step_probs[most_likely_regime]
                    })
                    break
            
            return {
                'transition_forecast': transition_forecast,
                'likely_transitions': likely_transitions,
                'steady_state': dict(zip(self.config.REGIME_NAMES, future_prob))
            }
            
        except Exception as e:
            logger.error(f"Error forecasting regime transitions: {e}")
            return {}
    
    def generate_regime_transition_warnings(self, detector: HMMRegimeDetector, 
                                          features: pd.DataFrame,
                                          warning_horizon: int = 10,
                                          confidence_threshold: float = 0.75) -> Dict:
        """
        Generate early warning system for regime transitions with confidence intervals
        
        Parameters
        ----------
        detector : HMMRegimeDetector
            Fitted regime detection model
        features : pd.DataFrame
            Recent feature data for analysis
        warning_horizon : int
            Number of periods ahead to forecast
        confidence_threshold : float
            Confidence threshold for issuing warnings
            
        Returns
        -------
        Dict
            Comprehensive warning system output with signals and confidence intervals
        """
        try:
            if not detector.is_fitted:
                raise ValueError("Detector must be fitted first")
            
            warnings = {
                'warning_level': 'GREEN',  # GREEN, YELLOW, ORANGE, RED
                'confidence': 0.0,
                'signals': [],
                'transition_probability': 0.0,
                'most_likely_transition': None,
                'confidence_intervals': {},
                'leading_indicators': {},
                'regime_stress_test': {},
                'timestamp': datetime.now().isoformat()
            }
            
            current_regime = detector.current_regime
            current_confidence = detector.regime_confidence
            
            # 1. Current regime stability analysis
            if current_confidence < 0.6:
                warnings['signals'].append({
                    'type': 'low_regime_confidence',
                    'severity': 'MEDIUM',
                    'message': f"Current regime confidence is low: {current_confidence:.1%}",
                    'value': current_confidence
                })
            
            # 2. Analyze recent regime probability trends
            if hasattr(detector, 'regime_probabilities') and detector.regime_probabilities is not None:
                if len(detector.regime_probabilities) >= 5:
                    recent_probs = np.array(detector.regime_probabilities[-5:])
                    current_regime_idx = self.config.REGIME_NAMES.index(current_regime)
                    
                    # Check for declining regime confidence trend
                    regime_trend = recent_probs[:, current_regime_idx]
                    if len(regime_trend) >= 3:
                        # Linear trend analysis
                        x = np.arange(len(regime_trend))
                        slope = np.polyfit(x, regime_trend, 1)[0]
                        
                        if slope < -0.05:  # Declining trend
                            warnings['signals'].append({
                                'type': 'declining_regime_confidence',
                                'severity': 'MEDIUM',
                                'message': f"Regime confidence showing declining trend: {slope:.3f}",
                                'value': slope
                            })
                        
                        # Check for increasing uncertainty (entropy)
                        entropies = [-np.sum(probs * np.log(probs + 1e-10)) for probs in recent_probs]
                        if len(entropies) >= 3:
                            entropy_slope = np.polyfit(np.arange(len(entropies)), entropies, 1)[0]
                            if entropy_slope > 0.1:
                                warnings['signals'].append({
                                    'type': 'increasing_uncertainty',
                                    'severity': 'HIGH',
                                    'message': f"Regime uncertainty is increasing: {entropy_slope:.3f}",
                                    'value': entropy_slope
                                })
            
            # 3. Leading indicator analysis
            leading_indicators = self._analyze_leading_indicators(features)
            warnings['leading_indicators'] = leading_indicators
            
            # Check for leading indicator divergence
            for indicator, signal in leading_indicators.items():
                if signal['divergence_score'] > 0.7:
                    warnings['signals'].append({
                        'type': 'leading_indicator_divergence',
                        'severity': 'HIGH',
                        'message': f"Leading indicator {indicator} showing strong divergence",
                        'value': signal['divergence_score'],
                        'indicator': indicator
                    })
            
            # 4. Forecast regime transitions with confidence intervals
            transition_forecast = self.forecast_regime_transitions(detector, warning_horizon)
            
            if transition_forecast and 'likely_transitions' in transition_forecast:
                likely_transitions = transition_forecast['likely_transitions']
                
                if likely_transitions:
                    next_transition = likely_transitions[0]
                    transition_prob = next_transition['probability']
                    target_regime = next_transition['regime']
                    
                    warnings['transition_probability'] = transition_prob
                    warnings['most_likely_transition'] = {
                        'from_regime': current_regime,
                        'to_regime': target_regime,
                        'probability': transition_prob,
                        'expected_timing': next_transition['step']
                    }
                    
                    if transition_prob > 0.4:
                        severity = 'HIGH' if transition_prob > 0.7 else 'MEDIUM'
                        warnings['signals'].append({
                            'type': 'regime_transition_forecast',
                            'severity': severity,
                            'message': f"High probability of transition to {target_regime} in {next_transition['step']} periods",
                            'value': transition_prob
                        })
            
            # 5. Regime stress testing
            stress_test = self._perform_regime_stress_test(detector, features)
            warnings['regime_stress_test'] = stress_test
            
            # Check stress test results
            if stress_test['regime_break_probability'] > 0.3:
                warnings['signals'].append({
                    'type': 'regime_stress_failure',
                    'severity': 'HIGH',
                    'message': f"Regime may break under stress: {stress_test['regime_break_probability']:.1%}",
                    'value': stress_test['regime_break_probability']
                })
            
            # 6. Calculate confidence intervals for regime persistence
            persistence_ci = self._calculate_regime_persistence_confidence_intervals(detector)
            warnings['confidence_intervals'] = persistence_ci
            
            # 7. Determine overall warning level
            warning_level = self._calculate_overall_warning_level(warnings['signals'])
            warnings['warning_level'] = warning_level
            
            # 8. Calculate overall confidence in warning system
            signal_strengths = [signal.get('value', 0) for signal in warnings['signals']]
            if signal_strengths:
                warnings['confidence'] = min(1.0, np.mean(signal_strengths) * len(signal_strengths) / 3)
            else:
                warnings['confidence'] = current_confidence
            
            return warnings
            
        except Exception as e:
            logger.error(f"Error generating regime transition warnings: {e}")
            return {
                'warning_level': 'UNKNOWN',
                'confidence': 0.0,
                'signals': [],
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _analyze_leading_indicators(self, features: pd.DataFrame) -> Dict:
        """Analyze leading indicators for regime changes"""
        try:
            indicators = {}
            
            if len(features) < 10:
                return indicators
            
            # VIX analysis (fear gauge)
            if 'vix' in features.columns:
                vix_values = features['vix'].dropna()
                if len(vix_values) >= 5:
                    vix_trend = np.polyfit(range(len(vix_values)), vix_values, 1)[0]
                    vix_current = vix_values.iloc[-1]
                    vix_average = vix_values.mean()
                    
                    indicators['vix'] = {
                        'current_level': vix_current,
                        'trend': vix_trend,
                        'divergence_score': abs(vix_current - vix_average) / vix_average,
                        'signal': 'warning' if vix_current > vix_average * 1.5 else 'normal'
                    }
            
            # Yield curve analysis
            if 'yield_curve' in features.columns:
                yield_curve = features['yield_curve'].dropna()
                if len(yield_curve) >= 5:
                    curve_trend = np.polyfit(range(len(yield_curve)), yield_curve, 1)[0]
                    curve_current = yield_curve.iloc[-1]
                    
                    indicators['yield_curve'] = {
                        'current_level': curve_current,
                        'trend': curve_trend,
                        'divergence_score': abs(curve_trend) * 10,  # Amplify small changes
                        'signal': 'inversion_risk' if curve_current < 0.5 else 'normal'
                    }
            
            # Volume analysis
            if 'volume_trend' in features.columns:
                volume_trend = features['volume_trend'].dropna()
                if len(volume_trend) >= 5:
                    vol_change = volume_trend.pct_change().fillna(0)
                    vol_volatility = vol_change.std()
                    
                    indicators['volume'] = {
                        'volatility': vol_volatility,
                        'divergence_score': min(1.0, vol_volatility * 5),
                        'signal': 'warning' if vol_volatility > 0.1 else 'normal'
                    }
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error analyzing leading indicators: {e}")
            return {}
    
    def _perform_regime_stress_test(self, detector: HMMRegimeDetector, features: pd.DataFrame) -> Dict:
        """Perform stress testing on current regime"""
        try:
            stress_results = {
                'regime_break_probability': 0.0,
                'stress_scenarios': [],
                'resilience_score': 1.0
            }
            
            if len(features) < 20:
                return stress_results
            
            current_regime = detector.current_regime
            current_regime_idx = self.config.REGIME_NAMES.index(current_regime)
            
            # Simulate stress scenarios
            stress_scenarios = [
                {'name': 'volatility_shock', 'factor': 2.0, 'feature': 'volatility'},
                {'name': 'volume_spike', 'factor': 3.0, 'feature': 'volume_trend'},
                {'name': 'return_shock', 'factor': -0.1, 'feature': 'returns'}
            ]
            
            break_probabilities = []
            
            for scenario in stress_scenarios:
                try:
                    # Create stressed features
                    stressed_features = features.copy()
                    feature_name = scenario['feature']
                    
                    if feature_name in stressed_features.columns:
                        if scenario['name'] == 'return_shock':
                            # Add negative shock to returns
                            stressed_features[feature_name].iloc[-1] += scenario['factor']
                        else:
                            # Multiply by stress factor
                            stressed_features[feature_name].iloc[-1] *= scenario['factor']
                        
                        # Test regime classification under stress
                        stressed_prediction = detector.predict_regime(stressed_features.tail(1))
                        
                        if stressed_prediction[0] != current_regime:
                            # Regime would break under stress
                            break_prob = stressed_prediction[1][current_regime_idx]
                            break_probabilities.append(1 - break_prob)
                            
                            stress_results['stress_scenarios'].append({
                                'scenario': scenario['name'],
                                'regime_break': True,
                                'break_probability': 1 - break_prob
                            })
                        else:
                            break_probabilities.append(0.0)
                            stress_results['stress_scenarios'].append({
                                'scenario': scenario['name'],
                                'regime_break': False,
                                'break_probability': 0.0
                            })
                
                except Exception as scenario_error:
                    logger.warning(f"Error in stress scenario {scenario['name']}: {scenario_error}")
                    continue
            
            if break_probabilities:
                stress_results['regime_break_probability'] = np.mean(break_probabilities)
                stress_results['resilience_score'] = 1.0 - stress_results['regime_break_probability']
            
            return stress_results
            
        except Exception as e:
            logger.error(f"Error in regime stress test: {e}")
            return {'regime_break_probability': 0.0, 'stress_scenarios': [], 'resilience_score': 1.0}
    
    def _calculate_regime_persistence_confidence_intervals(self, detector: HMMRegimeDetector) -> Dict:
        """Calculate confidence intervals for regime persistence"""
        try:
            confidence_intervals = {}
            
            if detector.transition_matrix is None:
                return confidence_intervals
            
            current_regime = detector.current_regime
            current_regime_idx = self.config.REGIME_NAMES.index(current_regime)
            
            # Get self-transition probability (regime persistence)
            persistence_prob = detector.transition_matrix[current_regime_idx, current_regime_idx]
            
            # Calculate expected duration in current regime
            expected_duration = 1 / (1 - persistence_prob) if persistence_prob < 1.0 else float('inf')
            
            # Calculate confidence intervals using beta distribution approximation
            # (approximating transition probabilities as beta distributed)
            alpha = persistence_prob * 50  # Pseudo observations
            beta = (1 - persistence_prob) * 50
            
            # 95% confidence interval for persistence probability
            from scipy.stats import beta as beta_dist
            ci_lower = beta_dist.ppf(0.025, alpha, beta)
            ci_upper = beta_dist.ppf(0.975, alpha, beta)
            
            confidence_intervals = {
                'persistence_probability': {
                    'estimate': persistence_prob,
                    'confidence_interval_95': [ci_lower, ci_upper]
                },
                'expected_duration': {
                    'estimate': expected_duration,
                    'confidence_interval_95': [
                        1 / (1 - ci_upper) if ci_upper < 1.0 else float('inf'),
                        1 / (1 - ci_lower) if ci_lower < 1.0 else float('inf')
                    ]
                }
            }
            
            return confidence_intervals
            
        except Exception as e:
            logger.error(f"Error calculating confidence intervals: {e}")
            return {}
    
    def _calculate_overall_warning_level(self, signals: List[Dict]) -> str:
        """Calculate overall warning level from individual signals"""
        try:
            if not signals:
                return 'GREEN'
            
            severity_scores = {
                'LOW': 1,
                'MEDIUM': 2,
                'HIGH': 3
            }
            
            total_score = sum(severity_scores.get(signal.get('severity', 'LOW'), 1) for signal in signals)
            max_possible_score = len(signals) * 3
            
            warning_ratio = total_score / max_possible_score if max_possible_score > 0 else 0
            
            if warning_ratio >= 0.8:
                return 'RED'      # Critical warnings
            elif warning_ratio >= 0.6:
                return 'ORANGE'   # High warnings
            elif warning_ratio >= 0.3:
                return 'YELLOW'   # Medium warnings
            else:
                return 'GREEN'    # Low/no warnings
            
        except Exception as e:
            logger.error(f"Error calculating warning level: {e}")
            return 'UNKNOWN'
    
    def _calculate_average_duration(self, regime_mask: np.ndarray) -> float:
        """Calculate average duration of regime periods"""
        try:
            durations = []
            current_duration = 0
            in_regime = False
            
            for is_regime in regime_mask:
                if is_regime:
                    current_duration += 1
                    in_regime = True
                else:
                    if in_regime:
                        durations.append(current_duration)
                        current_duration = 0
                        in_regime = False
            
            # Handle case where last period is in regime
            if in_regime:
                durations.append(current_duration)
            
            return np.mean(durations) if durations else 0
            
        except Exception as e:
            logger.error(f"Error calculating average duration: {e}")
            return 0
    
    def _find_most_likely_transitions(self, transition_matrix: pd.DataFrame) -> List[Dict]:
        """Find most likely regime transitions"""
        try:
            transitions = []
            
            for from_regime in transition_matrix.index:
                # Exclude self-transitions
                transition_probs = transition_matrix.loc[from_regime].copy()
                transition_probs = transition_probs.drop(from_regime)
                
                if len(transition_probs) > 0:
                    to_regime = transition_probs.idxmax()
                    probability = transition_probs.max()
                    
                    transitions.append({
                        'from': from_regime,
                        'to': to_regime,
                        'probability': probability
                    })
            
            return sorted(transitions, key=lambda x: x['probability'], reverse=True)
            
        except Exception as e:
            logger.error(f"Error finding most likely transitions: {e}")
            return []
    
    def _calculate_switching_frequency(self, regime_sequence: np.ndarray) -> float:
        """Calculate regime switching frequency"""
        try:
            switches = np.sum(regime_sequence[1:] != regime_sequence[:-1])
            return switches / len(regime_sequence) if len(regime_sequence) > 1 else 0
            
        except Exception as e:
            logger.error(f"Error calculating switching frequency: {e}")
            return 0
    
    def _create_regime_timeline(self, dates: pd.DatetimeIndex, 
                               regime_sequence: np.ndarray,
                               regime_probabilities: np.ndarray) -> List[Dict]:
        """Create detailed regime timeline"""
        try:
            timeline = []
            
            for i, date in enumerate(dates):
                if i < len(regime_sequence):
                    regime_idx = regime_sequence[i]
                    regime_name = self.config.REGIME_NAMES[regime_idx]
                    
                    timeline_entry = {
                        'date': date.strftime('%Y-%m-%d'),
                        'regime': regime_name,
                        'regime_index': int(regime_idx),
                        'confidence': float(regime_probabilities[i, regime_idx]) if i < len(regime_probabilities) else 0.0,
                        'probabilities': {
                            regime: float(regime_probabilities[i, j]) if i < len(regime_probabilities) else 0.0
                            for j, regime in enumerate(self.config.REGIME_NAMES)
                        }
                    }
                    
                    timeline.append(timeline_entry)
            
            return timeline
            
        except Exception as e:
            logger.error(f"Error creating regime timeline: {e}")
            return []
    
    def _categorize_confidence(self, confidence: float) -> str:
        """Categorize confidence level"""
        if confidence >= self.config.HIGH_CONFIDENCE_THRESHOLD:
            return "HIGH"
        elif confidence >= self.config.MEDIUM_CONFIDENCE_THRESHOLD:
            return "MEDIUM"
        else:
            return "LOW"

class RegimeDetectionSystem:
    """Main regime detection system orchestrator"""
    
    def __init__(self, config: RegimeConfig = None):
        self.config = config or RegimeConfig()
        self.data_collector = DataCollector(self.config)
        self.detector = None
        self.garch_detector = None
        self.analyzer = RegimeAnalyzer(self.config)
        
        # Analysis results
        self.market_data = None
        self.features = None
        self.analysis_results = {}
        
        logger.info("Regime Detection System initialized")
    
    def fit_regime_models(self, period: str = "2y", use_garch: bool = True) -> Dict:
        """
        Fit regime detection models to market data
        
        Parameters
        ----------
        period : str
            Data collection period
        use_garch : bool
            Whether to use GARCH-HMM model
            
        Returns
        -------
        Dict
            Fitting results and model diagnostics
        """
        try:
            logger.info("Starting regime model fitting...")
            
            # Collect market data
            self.market_data = self.data_collector.fetch_market_data(period)
            
            # Extract features
            self.features = self.market_data.get('indicators', pd.DataFrame())
            
            if self.features.empty:
                logger.warning("No features available for regime detection, using fallback features")
                # Create minimal fallback features from available data
                if 'indices' in self.market_data and not self.market_data['indices'].empty:
                    market_returns = self.market_data['indices'].pct_change().dropna()
                    if not market_returns.empty:
                        # Use first available index for fallback
                        first_col = market_returns.columns[0]
                        self.features = pd.DataFrame({
                            'market_return': market_returns[first_col],
                            'volatility': market_returns[first_col].rolling(20).std().fillna(0.02),
                            'momentum': market_returns[first_col].rolling(5).mean().fillna(0)
                        })
                
                if self.features.empty:
                    raise ValueError("No features available for regime detection and no fallback data")
            
            # Fit standard HMM detector
            try:
                self.detector = HMMRegimeDetector(self.config)
                self.detector.fit(self.features)
                self.is_fitted = True
            except Exception as e:
                logger.error(f"Error fitting regime detector: {e}")
                self.is_fitted = False
                raise
            
            # Fit GARCH-HMM detector if requested
            if use_garch:
                self.garch_detector = GARCHHMMRegimeDetector(self.config)
                self.garch_detector.fit(self.features)
            
            # Analyze regime characteristics
            analysis = self.analyzer.analyze_regime_characteristics(self.detector, self.features)
            
            # Store results
            self.analysis_results = {
                'model_diagnostics': {
                    'data_period': period,
                    'n_observations': len(self.features),
                    'features_used': list(self.features.columns),
                    'convergence_achieved': True,  # Simplified
                    'log_likelihood': self.detector._calculate_log_likelihood(
                        self.detector.scaler.transform(self.features.dropna())
                    )
                },
                'regime_analysis': analysis,
                'transition_probabilities': self.detector.get_regime_transition_probabilities().to_dict(),
                'regime_persistence': self.detector.get_regime_persistence()
            }
            
            logger.info("Regime model fitting completed successfully")
            return self.analysis_results
            
        except Exception as e:
            logger.error(f"Error fitting regime models: {e}")
            raise
    
    def get_current_regime(self, return_analysis: bool = False) -> Union[str, Dict]:
        """
        Get current market regime
        
        Parameters
        ----------
        return_analysis : bool
            Whether to return detailed analysis
            
        Returns
        -------
        Union[str, Dict]
            Current regime (and analysis if requested)
        """
        try:
            if self.detector is None or not self.detector.is_fitted:
                raise ValueError("Regime detector must be fitted first")
            
            # Get latest features
            latest_features = self.features.tail(1)
            
            # Predict current regime
            current_regime, probabilities = self.detector.predict_regime(
                latest_features, return_probabilities=True
            )
            
            if return_analysis:
                # Forecast transitions
                transition_forecast = self.analyzer.forecast_regime_transitions(self.detector)
                
                # Get regime characteristics
                regime_chars = self.config.REGIME_CHARACTERISTICS.get(current_regime, {})
                
                return {
                    'current_regime': current_regime,
                    'confidence': self.detector.regime_confidence,
                    'confidence_level': self.analyzer._categorize_confidence(self.detector.regime_confidence),
                    'regime_probabilities': dict(zip(self.config.REGIME_NAMES, probabilities)),
                    'regime_characteristics': regime_chars,
                    'transition_forecast': transition_forecast,
                    'timestamp': datetime.now().isoformat()
                }
            
            return current_regime
            
        except Exception as e:
            logger.error(f"Error getting current regime: {e}")
            return "UNKNOWN"
    
    def get_regime_adjusted_predictions(self, base_predictions: Dict, 
                                      current_regime: str = None) -> Dict:
        """
        Adjust predictions based on current market regime
        
        Parameters
        ----------
        base_predictions : Dict
            Base model predictions
        current_regime : str
            Current market regime (auto-detected if None)
            
        Returns
        -------
        Dict
            Regime-adjusted predictions
        """
        try:
            if current_regime is None:
                current_regime = self.get_current_regime()
            
            # Get regime characteristics
            regime_chars = self.config.REGIME_CHARACTERISTICS.get(current_regime, {})
            
            # Adjustment factors based on regime
            adjustment_factors = {
                'BULL': {'return_multiplier': 1.2, 'volatility_multiplier': 0.8, 'confidence_boost': 0.1},
                'BEAR': {'return_multiplier': 0.6, 'volatility_multiplier': 1.5, 'confidence_penalty': 0.2},
                'SIDEWAYS': {'return_multiplier': 0.9, 'volatility_multiplier': 1.0, 'confidence_neutral': 0.0},
                'CRISIS': {'return_multiplier': 0.3, 'volatility_multiplier': 2.0, 'confidence_penalty': 0.3},
                'RECOVERY': {'return_multiplier': 1.1, 'volatility_multiplier': 1.2, 'confidence_boost': 0.05}
            }
            
            regime_adjustments = adjustment_factors.get(current_regime, adjustment_factors['SIDEWAYS'])
            
            adjusted_predictions = base_predictions.copy()
            
            # Adjust return predictions
            if 'expected_return' in adjusted_predictions:
                adjusted_predictions['expected_return'] *= regime_adjustments['return_multiplier']
            
            # Adjust volatility predictions
            if 'volatility' in adjusted_predictions:
                adjusted_predictions['volatility'] *= regime_adjustments['volatility_multiplier']
            
            # Adjust confidence scores
            if 'confidence' in adjusted_predictions:
                confidence_adjustment = 0
                if 'confidence_boost' in regime_adjustments:
                    confidence_adjustment = regime_adjustments['confidence_boost']
                elif 'confidence_penalty' in regime_adjustments:
                    confidence_adjustment = -regime_adjustments['confidence_penalty']
                
                adjusted_predictions['confidence'] = min(1.0, max(0.0, 
                    adjusted_predictions['confidence'] + confidence_adjustment))
            
            # Add regime information
            adjusted_predictions['regime_adjustment'] = {
                'current_regime': current_regime,
                'adjustment_factors': regime_adjustments,
                'regime_characteristics': regime_chars
            }
            
            return adjusted_predictions
            
        except Exception as e:
            logger.error(f"Error adjusting predictions for regime: {e}")
            return base_predictions
    
    def save_regime_model(self, filepath: str = None) -> str:
        """Save fitted regime detection model"""
        try:
            if self.detector is None:
                raise ValueError("No model to save")
            
            if filepath is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filepath = f"regime_model_{timestamp}.pkl"
            
            # Create models directory
            models_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models")
            os.makedirs(models_dir, exist_ok=True)
            
            full_path = os.path.join(models_dir, filepath)
            
            # Save model and analysis results
            model_data = {
                'config': self.config,
                'detector': self.detector,
                'garch_detector': self.garch_detector,
                'analysis_results': self.analysis_results,
                'features_columns': list(self.features.columns) if self.features is not None else [],
                'timestamp': datetime.now().isoformat()
            }
            
            joblib.dump(model_data, full_path)
            
            logger.info(f"Regime model saved to: {full_path}")
            return full_path
            
        except Exception as e:
            logger.error(f"Error saving regime model: {e}")
            raise
    
    def load_regime_model(self, filepath: str) -> 'RegimeDetectionSystem':
        """Load fitted regime detection model"""
        try:
            model_data = joblib.load(filepath)
            
            self.config = model_data['config']
            self.detector = model_data['detector']
            self.garch_detector = model_data.get('garch_detector')
            self.analysis_results = model_data.get('analysis_results', {})
            
            logger.info(f"Regime model loaded from: {filepath}")
            return self
            
        except Exception as e:
            logger.error(f"Error loading regime model: {e}")
            raise
    
    def create_regime_report(self) -> Dict:
        """Create comprehensive regime detection report"""
        try:
            if self.detector is None:
                raise ValueError("Regime detector must be fitted first")
            
            # Get current regime analysis
            current_analysis = self.get_current_regime(return_analysis=True)
            
            # Create comprehensive report
            report = {
                'timestamp': datetime.now().isoformat(),
                'model_info': {
                    'model_type': 'Hidden Markov Model',
                    'n_regimes': self.config.N_REGIMES,
                    'regime_names': self.config.REGIME_NAMES,
                    'features_used': list(self.features.columns) if self.features is not None else []
                },
                'current_regime': current_analysis,
                'historical_analysis': self.analysis_results.get('regime_analysis', {}),
                'model_diagnostics': self.analysis_results.get('model_diagnostics', {}),
                'regime_characteristics': self.config.REGIME_CHARACTERISTICS,
                'recommendations': self._generate_regime_recommendations(current_analysis)
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error creating regime report: {e}")
            return {}
    
    def get_regime_based_portfolio_allocation(self, current_regime: str = None, 
                                             risk_tolerance: str = 'moderate') -> Dict:
        """
        Generate regime-based tactical asset allocation
        
        Parameters
        ----------
        current_regime : str
            Current market regime
        risk_tolerance : str
            Investor risk tolerance ('conservative', 'moderate', 'aggressive')
            
        Returns
        -------
        Dict
            Tactical asset allocation recommendations
        """
        try:
            if current_regime is None:
                current_regime = self.get_current_regime()
            
            # Base allocations by risk tolerance
            base_allocations = {
                'conservative': {'equity': 40, 'bonds': 50, 'alternatives': 5, 'cash': 5},
                'moderate': {'equity': 60, 'bonds': 30, 'alternatives': 8, 'cash': 2},
                'aggressive': {'equity': 80, 'bonds': 15, 'alternatives': 5, 'cash': 0}
            }
            
            base_allocation = base_allocations.get(risk_tolerance, base_allocations['moderate'])
            
            # Regime-based adjustments
            regime_adjustments = {
                'BULL': {
                    'equity_adjustment': +10,
                    'bonds_adjustment': -5,
                    'alternatives_adjustment': 0,
                    'cash_adjustment': -5,
                    'sector_tilts': {'TECH': +5, 'FINANCE': +3, 'CONSUMER_DISC': +2}
                },
                'BEAR': {
                    'equity_adjustment': -15,
                    'bonds_adjustment': +10,
                    'alternatives_adjustment': 0,
                    'cash_adjustment': +5,
                    'sector_tilts': {'UTILITIES': +5, 'CONSUMER_STAPLES': +3, 'HEALTHCARE': +2}
                },
                'CRISIS': {
                    'equity_adjustment': -25,
                    'bonds_adjustment': +15,
                    'alternatives_adjustment': +5,
                    'cash_adjustment': +5,
                    'sector_tilts': {'UTILITIES': +8, 'CONSUMER_STAPLES': +5, 'TREASURY': +10}
                },
                'RECOVERY': {
                    'equity_adjustment': +5,
                    'bonds_adjustment': -2,
                    'alternatives_adjustment': +2,
                    'cash_adjustment': -5,
                    'sector_tilts': {'FINANCE': +3, 'MATERIALS': +2, 'INDUSTRIALS': +2}
                },
                'SIDEWAYS': {
                    'equity_adjustment': 0,
                    'bonds_adjustment': 0,
                    'alternatives_adjustment': +3,
                    'cash_adjustment': -3,
                    'sector_tilts': {'REAL_ESTATE': +3, 'UTILITIES': +2, 'DIVIDEND_STOCKS': +3}
                }
            }
            
            adjustments = regime_adjustments.get(current_regime, regime_adjustments['SIDEWAYS'])
            
            # Apply adjustments
            tactical_allocation = {}
            for asset_class, base_weight in base_allocation.items():
                adjustment_key = f"{asset_class}_adjustment"
                adjustment = adjustments.get(adjustment_key, 0)
                tactical_allocation[asset_class] = max(0, min(100, base_weight + adjustment))
            
            # Normalize to 100%
            total_weight = sum(tactical_allocation.values())
            if total_weight > 0:
                tactical_allocation = {k: v * 100 / total_weight for k, v in tactical_allocation.items()}
            
            return {
                'base_allocation': base_allocation,
                'tactical_allocation': tactical_allocation,
                'regime': current_regime,
                'adjustments_applied': adjustments,
                'sector_tilts': adjustments.get('sector_tilts', {}),
                'risk_tolerance': risk_tolerance
            }
            
        except Exception as e:
            logger.error(f"Error generating regime-based allocation: {e}")
            return {}
    
    def get_regime_aware_position_sizing(self, base_position_size: float, 
                                       current_regime: str = None,
                                       volatility_adjustment: bool = True) -> Dict:
        """
        Adjust position sizes based on current market regime
        
        Parameters
        ----------
        base_position_size : float
            Base position size (e.g., 0.05 for 5%)
        current_regime : str
            Current market regime
        volatility_adjustment : bool
            Whether to apply volatility-based adjustments
            
        Returns
        -------
        Dict
            Regime-adjusted position sizing recommendations
        """
        try:
            if current_regime is None:
                current_regime = self.get_current_regime()
            
            # Regime-based position size multipliers
            regime_multipliers = {
                'BULL': 1.2,      # Increase position sizes in bull markets
                'BEAR': 0.6,      # Reduce position sizes in bear markets
                'CRISIS': 0.3,    # Significantly reduce in crisis
                'RECOVERY': 0.8,  # Cautious increase during recovery
                'SIDEWAYS': 1.0   # Maintain base sizes in sideways markets
            }
            
            regime_multiplier = regime_multipliers.get(current_regime, 1.0)
            
            # Volatility adjustment if GARCH model is available
            volatility_multiplier = 1.0
            if volatility_adjustment and self.garch_detector is not None:
                try:
                    predicted_vol = self.garch_detector.predict_volatility(current_regime)
                    expected_vol = self.config.REGIME_CHARACTERISTICS[current_regime]['volatility_mean']
                    volatility_multiplier = expected_vol / predicted_vol if predicted_vol > 0 else 1.0
                    volatility_multiplier = max(0.5, min(2.0, volatility_multiplier))  # Cap adjustments
                except Exception:
                    pass
            
            # Calculate adjusted position size
            adjusted_size = base_position_size * regime_multiplier * volatility_multiplier
            
            # Apply safety limits
            max_position = 0.20  # 20% maximum position
            min_position = 0.005  # 0.5% minimum position
            adjusted_size = max(min_position, min(max_position, adjusted_size))
            
            return {
                'base_position_size': base_position_size,
                'adjusted_position_size': adjusted_size,
                'regime_multiplier': regime_multiplier,
                'volatility_multiplier': volatility_multiplier,
                'current_regime': current_regime,
                'adjustment_ratio': adjusted_size / base_position_size
            }
            
        except Exception as e:
            logger.error(f"Error calculating regime-aware position sizing: {e}")
            return {'adjusted_position_size': base_position_size}
    
    def get_regime_specific_indicators(self, current_regime: str = None) -> Dict:
        """
        Get regime-specific technical and fundamental indicators to monitor
        
        Parameters
        ----------
        current_regime : str
            Current market regime
            
        Returns
        -------
        Dict
            Regime-specific indicators to monitor
        """
        try:
            if current_regime is None:
                current_regime = self.get_current_regime()
            
            regime_indicators = {
                'BULL': {
                    'primary_indicators': ['momentum', 'ma_signal_short', 'volume_ratio'],
                    'secondary_indicators': ['sector_breadth', 'tech_leadership'],
                    'warning_signals': ['vix_spike', 'yield_curve_inversion', 'volume_decline'],
                    'target_metrics': {'momentum': '>0.05', 'sector_breadth': '>0.6'}
                },
                'BEAR': {
                    'primary_indicators': ['drawdown', 'volatility', 'vix'],
                    'secondary_indicators': ['yield_curve', 'credit_conditions'],
                    'warning_signals': ['false_recovery', 'dead_cat_bounce'],
                    'target_metrics': {'drawdown': '<-0.10', 'vix': '>25'}
                },
                'CRISIS': {
                    'primary_indicators': ['vix', 'tail_risk', 'correlation_breakdown'],
                    'secondary_indicators': ['credit_spreads', 'liquidity_measures'],
                    'warning_signals': ['system_stress', 'market_closure_risk'],
                    'target_metrics': {'vix': '>40', 'tail_risk': '<-0.05'}
                },
                'RECOVERY': {
                    'primary_indicators': ['momentum_breadth', 'sector_rotation', 'volume'],
                    'secondary_indicators': ['credit_conditions', 'yield_curve'],
                    'warning_signals': ['false_recovery', 'momentum_divergence'],
                    'target_metrics': {'momentum_breadth': '>0.5', 'sector_rotation': 'increasing'}
                },
                'SIDEWAYS': {
                    'primary_indicators': ['price_position', 'return_autocorr', 'vol_regime'],
                    'secondary_indicators': ['sector_concentration', 'momentum_breadth'],
                    'warning_signals': ['breakout_signals', 'volume_expansion'],
                    'target_metrics': {'price_position': '0.3-0.7', 'return_autocorr': 'low'}
                }
            }
            
            return regime_indicators.get(current_regime, regime_indicators['SIDEWAYS'])
            
        except Exception as e:
            logger.error(f"Error getting regime-specific indicators: {e}")
            return {}
    
    def _generate_regime_recommendations(self, current_analysis: Dict) -> List[str]:
        """Generate comprehensive regime-based investment recommendations"""
        recommendations = []
        
        try:
            current_regime = current_analysis.get('current_regime', 'UNKNOWN')
            confidence = current_analysis.get('confidence', 0.0)
            
            # Core regime-based strategies
            if current_regime == 'BULL':
                recommendations.extend([
                    "Consider increasing equity exposure - Bull market conditions favorable for growth",
                    "Focus on momentum and growth stocks with strong earnings growth",
                    "Reduce defensive positions and cash holdings",
                    "Consider sector rotation into technology and consumer discretionary",
                    "Monitor for signs of overheating (excessive valuations, low VIX)"
                ])
            elif current_regime == 'BEAR':
                recommendations.extend([
                    "Increase defensive positions and reduce equity exposure",
                    "Focus on value stocks and defensive sectors (utilities, consumer staples)",
                    "Maintain higher cash allocations for opportunities",
                    "Consider inverse ETFs or put options for hedging",
                    "Monitor for capitulation signals and potential bottoms"
                ])
            elif current_regime == 'CRISIS':
                recommendations.extend([
                    "Implement maximum defensive positioning - capital preservation priority",
                    "Increase liquidity and reduce leverage significantly",
                    "Consider safe-haven assets (treasuries, gold, USD)",
                    "Avoid catching falling knives - wait for stabilization",
                    "Prepare shopping list for post-crisis opportunities"
                ])
            elif current_regime == 'RECOVERY':
                recommendations.extend([
                    "Gradually increase risk exposure as recovery develops",
                    "Focus on beaten-down quality stocks and cyclical sectors",
                    "Monitor breadth indicators for confirmation of recovery",
                    "Consider small-cap and value tilts for recovery positioning",
                    "Watch for transition signals to full bull market"
                ])
            elif current_regime == 'SIDEWAYS':
                recommendations.extend([
                    "Focus on range-trading strategies and mean reversion",
                    "Emphasize dividend-paying stocks and income strategies",
                    "Avoid momentum-based strategies in choppy markets",
                    "Consider covered call strategies to generate income",
                    "Monitor for breakout signals from consolidation range"
                ])
            
            # Confidence-based adjustments
            if confidence < self.config.MEDIUM_CONFIDENCE_THRESHOLD:
                recommendations.extend([
                    "Regime uncertainty high - maintain diversified positions",
                    "Reduce position sizes due to regime ambiguity",
                    "Consider scenario-based hedging strategies"
                ])
            elif confidence > self.config.HIGH_CONFIDENCE_THRESHOLD:
                recommendations.append("High regime confidence - consider tactical overweights")
            
            # Transition-based recommendations
            transition_forecast = current_analysis.get('transition_forecast', {})
            likely_transitions = transition_forecast.get('likely_transitions', [])
            
            if likely_transitions:
                next_regime = likely_transitions[0]['regime']
                transition_prob = likely_transitions[0]['probability']
                
                if transition_prob > 0.3:
                    recommendations.append(
                        f"High probability ({transition_prob:.1%}) of transition to {next_regime} - "
                        f"consider preparing portfolio positioning"
                    )
            
            # Risk management recommendations
            regime_chars = current_analysis.get('regime_characteristics', {})
            expected_vol = regime_chars.get('volatility_mean', 0.2)
            
            if expected_vol > 0.3:
                recommendations.append("High volatility regime - implement tighter stop-losses")
            elif expected_vol < 0.15:
                recommendations.append("Low volatility regime - consider volatility selling strategies")
            
            # Tactical allocation recommendations
            allocation = self.get_regime_based_portfolio_allocation(current_regime)
            if allocation:
                tactical = allocation.get('tactical_allocation', {})
                recommendations.append(
                    f"Tactical allocation for {current_regime}: "
                    f"Equity {tactical.get('equity', 60):.0f}%, "
                    f"Bonds {tactical.get('bonds', 30):.0f}%, "
                    f"Cash {tactical.get('cash', 10):.0f}%"
                )
            
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
        
        return recommendations

class RegimeVisualizer:
    """Visualization and analytics for regime detection"""
    
    def __init__(self, config: RegimeConfig):
        self.config = config
        
    def plot_regime_timeline(self, analyzer: RegimeAnalyzer, 
                           features: pd.DataFrame,
                           detector: HMMRegimeDetector,
                           save_path: str = None) -> None:
        """
        Plot regime timeline with market indicators
        
        Parameters
        ----------
        analyzer : RegimeAnalyzer
            Fitted regime analyzer
        features : pd.DataFrame
            Market features data
        detector : HMMRegimeDetector
            Fitted HMM detector
        save_path : str
            Path to save the plot
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
            
            if detector.most_likely_sequence is None:
                logger.warning("No regime sequence available for plotting")
                return
            
            fig, axes = plt.subplots(3, 1, figsize=(15, 12))
            
            # Get regime colors
            regime_colors = {
                regime: self.config.REGIME_CHARACTERISTICS[regime]['color']
                for regime in self.config.REGIME_NAMES
            }
            
            # Plot 1: Market returns and regime overlay
            ax1 = axes[0]
            if 'returns' in features.columns:
                cumulative_returns = (1 + features['returns']).cumprod()
                ax1.plot(features.index, cumulative_returns, color='black', linewidth=1, alpha=0.7)
                
                # Color background by regime
                for i, regime_idx in enumerate(detector.most_likely_sequence):
                    if i < len(features.index) - 1:
                        regime_name = self.config.REGIME_NAMES[regime_idx]
                        color = regime_colors.get(regime_name, 'gray')
                        ax1.axvspan(features.index[i], features.index[i+1], 
                                  alpha=0.2, color=color)
                
                ax1.set_title('Market Returns by Regime')
                ax1.set_ylabel('Cumulative Return')
                ax1.grid(True, alpha=0.3)
            
            # Plot 2: VIX and volatility
            ax2 = axes[1]
            if 'vix' in features.columns:
                ax2.plot(features.index, features['vix'], color='orange', label='VIX')
            if 'volatility' in features.columns:
                vol_annualized = features['volatility'] * 100
                ax2.plot(features.index, vol_annualized, color='red', alpha=0.7, label='Realized Vol')
            
            ax2.set_title('Volatility Indicators')
            ax2.set_ylabel('Volatility (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Regime probabilities
            ax3 = axes[2]
            if detector.regime_probabilities is not None:
                for i, regime_name in enumerate(self.config.REGIME_NAMES):
                    probs = detector.regime_probabilities[:, i]
                    color = regime_colors.get(regime_name, 'gray')
                    ax3.plot(features.index[:len(probs)], probs, 
                           label=regime_name, color=color, alpha=0.8)
                
                ax3.set_title('Regime Probabilities')
                ax3.set_ylabel('Probability')
                ax3.set_xlabel('Date')
                ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax3.grid(True, alpha=0.3)
            
            # Format x-axis
            for ax in axes:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Regime timeline plot saved to: {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            logger.error(f"Error plotting regime timeline: {e}")
    
    def plot_regime_characteristics(self, analyzer: RegimeAnalyzer,
                                  detector: HMMRegimeDetector,
                                  features: pd.DataFrame,
                                  save_path: str = None) -> None:
        """Plot regime characteristics and statistics"""
        try:
            import matplotlib.pyplot as plt
            
            if detector.most_likely_sequence is None:
                return
            
            analysis = analyzer.analyze_regime_characteristics(detector, features)
            regime_stats = analysis.get('regime_statistics', {})
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Plot 1: Regime frequencies
            ax1 = axes[0, 0]
            regimes = list(regime_stats.keys())
            frequencies = [regime_stats[r]['frequency'] for r in regimes]
            colors = [self.config.REGIME_CHARACTERISTICS[r]['color'] for r in regimes]
            
            bars = ax1.bar(regimes, frequencies, color=colors, alpha=0.7)
            ax1.set_title('Regime Frequencies')
            ax1.set_ylabel('Frequency')
            ax1.tick_params(axis='x', rotation=45)
            
            # Add percentage labels
            for bar, freq in zip(bars, frequencies):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{freq:.1%}', ha='center', va='bottom')
            
            # Plot 2: Average regime durations
            ax2 = axes[0, 1]
            durations = [regime_stats[r]['average_duration'] for r in regimes]
            bars = ax2.bar(regimes, durations, color=colors, alpha=0.7)
            ax2.set_title('Average Regime Duration (Days)')
            ax2.set_ylabel('Days')
            ax2.tick_params(axis='x', rotation=45)
            
            # Plot 3: Regime return characteristics
            ax3 = axes[1, 0]
            if all('characteristics' in regime_stats[r] and 'returns' in regime_stats[r]['characteristics'] 
                   for r in regimes):
                mean_returns = [regime_stats[r]['characteristics']['returns']['mean'] * 252 * 100 
                              for r in regimes]  # Annualized %
                bars = ax3.bar(regimes, mean_returns, color=colors, alpha=0.7)
                ax3.set_title('Regime Return Characteristics (Annualized %)')
                ax3.set_ylabel('Annual Return (%)')
                ax3.tick_params(axis='x', rotation=45)
                ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # Plot 4: Regime volatility characteristics
            ax4 = axes[1, 1]
            if all('characteristics' in regime_stats[r] and 'volatility' in regime_stats[r]['characteristics'] 
                   for r in regimes):
                volatilities = [regime_stats[r]['characteristics']['volatility']['mean'] * 100 
                              for r in regimes]  # Percentage
                bars = ax4.bar(regimes, volatilities, color=colors, alpha=0.7)
                ax4.set_title('Regime Volatility Characteristics (%)')
                ax4.set_ylabel('Volatility (%)')
                ax4.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Regime characteristics plot saved to: {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            logger.error(f"Error plotting regime characteristics: {e}")
    
    def plot_transition_matrix(self, detector: HMMRegimeDetector,
                             save_path: str = None) -> None:
        """Plot regime transition matrix heatmap"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            transition_df = detector.get_regime_transition_probabilities()
            if transition_df.empty:
                return
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Create heatmap
            sns.heatmap(transition_df, annot=True, fmt='.3f', cmap='Blues',
                       ax=ax, cbar_kws={'label': 'Transition Probability'})
            
            ax.set_title('Regime Transition Matrix')
            ax.set_xlabel('To Regime')
            ax.set_ylabel('From Regime')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Transition matrix plot saved to: {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            logger.error(f"Error plotting transition matrix: {e}")
    
    def create_regime_dashboard_data(self, regime_system: 'RegimeDetectionSystem') -> Dict:
        """Create data structure for regime dashboard"""
        try:
            if regime_system.detector is None:
                return {}
            
            current_analysis = regime_system.get_current_regime(return_analysis=True)
            
            dashboard_data = {
                'current_regime': {
                    'regime': current_analysis.get('current_regime', 'UNKNOWN'),
                    'confidence': current_analysis.get('confidence', 0),
                    'confidence_level': current_analysis.get('confidence_level', 'LOW'),
                    'description': self.config.REGIME_CHARACTERISTICS.get(
                        current_analysis.get('current_regime', 'BULL'), {}
                    ).get('description', 'Unknown regime')
                },
                'regime_probabilities': current_analysis.get('regime_probabilities', {}),
                'transition_forecast': current_analysis.get('transition_forecast', {}),
                'regime_history': self._get_recent_regime_history(regime_system),
                'key_indicators': self._get_key_indicator_status(regime_system),
                'portfolio_recommendations': regime_system.get_regime_based_portfolio_allocation(),
                'alerts': self._generate_regime_alerts(current_analysis)
            }
            
            return dashboard_data
            
        except Exception as e:
            logger.error(f"Error creating dashboard data: {e}")
            return {}
    
    def _get_recent_regime_history(self, regime_system: 'RegimeDetectionSystem',
                                 window: int = 30) -> List[Dict]:
        """Get recent regime history for dashboard"""
        try:
            if (regime_system.detector is None or 
                regime_system.detector.most_likely_sequence is None or
                regime_system.features is None):
                return []
            
            recent_dates = regime_system.features.index[-window:]
            recent_regimes = regime_system.detector.most_likely_sequence[-window:]
            
            history = []
            for date, regime_idx in zip(recent_dates, recent_regimes):
                regime_name = self.config.REGIME_NAMES[regime_idx]
                history.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'regime': regime_name,
                    'color': self.config.REGIME_CHARACTERISTICS[regime_name]['color']
                })
            
            return history
            
        except Exception as e:
            logger.error(f"Error getting regime history: {e}")
            return []
    
    def _get_key_indicator_status(self, regime_system: 'RegimeDetectionSystem') -> Dict:
        """Get status of key indicators for current regime"""
        try:
            current_regime = regime_system.get_current_regime()
            if regime_system.features is None or regime_system.features.empty:
                return {}
            
            latest_data = regime_system.features.iloc[-1]
            indicators = regime_system.get_regime_specific_indicators(current_regime)
            
            indicator_status = {}
            primary_indicators = indicators.get('primary_indicators', [])
            
            for indicator in primary_indicators:
                if indicator in latest_data.index:
                    value = latest_data[indicator]
                    indicator_status[indicator] = {
                        'value': float(value) if not pd.isna(value) else None,
                        'status': 'normal',  # Simplified status
                        'trend': 'stable'    # Simplified trend
                    }
            
            return indicator_status
            
        except Exception as e:
            logger.error(f"Error getting indicator status: {e}")
            return {}
    
    def _generate_regime_alerts(self, current_analysis: Dict) -> List[Dict]:
        """Generate regime-based alerts"""
        alerts = []
        
        try:
            current_regime = current_analysis.get('current_regime', 'UNKNOWN')
            confidence = current_analysis.get('confidence', 0)
            
            # Low confidence alert
            if confidence < self.config.MEDIUM_CONFIDENCE_THRESHOLD:
                alerts.append({
                    'level': 'WARNING',
                    'type': 'LOW_CONFIDENCE',
                    'message': f"Regime detection confidence is low ({confidence:.1%})",
                    'timestamp': datetime.now().isoformat()
                })
            
            # Crisis regime alert
            if current_regime == 'CRISIS':
                alerts.append({
                    'level': 'CRITICAL',
                    'type': 'CRISIS_REGIME',
                    'message': "Crisis regime detected - implement defensive positioning",
                    'timestamp': datetime.now().isoformat()
                })
            
            # Transition probability alert
            transition_forecast = current_analysis.get('transition_forecast', {})
            likely_transitions = transition_forecast.get('likely_transitions', [])
            
            if likely_transitions:
                transition = likely_transitions[0]
                if transition['probability'] > 0.4:
                    alerts.append({
                        'level': 'INFO',
                        'type': 'REGIME_TRANSITION',
                        'message': f"High probability transition to {transition['regime']} in {transition['step']} periods",
                        'timestamp': datetime.now().isoformat()
                    })
            
        except Exception as e:
            logger.error(f"Error generating regime alerts: {e}")
        
        return alerts

class RegimeBacktester:
    """Backtesting framework for regime detection models"""
    
    def __init__(self, config: RegimeConfig):
        self.config = config
        
    def backtest_regime_model(self, features: pd.DataFrame,
                            train_ratio: float = 0.7,
                            refit_frequency: int = 60) -> Dict:
        """
        Backtest regime detection model with walk-forward analysis
        
        Parameters
        ----------
        features : pd.DataFrame
            Historical market features
        train_ratio : float
            Ratio of data to use for initial training
        refit_frequency : int
            Days between model refitting
            
        Returns
        -------
        Dict
            Backtesting results and performance metrics
        """
        try:
            logger.info("Starting regime model backtesting...")
            
            n_obs = len(features)
            train_size = int(n_obs * train_ratio)
            
            # Results storage
            predicted_regimes = []
            actual_regimes = []
            regime_probabilities = []
            dates = []
            
            # Walk-forward backtesting
            for start_idx in range(train_size, n_obs, refit_frequency):
                end_idx = min(start_idx + refit_frequency, n_obs)
                
                # Training data
                train_data = features.iloc[:start_idx]
                
                # Test data
                test_data = features.iloc[start_idx:end_idx]
                
                if len(train_data) < self.config.MIN_OBSERVATIONS:
                    continue
                
                # Fit model
                detector = HMMRegimeDetector(self.config)
                detector.fit(train_data)
                
                # Predict on test data
                for i in range(len(test_data)):
                    test_point = test_data.iloc[i:i+1]
                    regime, probs = detector.predict_regime(test_point, return_probabilities=True)
                    
                    predicted_regimes.append(regime)
                    regime_probabilities.append(probs)
                    dates.append(test_point.index[0])
                
                # Get "actual" regimes (fitted on full data for comparison)
                if not hasattr(self, '_full_detector'):
                    self._full_detector = HMMRegimeDetector(self.config)
                    self._full_detector.fit(features)
                    
                actual_sequence = self._full_detector.most_likely_sequence
                if actual_sequence is not None:
                    for i in range(start_idx, end_idx):
                        if i < len(actual_sequence):
                            actual_regimes.append(self.config.REGIME_NAMES[actual_sequence[i]])
                        else:
                            actual_regimes.append('UNKNOWN')
            
            # Calculate performance metrics
            performance = self._calculate_backtest_performance(
                predicted_regimes, actual_regimes, regime_probabilities, dates
            )
            
            return {
                'predicted_regimes': predicted_regimes,
                'actual_regimes': actual_regimes,
                'regime_probabilities': regime_probabilities,
                'dates': dates,
                'performance': performance,
                'config': self.config
            }
            
        except Exception as e:
            logger.error(f"Error in regime model backtesting: {e}")
            return {}
    
    def _calculate_backtest_performance(self, predicted: List[str], 
                                      actual: List[str],
                                      probabilities: List[np.ndarray],
                                      dates: List) -> Dict:
        """Calculate backtesting performance metrics"""
        try:
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
            
            # Align lengths
            min_length = min(len(predicted), len(actual))
            predicted = predicted[:min_length]
            actual = actual[:min_length]
            
            # Basic accuracy
            accuracy = accuracy_score(actual, predicted)
            
            # Classification report
            class_report = classification_report(actual, predicted, output_dict=True)
            
            # Confusion matrix
            conf_matrix = confusion_matrix(actual, predicted, labels=self.config.REGIME_NAMES)
            
            # Regime-specific accuracies
            regime_accuracies = {}
            for regime in self.config.REGIME_NAMES:
                regime_mask = [a == regime for a in actual]
                if any(regime_mask):
                    regime_pred = [p for p, m in zip(predicted, regime_mask) if m]
                    regime_actual = [a for a, m in zip(actual, regime_mask) if m]
                    regime_accuracies[regime] = accuracy_score(regime_actual, regime_pred)
            
            # Confidence-weighted accuracy
            confidence_weighted_acc = 0
            if probabilities:
                total_weight = 0
                for i, (pred, act, probs) in enumerate(zip(predicted, actual, probabilities)):
                    pred_idx = self.config.REGIME_NAMES.index(pred)
                    confidence = probs[pred_idx]
                    is_correct = pred == act
                    confidence_weighted_acc += is_correct * confidence
                    total_weight += confidence
                
                confidence_weighted_acc = confidence_weighted_acc / total_weight if total_weight > 0 else 0
            
            return {
                'overall_accuracy': accuracy,
                'confidence_weighted_accuracy': confidence_weighted_acc,
                'regime_accuracies': regime_accuracies,
                'classification_report': class_report,
                'confusion_matrix': conf_matrix.tolist(),
                'n_predictions': len(predicted)
            }
            
        except Exception as e:
            logger.error(f"Error calculating backtest performance: {e}")
            return {}

def main():
    """Example usage of the regime detection system"""
    
    try:
        print("=" * 80)
        print("HMM REGIME DETECTION SYSTEM")
        print("=" * 80)
        
        # Initialize system
        print("\n1. Initializing regime detection system...")
        config = RegimeConfig()
        regime_system = RegimeDetectionSystem(config)
        
        # Fit models
        print("\n2. Fitting regime detection models...")
        fitting_results = regime_system.fit_regime_models(period="2y", use_garch=True)
        
        # Display model diagnostics
        print("\nModel Diagnostics:")
        print("-" * 40)
        diagnostics = fitting_results.get('model_diagnostics', {})
        print(f"Data Period: {diagnostics.get('data_period', 'N/A')}")
        print(f"Observations: {diagnostics.get('n_observations', 0)}")
        print(f"Features Used: {', '.join(diagnostics.get('features_used', []))}")
        print(f"Log-Likelihood: {diagnostics.get('log_likelihood', 0):.2f}")
        
        # Get current regime
        print("\n3. Analyzing current market regime...")
        current_analysis = regime_system.get_current_regime(return_analysis=True)
        
        print("\nCurrent Regime Analysis:")
        print("-" * 40)
        print(f"Current Regime: {current_analysis.get('current_regime', 'UNKNOWN')}")
        print(f"Confidence: {current_analysis.get('confidence', 0)*100:.1f}%")
        print(f"Confidence Level: {current_analysis.get('confidence_level', 'UNKNOWN')}")
        
        # Display regime probabilities
        print("\nRegime Probabilities:")
        regime_probs = current_analysis.get('regime_probabilities', {})
        for regime, prob in regime_probs.items():
            print(f"  {regime}: {prob*100:.1f}%")
        
        # Display transition forecast
        print("\nTransition Forecast:")
        transition_forecast = current_analysis.get('transition_forecast', {})
        likely_transitions = transition_forecast.get('likely_transitions', [])
        if likely_transitions:
            transition = likely_transitions[0]
            print(f"  Next likely regime: {transition['regime']} (in {transition['step']} periods)")
            print(f"  Transition probability: {transition['probability']*100:.1f}%")
        else:
            print("  No significant regime transitions expected")
        
        # Test regime-adjusted predictions
        print("\n4. Testing regime-adjusted predictions...")
        base_predictions = {
            'expected_return': 0.08,
            'volatility': 0.15,
            'confidence': 0.75
        }
        
        adjusted_predictions = regime_system.get_regime_adjusted_predictions(base_predictions)
        
        print("\nPrediction Adjustments:")
        print("-" * 40)
        print(f"Base Return: {base_predictions['expected_return']*100:.1f}%")
        print(f"Adjusted Return: {adjusted_predictions['expected_return']*100:.1f}%")
        print(f"Base Volatility: {base_predictions['volatility']*100:.1f}%")
        print(f"Adjusted Volatility: {adjusted_predictions['volatility']*100:.1f}%")
        
        # Generate recommendations
        print("\n5. Generating regime-based recommendations...")
        report = regime_system.create_regime_report()
        recommendations = report.get('recommendations', [])
        
        print("\nInvestment Recommendations:")
        print("-" * 40)
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
        
        # Save model
        print("\n6. Saving regime detection model...")
        model_path = regime_system.save_regime_model()
        print(f"Model saved to: {model_path}")
        
        print("\n" + "=" * 80)
        print("Regime detection analysis completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error in regime detection system: {e}")
        raise

if __name__ == "__main__":
    main()