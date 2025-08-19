"""
Integrated Stock Prediction Engine
Combines Technical Analysis, ML Ensemble, and Gemini Pattern Recognition
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# === IMPORTS ===
import pandas as pd
import numpy as np
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import concurrent.futures

# Import existing modules
try:
    from advanced_stock_predictor import (
        AdvancedStockScanner, MLPredictor, TechnicalIndicators,
        Config as AdvancedConfig, MarketRegimeAnalyzer
    )
    print("[OK] Advanced stock predictor imported successfully")
except ImportError as e:
    print(f"[ERROR] Error importing advanced_stock_predictor: {e}")
    sys.exit(1)

try:
    from gemini_hybrid_predictor import (
        GeminiHybridPredictor, GeminiConfig, TokenTracker, NewsAPI, GEMINI_AVAILABLE
    )
    print("[OK] Gemini hybrid predictor module imported successfully")
    if GEMINI_AVAILABLE:
        print("[OK] Gemini 2.5 Flash API integration available")
    else:
        print("[WARNING]  Gemini 2.5 Flash API not available (missing google-generativeai package)")
except ImportError as e:
    print(f"[ERROR] Error importing gemini_hybrid_predictor: {e}")
    sys.exit(1)

try:
    from backtest_predictions import (
        BacktestEngine, BacktestConfig
    )
    print("[OK] Backtest engine imported successfully")
except ImportError as e:
    print(f"[ERROR] Error importing backtest_predictions: {e}")
    sys.exit(1)

# Import time series validation framework
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
    from time_series_validation import PurgedGroupTimeSeriesSplit, TimeSeriesValidator
    print("[OK] Time series validation framework imported successfully")
except ImportError as e:
    print(f"[WARNING]  Warning: Time series validation framework not available: {e}")
    PurgedGroupTimeSeriesSplit = None
    TimeSeriesValidator = None

# Import portfolio risk management framework
try:
    from portfolio_risk import PortfolioRiskManager, RiskConfig, RiskMonitor
    print("[OK] Portfolio risk management framework imported successfully")
    PORTFOLIO_RISK_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING]  Warning: Portfolio risk management framework not available: {e}")
    PortfolioRiskManager = None
    RiskConfig = None
    RiskMonitor = None
    PORTFOLIO_RISK_AVAILABLE = False

# Import Kelly Criterion position sizing framework
try:
    from kelly_criterion import KellyPositionSizer, KellyConfig, KellyCalculator
    print("[OK] Kelly Criterion position sizing framework imported successfully")
    KELLY_CRITERION_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING]  Warning: Kelly Criterion framework not available: {e}")
    KellyPositionSizer = None
    KellyConfig = None
    KellyCalculator = None
    KELLY_CRITERION_AVAILABLE = False

# Import Fama-French factor models framework
try:
    from factor_models import FamaFrenchFactorModel, FactorConfig
    print("[OK] Fama-French factor models framework imported successfully")
    FACTOR_MODELS_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING]  Warning: Fama-French factor models framework not available: {e}")
    FamaFrenchFactorModel = None
    FactorConfig = None
    FACTOR_MODELS_AVAILABLE = False

# Import regime detection framework
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
    from regime_detection import RegimeDetectionSystem, RegimeConfig
    print("[OK] Regime detection framework imported successfully")
    REGIME_DETECTION_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING]  Warning: Regime detection framework not available: {e}")
    RegimeDetectionSystem = None
    RegimeConfig = None
    REGIME_DETECTION_AVAILABLE = False

# === CONFIGURATION ===
@dataclass
class IntegratedConfig:
    """Configuration for the integrated prediction system"""
    # Fusion weights for different components - OPTIMIZED for current market conditions
    ML_WEIGHT: float = 0.30          # ML ensemble weight (reduced for volatility)
    TECHNICAL_WEIGHT: float = 0.20   # Technical indicator weight
    GEMINI_PATTERN_WEIGHT: float = 0.25  # Gemini pattern analysis weight (increased)
    GEMINI_CONTEXT_WEIGHT: float = 0.15  # Gemini market context weight (significantly increased)
    FACTOR_WEIGHT: float = 0.10      # Fama-French factor analysis weight (reduced)
    
    # Thresholds - OPTIMIZED for better signal quality
    FUSION_CONFIDENCE_THRESHOLD: float = 0.60  # Slightly lowered for more signals
    HIGH_CONFIDENCE_THRESHOLD: float = 0.75    # High confidence level
    
    # Processing limits
    MAX_STOCKS_FOR_GEMINI: int = 25           # Limit Gemini analysis to top stocks
    PATTERN_ANALYSIS_BATCH_SIZE: int = 10     # Batch size for pattern analysis
    
    # Output settings
    SAVE_DETAILED_ANALYSIS: bool = True
    RESULTS_DIR: str = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "results")
    DEBUG: bool = False
    
    # Backtesting
    ENABLE_BACKTESTING: bool = True
    BACKTEST_PERIODS: List[int] = field(default_factory=lambda: [5, 10, 20])  # Days to backtest
    
    # Portfolio Risk Management
    ENABLE_PORTFOLIO_RISK: bool = True
    PORTFOLIO_VALUE: float = 1000000  # Default portfolio value for risk calculations
    RISK_FREE_RATE: float = 0.02  # Risk-free rate for Sharpe calculations
    MAX_PORTFOLIO_VAR: float = 0.02  # Maximum 2% daily VaR
    TARGET_VOLATILITY: float = 0.15  # Target 15% annualized volatility
    REBALANCE_THRESHOLD: float = 0.05  # 5% drift threshold for rebalancing
    
    # Kelly Criterion Position Sizing
    ENABLE_KELLY_SIZING: bool = True
    KELLY_FRACTION: float = 0.50  # Default to half-Kelly for safety
    MAX_KELLY_POSITION: float = 0.15  # Maximum 15% Kelly position
    MIN_KELLY_CONFIDENCE: float = 0.55  # Minimum confidence for Kelly sizing
    KELLY_LOOKBACK_DAYS: int = 252  # Historical data lookback for Kelly calculations
    ENABLE_DYNAMIC_KELLY: bool = True  # Enable market regime adjustments
    KELLY_VALIDATION_SIMULATIONS: int = 1000  # Monte Carlo validation runs
    
    # Fama-French Factor Analysis
    ENABLE_FACTOR_ANALYSIS: bool = True  # Enable factor-based analysis
    FACTOR_WEIGHT: float = 0.15  # Weight for factor analysis in fusion score
    FACTOR_LOOKBACK_YEARS: int = 3  # Years of data for factor analysis
    MIN_FACTOR_CONFIDENCE: float = 0.6  # Minimum R-squared for factor loadings
    FACTOR_RANKING_METRIC: str = 'alpha'  # Default ranking metric (alpha, momentum, value, etc.)
    ENABLE_FACTOR_REGIME_DETECTION: bool = True  # Enable factor regime analysis
    FACTOR_ATTRIBUTION_ANALYSIS: bool = True  # Enable performance attribution
    MAX_STOCKS_FOR_FACTOR_ANALYSIS: int = 50  # Limit factor analysis to top stocks
    
    # Regime Detection and Integration - DISABLED for production stability
    ENABLE_REGIME_DETECTION: bool = False  # Disabled - complex HMM causing system hangs
    REGIME_WEIGHT: float = 0.20  # Weight for regime-based adjustments
    REGIME_CONFIDENCE_THRESHOLD: float = 0.70  # Minimum confidence for regime classification
    REGIME_TRANSITION_DAMPING: float = 0.8  # Damping factor for regime transitions
    REGIME_LOOKBACK_DAYS: int = 252  # Historical data for regime analysis
    ENABLE_REGIME_AWARE_ENSEMBLE: bool = True  # Use regime-specific model weights
    REGIME_UPDATE_FREQUENCY: str = 'daily'  # How often to update regime detection
    MIN_REGIME_PERSISTENCE: int = 5  # Minimum days in regime for confidence

# Create results directory
os.makedirs(IntegratedConfig.RESULTS_DIR, exist_ok=True)

class GeminiPatternAnalyzer:
    """Enhanced Gemini integration for technical pattern recognition"""
    
    def __init__(self, gemini_predictor: GeminiHybridPredictor):
        self.gemini = gemini_predictor
        self.pattern_cache = {}
        
    def analyze_technical_patterns(self, stock_data: Dict, indicators: pd.DataFrame) -> Dict:
        """Analyze complex technical patterns across multiple indicators"""
        
        symbol = stock_data.get('symbol', 'UNKNOWN')
        
        # Create comprehensive technical summary
        recent_data = indicators.tail(50)  # Last 50 days
        
        # Extract key technical metrics
        tech_summary = {
            'price_trend': self._analyze_price_trend(recent_data),
            'momentum_signals': self._analyze_momentum(recent_data),
            'volume_patterns': self._analyze_volume(recent_data),
            'volatility_regime': self._analyze_volatility(recent_data),
            'support_resistance': self._analyze_levels(recent_data)
        }
        
        # Format prompt for Gemini pattern analysis
        pattern_prompt = f"""
        Analyze the technical pattern for {symbol} based on comprehensive indicators.
        
        Technical Summary:
        {json.dumps(tech_summary, indent=2)}
        
        Recent Technical Data (last 20 days):
        RSI: {recent_data['RSI_14'].tail(20).tolist()[-10:]}
        MACD: {recent_data['MACD'].tail(20).tolist()[-10:]}
        BB Position: {recent_data['BB_Position'].tail(20).tolist()[-10:]}
        Volume Ratio: {recent_data['Volume_Ratio'].tail(20).tolist()[-10:]}
        
        Provide analysis in JSON format:
        {{
            "pattern_type": "ascending_triangle|head_shoulders|bull_flag|etc",
            "pattern_confidence": 0.85,
            "breakout_probability": 0.75,
            "key_levels": {{
                "support": 150.25,
                "resistance": 155.50,
                "target": 162.00
            }},
            "technical_score": 0.80,
            "timeframe_bias": "short_term_bullish|neutral|bearish",
            "risk_factors": ["earnings_ahead", "sector_weakness"],
            "confluence_signals": ["rsi_oversold_bounce", "volume_surge"],
            "pattern_strength": "strong|moderate|weak",
            "reasoning": "Clear ascending triangle with volume confirmation"
        }}
        
        Focus on:
        1. Chart pattern recognition
        2. Multiple timeframe confluence  
        3. Volume confirmation
        4. Momentum divergences
        5. Key support/resistance levels
        """
        
        try:
            # Use existing Gemini infrastructure
            if hasattr(self.gemini, '_make_request_with_retry'):
                import asyncio
                loop = asyncio.get_event_loop()
                if loop.is_closed():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                
                try:
                    response_text = loop.run_until_complete(
                        self.gemini._make_request_with_retry(pattern_prompt)
                    )
                    
                    if response_text:
                        result = json.loads(response_text)
                        return result
                    else:
                        return self._fallback_pattern_analysis(symbol)
                        
                except Exception as e:
                    logging.error(f"Error in Gemini pattern analysis for {symbol}: {e}")
                    return self._fallback_pattern_analysis(symbol)
            else:
                return self._fallback_pattern_analysis(symbol)
                
        except Exception as e:
            logging.error(f"Pattern analysis error for {symbol}: {e}")
            return self._fallback_pattern_analysis(symbol)
    
    def _analyze_price_trend(self, data: pd.DataFrame) -> Dict:
        """Analyze price trend characteristics"""
        if len(data) < 20:
            return {"trend": "insufficient_data", "strength": 0.5}
            
        close = data['Close']
        sma_20 = data['SMA_20']
        
        # Trend direction
        trend_slope = (close.iloc[-1] - close.iloc[-20]) / 20
        trend_strength = abs(trend_slope) / close.iloc[-1]
        
        # Price vs SMA relationship
        above_sma = (close.iloc[-5:] > sma_20.iloc[-5:]).mean()
        
        return {
            "trend": "bullish" if trend_slope > 0 else "bearish",
            "strength": min(trend_strength * 10, 1.0),
            "sma_alignment": above_sma
        }
    
    def _analyze_momentum(self, data: pd.DataFrame) -> Dict:
        """Analyze momentum characteristics"""
        if 'RSI_14' not in data.columns or 'MACD' not in data.columns:
            return {"rsi_signal": "neutral", "macd_signal": "neutral"}
            
        rsi = data['RSI_14'].iloc[-1]
        macd = data['MACD'].iloc[-1]
        macd_signal = data['MACD_Signal'].iloc[-1]
        
        return {
            "rsi_signal": "oversold" if rsi < 30 else "overbought" if rsi > 70 else "neutral",
            "rsi_value": rsi,
            "macd_signal": "bullish" if macd > macd_signal else "bearish",
            "macd_crossover": macd - macd_signal
        }
    
    def _analyze_volume(self, data: pd.DataFrame) -> Dict:
        """Analyze volume patterns"""
        if 'Volume_Ratio' not in data.columns:
            return {"pattern": "normal", "trend": "stable"}
            
        vol_ratio = data['Volume_Ratio']
        recent_vol = vol_ratio.tail(5).mean()
        
        return {
            "pattern": "surge" if recent_vol > 1.5 else "low" if recent_vol < 0.8 else "normal",
            "trend": "increasing" if vol_ratio.iloc[-1] > vol_ratio.iloc[-5] else "decreasing",
            "ratio": recent_vol
        }
    
    def _analyze_volatility(self, data: pd.DataFrame) -> Dict:
        """Analyze volatility regime"""
        if 'ATR_14' not in data.columns:
            return {"regime": "normal", "level": 0.5}
            
        atr = data['ATR_14']
        current_atr = atr.iloc[-1]
        avg_atr = atr.tail(20).mean()
        
        return {
            "regime": "high" if current_atr > avg_atr * 1.2 else "low" if current_atr < avg_atr * 0.8 else "normal",
            "level": current_atr / avg_atr,
            "trend": "expanding" if atr.iloc[-1] > atr.iloc[-5] else "contracting"
        }
    
    def _analyze_levels(self, data: pd.DataFrame) -> Dict:
        """Analyze support and resistance levels"""
        if 'BB_Upper' not in data.columns or 'BB_Lower' not in data.columns:
            return {"support": None, "resistance": None}
            
        close = data['Close']
        bb_upper = data['BB_Upper'].iloc[-1]
        bb_lower = data['BB_Lower'].iloc[-1]
        
        # Simple support/resistance based on recent price action
        recent_high = close.tail(20).max()
        recent_low = close.tail(20).min()
        
        return {
            "support": min(bb_lower, recent_low),
            "resistance": max(bb_upper, recent_high),
            "current_position": (close.iloc[-1] - recent_low) / (recent_high - recent_low) if recent_high != recent_low else 0.5
        }
    
    def _fallback_pattern_analysis(self, symbol: str) -> Dict:
        """Fallback when Gemini is unavailable"""
        return {
            "pattern_type": "analysis_unavailable",
            "pattern_confidence": 0.5,
            "breakout_probability": 0.5,
            "key_levels": {"support": None, "resistance": None, "target": None},
            "technical_score": 0.5,
            "timeframe_bias": "neutral",
            "risk_factors": ["gemini_unavailable"],
            "confluence_signals": [],
            "pattern_strength": "unknown",
            "reasoning": "Gemini pattern analysis unavailable"
        }

class FusionIntelligenceEngine:
    """Combines ML, Technical Analysis, and Gemini insights"""
    
    def __init__(self, config: IntegratedConfig):
        self.config = config
        
    def calculate_fusion_score(self, 
                             ml_probability: float,
                             technical_signals: Dict,
                             gemini_pattern: Dict,
                             gemini_sentiment: Dict,
                             factor_analysis: Dict = None,
                             regime_info: Dict = None) -> Dict:
        """Calculate unified fusion score from all components"""
        
        try:
            # Component scores (0-1 scale)
            ml_score = ml_probability
            
            # Technical score from multiple indicators
            tech_score = self._calculate_technical_score(technical_signals)
            
            # Gemini pattern score
            pattern_score = gemini_pattern.get('technical_score', 0.5)
            
            # Gemini sentiment/context score
            sentiment_score = (gemini_sentiment.get('sentiment_score', 0.0) + 1) / 2  # Convert -1,1 to 0,1
            
            # Factor analysis score
            factor_score = self._calculate_factor_score(factor_analysis) if factor_analysis else 0.5
            
            # Regime analysis score and adjustments
            regime_score, regime_adjustment = self._calculate_regime_adjustments(regime_info) if regime_info else (0.5, 1.0)
            
            # Weighted fusion calculation with regime awareness
            base_weights = {
                'ml': self.config.ML_WEIGHT,
                'technical': self.config.TECHNICAL_WEIGHT,
                'pattern': self.config.GEMINI_PATTERN_WEIGHT,
                'sentiment': self.config.GEMINI_CONTEXT_WEIGHT,
                'factor': self.config.FACTOR_WEIGHT
            }
            
            # Adjust weights based on regime
            regime_adjusted_weights = self._adjust_weights_for_regime(base_weights, regime_info)
            
            fusion_score = (
                regime_adjusted_weights['ml'] * ml_score +
                regime_adjusted_weights['technical'] * tech_score +
                regime_adjusted_weights['pattern'] * pattern_score +
                regime_adjusted_weights['sentiment'] * sentiment_score +
                regime_adjusted_weights['factor'] * factor_score
            )
            
            # Confidence calculation based on agreement between components and regime confidence
            confidence = self._calculate_confidence(ml_score, tech_score, pattern_score, sentiment_score, factor_score, regime_info)
            
            # Risk adjustment including regime-based risk factors
            risk_factors = gemini_pattern.get('risk_factors', [])
            if regime_info:
                regime_risk_factors = regime_info.get('risk_factors', [])
                risk_factors.extend(regime_risk_factors)
            
            risk_adjustment = max(0.8, 1.0 - len(risk_factors) * 0.05) * regime_adjustment
            
            adjusted_fusion_score = fusion_score * risk_adjustment
            
            return {
                'fusion_score': adjusted_fusion_score,
                'confidence': confidence,
                'components': {
                    'ml_score': ml_score,
                    'technical_score': tech_score,
                    'pattern_score': pattern_score,
                    'sentiment_score': sentiment_score,
                    'factor_score': factor_score,
                    'regime_score': regime_score
                },
                'regime_info': regime_info or {},
                'regime_adjusted_weights': regime_adjusted_weights,
                'risk_adjustment': risk_adjustment,
                'risk_factors': risk_factors,
                'recommendation': self._get_recommendation(adjusted_fusion_score, confidence)
            }
            
        except Exception as e:
            logging.error(f"Error calculating fusion score: {e}")
            return {
                'fusion_score': 0.5,
                'confidence': 0.3,
                'components': {'ml_score': ml_probability, 'technical_score': 0.5, 'pattern_score': 0.5, 'sentiment_score': 0.5, 'factor_score': 0.5},
                'risk_adjustment': 1.0,
                'risk_factors': ['calculation_error'],
                'recommendation': 'HOLD'
            }

    def _calculate_technical_score(self, signals: Dict) -> float:
        """Convert technical signals to unified score"""
        try:
            scores = []
            
            # Trend score
            if 'price_trend' in signals:
                trend = signals['price_trend']
                if trend.get('trend') == 'bullish':
                    scores.append(0.5 + trend.get('strength', 0.5) * 0.5)
                else:
                    scores.append(0.5 - trend.get('strength', 0.5) * 0.5)
            
            # Momentum score
            if 'momentum_signals' in signals:
                momentum = signals['momentum_signals']
                rsi_signal = momentum.get('rsi_signal', 'neutral')
                macd_signal = momentum.get('macd_signal', 'neutral')
                
                rsi_score = 0.7 if rsi_signal == 'oversold' else 0.3 if rsi_signal == 'overbought' else 0.5
                macd_score = 0.6 if macd_signal == 'bullish' else 0.4
                scores.extend([rsi_score, macd_score])
            
            # Volume score
            if 'volume_patterns' in signals:
                volume = signals['volume_patterns']
                if volume.get('pattern') == 'surge' and volume.get('trend') == 'increasing':
                    scores.append(0.7)
                elif volume.get('pattern') == 'low':
                    scores.append(0.4)
                else:
                    scores.append(0.5)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            logging.error(f"Error calculating technical score: {e}")
            return 0.5
    
    def _calculate_factor_score(self, factor_analysis: Dict) -> float:
        """Convert factor analysis to unified score"""
        try:
            if not factor_analysis or not isinstance(factor_analysis, dict):
                return 0.5
            
            scores = []
            
            # Alpha significance score
            factor_exposures = factor_analysis.get('factor_exposures', {})
            five_factor = factor_exposures.get('five_factor_loadings', {})
            
            if five_factor:
                alpha = five_factor.get('Alpha', 0)
                alpha_t_stat = five_factor.get('Alpha_t_stat', 0)
                r_squared = five_factor.get('R_squared', 0)
                
                # Alpha contribution (positive alpha = bullish signal)
                alpha_score = 0.5 + np.tanh(alpha * 5) * 0.3  # Scale alpha to reasonable range
                
                # Statistical significance boost
                if abs(alpha_t_stat) > 2.0:  # Statistically significant
                    alpha_score += 0.1 if alpha > 0 else -0.1
                
                # Model fit quality (higher R-squared = more reliable)
                if r_squared > 0.6:
                    alpha_score += 0.05
                
                scores.append(np.clip(alpha_score, 0, 1))
            
            # Performance attribution score
            attribution = factor_analysis.get('performance_attribution', {})
            if attribution:
                factor_attr = attribution.get('factor_attribution', {})
                alpha_contribution = factor_attr.get('Alpha_Contribution', 0)
                
                # Positive alpha contribution = bullish
                attr_score = 0.5 + np.tanh(alpha_contribution * 10) * 0.2
                scores.append(np.clip(attr_score, 0, 1))
            
            # Factor style classification score
            style_classification = factor_exposures.get('factor_style_classification', {})
            if style_classification:
                style = style_classification.get('overall_style', 'Unknown')
                style_confidence = style_classification.get('style_confidence', 0.5)
                
                # Reward high-conviction styles
                if style in ['Growth', 'Quality'] and style_confidence > 0.7:
                    scores.append(0.65)
                elif style in ['Value'] and style_confidence > 0.7:
                    scores.append(0.6)  # Slightly lower for value
                else:
                    scores.append(0.5)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            logging.error(f"Error calculating factor score: {e}")
            return 0.5
    
    def _calculate_confidence(self, ml_score: float, tech_score: float, 
                            pattern_score: float, sentiment_score: float, factor_score: float = 0.5, 
                            regime_info: Dict = None) -> float:
        """Calculate confidence based on component agreement"""
        scores = [ml_score, tech_score, pattern_score, sentiment_score, factor_score]
        
        # Agreement measure (inverse of standard deviation)
        std_dev = np.std(scores)
        agreement = max(0, 1 - std_dev * 2)  # Higher agreement = higher confidence
        
        # Boost confidence if most components agree on direction
        above_neutral = sum(1 for s in scores if s > 0.55)
        below_neutral = sum(1 for s in scores if s < 0.45)
        
        if above_neutral >= 4 or below_neutral >= 4:  # Strong agreement (4 out of 5)
            agreement += 0.2
        elif above_neutral >= 3 or below_neutral >= 3:  # Moderate agreement (3 out of 5)
            agreement += 0.1
        
        # Adjust confidence based on regime confidence
        if regime_info:
            regime_confidence = regime_info.get('confidence', 0.5)
            regime_adjustment = 0.8 + (regime_confidence * 0.4)  # Scale between 0.8 and 1.2
            agreement *= regime_adjustment
        
        return min(1.0, agreement)
    
    def _get_recommendation(self, fusion_score: float, confidence: float) -> str:
        """Generate recommendation based on fusion score and confidence"""
        if confidence < 0.4:
            return 'HOLD'
        
        if fusion_score >= self.config.HIGH_CONFIDENCE_THRESHOLD:
            return 'STRONG_BUY'
        elif fusion_score >= self.config.FUSION_CONFIDENCE_THRESHOLD:
            return 'BUY'
        elif fusion_score <= (1 - self.config.HIGH_CONFIDENCE_THRESHOLD):
            return 'STRONG_SELL'
        elif fusion_score <= (1 - self.config.FUSION_CONFIDENCE_THRESHOLD):
            return 'SELL'
        else:
            return 'HOLD'
    
    def _calculate_regime_adjustments(self, regime_info: Dict) -> Tuple[float, float]:
        """Calculate regime-based score and adjustment factors"""
        try:
            if not regime_info:
                return 0.5, 1.0
            
            current_regime = regime_info.get('regime', 'UNKNOWN')
            regime_confidence = regime_info.get('confidence', 0.5)
            
            # Regime-specific base scores (favorable vs unfavorable for equity investments)
            regime_base_scores = {
                'BULL': 0.75,      # Bullish for equities
                'RECOVERY': 0.70,  # Generally favorable 
                'SIDEWAYS': 0.50,  # Neutral
                'BEAR': 0.25,      # Bearish for equities
                'CRISIS': 0.15,    # Very bearish
                'UNKNOWN': 0.50    # Default neutral
            }
            
            # Regime-specific risk adjustments
            regime_risk_adjustments = {
                'BULL': 1.1,       # Boost in bull markets
                'RECOVERY': 1.05,  # Slight boost in recovery
                'SIDEWAYS': 1.0,   # Neutral
                'BEAR': 0.9,       # Reduce in bear markets
                'CRISIS': 0.8,     # Significant reduction in crisis
                'UNKNOWN': 0.95    # Slight reduction for uncertainty
            }
            
            base_score = regime_base_scores.get(current_regime, 0.5)
            base_adjustment = regime_risk_adjustments.get(current_regime, 1.0)
            
            # Adjust based on confidence in regime classification
            confidence_weighted_score = (base_score * regime_confidence + 0.5 * (1 - regime_confidence))
            confidence_weighted_adjustment = (base_adjustment * regime_confidence + 1.0 * (1 - regime_confidence))
            
            return confidence_weighted_score, confidence_weighted_adjustment
            
        except Exception as e:
            logging.error(f"Error calculating regime adjustments: {e}")
            return 0.5, 1.0
    
    def _adjust_weights_for_regime(self, base_weights: Dict, regime_info: Dict) -> Dict:
        """Adjust ensemble weights based on current market regime"""
        try:
            if not regime_info:
                return base_weights
            
            current_regime = regime_info.get('regime', 'UNKNOWN')
            regime_confidence = regime_info.get('confidence', 0.5)
            
            # Weight adjustments for different regimes - ENHANCED AI weighting
            regime_weight_adjustments = {
                'BULL': {
                    'ml': 1.1,        # Reduced ML reliance
                    'technical': 1.0, # Standard technical weight
                    'pattern': 1.3,   # INCREASED AI pattern analysis
                    'sentiment': 1.4, # INCREASED AI sentiment (news/context)
                    'factor': 0.8     # Reduced factor reliance
                },
                'BEAR': {
                    'ml': 0.8,        # Further reduced ML in bear markets
                    'technical': 1.1, # Slightly increased technical
                    'pattern': 1.4,   # MUCH HIGHER AI pattern analysis
                    'sentiment': 1.2, # Higher AI sentiment for risk detection
                    'factor': 1.2     # Maintained factor importance
                },
                'CRISIS': {
                    'ml': 0.6,        # Much lower ML in extreme volatility
                    'technical': 1.2, # Higher technical levels
                    'pattern': 1.5,   # MAXIMUM AI pattern for crisis detection
                    'sentiment': 1.3, # Higher AI for crisis news impact
                    'factor': 1.3     # Higher factor models reliability
                },
                'SIDEWAYS': {
                    'ml': 0.9,        # Reduced ML effectiveness
                    'technical': 0.8, # Lower technical in ranging markets
                    'pattern': 1.3,   # Higher AI pattern for breakout detection
                    'sentiment': 1.2, # Higher AI for catalyst identification
                    'factor': 1.0     # Neutral factor weighting
                },
                'RECOVERY': {
                    'ml': 1.0,        # Standard ML
                    'technical': 0.9, # Slightly reduced technical
                    'pattern': 1.4,   # HIGH AI pattern for trend confirmation
                    'sentiment': 1.3, # HIGH AI sentiment for momentum
                    'factor': 0.9     # Slightly reduced factor
                }
            }
            
            adjustments = regime_weight_adjustments.get(current_regime, {
                'ml': 1.0, 'technical': 1.0, 'pattern': 1.0, 'sentiment': 1.0, 'factor': 1.0
            })
            
            # Apply adjustments with confidence weighting
            adjusted_weights = {}
            total_weight = 0
            
            for component, base_weight in base_weights.items():
                adjustment = adjustments.get(component, 1.0)
                # Blend adjustment with neutral based on confidence
                final_adjustment = adjustment * regime_confidence + 1.0 * (1 - regime_confidence)
                adjusted_weights[component] = base_weight * final_adjustment
                total_weight += adjusted_weights[component]
            
            # Normalize weights to sum to 1
            if total_weight > 0:
                for component in adjusted_weights:
                    adjusted_weights[component] /= total_weight
            
            return adjusted_weights
            
        except Exception as e:
            logging.error(f"Error adjusting weights for regime: {e}")
            return base_weights

class IntegratedStockPredictor:
    """Main integrated prediction system"""
    
    def __init__(self, gemini_api_key: Optional[str] = None):
        self.config = IntegratedConfig()
        
        # Initialize components
        print("[ADVANCED] Initializing Integrated Stock Prediction Engine...")
        
        # Advanced stock scanner with ML
        self.advanced_scanner = AdvancedStockScanner()
        
        # Gemini integration (optional)
        env_key = os.getenv('GEMINI_API_KEY')
        final_key = gemini_api_key or env_key
        
        if final_key:
            try:
                self.gemini_predictor = GeminiHybridPredictor(gemini_api_key=final_key)
                self.pattern_analyzer = GeminiPatternAnalyzer(self.gemini_predictor)
                if self.config.DEBUG:
                    print("[OK] Gemini integration initialized successfully")
            except Exception as e:
                if self.config.DEBUG:
                    print(f"[WARNING] Gemini initialization failed: {e}")
                self.gemini_predictor = None
                self.pattern_analyzer = None
        else:
            # Silently continue without Gemini - no warnings needed
            self.gemini_predictor = None
            self.pattern_analyzer = None
        
        # Fusion engine
        self.fusion_engine = FusionIntelligenceEngine(self.config)
        
        # Portfolio risk management
        if self.config.ENABLE_PORTFOLIO_RISK and PORTFOLIO_RISK_AVAILABLE:
            try:
                risk_config = RiskConfig()
                # Update risk config with integrated config values
                risk_config.PORTFOLIO_VAR_LIMIT = self.config.MAX_PORTFOLIO_VAR
                risk_config.REBALANCE_THRESHOLD = self.config.REBALANCE_THRESHOLD
                
                self.portfolio_risk_manager = PortfolioRiskManager(risk_config)
                print("[OK] Portfolio risk management initialized")
            except Exception as e:
                print(f"[WARNING] Portfolio risk management initialization failed: {e}")
                self.portfolio_risk_manager = None
        else:
            print("[WARNING] Portfolio risk management disabled or not available")
            self.portfolio_risk_manager = None
        
        # Kelly Criterion position sizing
        if self.config.ENABLE_KELLY_SIZING and KELLY_CRITERION_AVAILABLE:
            try:
                kelly_config = KellyConfig()
                # Update Kelly config with integrated config values
                kelly_config.DEFAULT_KELLY_FRACTION = self.config.KELLY_FRACTION
                kelly_config.MAX_SINGLE_POSITION = self.config.MAX_KELLY_POSITION
                kelly_config.CONFIDENCE_SCORE_THRESHOLD = self.config.MIN_KELLY_CONFIDENCE
                kelly_config.HISTORICAL_LOOKBACK_DAYS = self.config.KELLY_LOOKBACK_DAYS
                kelly_config.MC_SIMULATIONS = self.config.KELLY_VALIDATION_SIMULATIONS
                
                self.kelly_position_sizer = KellyPositionSizer(kelly_config)
                print("[OK] Kelly Criterion position sizing initialized")
            except Exception as e:
                print(f"[WARNING] Kelly Criterion initialization failed: {e}")
                self.kelly_position_sizer = None
        else:
            print("[WARNING] Kelly Criterion position sizing disabled or not available")
            self.kelly_position_sizer = None
        
        # Fama-French Factor Analysis
        if self.config.ENABLE_FACTOR_ANALYSIS and FACTOR_MODELS_AVAILABLE:
            try:
                factor_config = FactorConfig()
                # Update factor config with integrated config values
                factor_config.LOOKBACK_YEARS = self.config.FACTOR_LOOKBACK_YEARS
                factor_config.MIN_STOCKS_PER_PORTFOLIO = 10  # Ensure sufficient stocks for factor construction
                
                self.factor_model = FamaFrenchFactorModel(factor_config)
                print("[OK] Fama-French factor models initialized")
            except Exception as e:
                print(f"[WARNING] Factor models initialization failed: {e}")
                self.factor_model = None
        else:
            print("[WARNING] Factor analysis disabled or not available")
            self.factor_model = None
        
        # Backtesting (if enabled)
        if self.config.ENABLE_BACKTESTING:
            try:
                self.backtest_engine = BacktestEngine()
                print("[OK] Backtesting engine initialized")
            except Exception as e:
                print(f"[WARNING] Backtesting initialization failed: {e}")
                self.backtest_engine = None
        
        # Regime Detection System
        if self.config.ENABLE_REGIME_DETECTION and REGIME_DETECTION_AVAILABLE:
            try:
                regime_config = RegimeConfig()
                regime_config.LOOKBACK_PERIOD = self.config.REGIME_LOOKBACK_DAYS
                
                self.regime_system = RegimeDetectionSystem(regime_config)
                
                # Note: Regime-aware ensemble not yet implemented
                self.regime_ensemble = None
                    
                print("[OK] Regime detection system initialized")
                
                # Fit regime models with market data
                try:
                    print("[REFRESH] Fitting regime detection models...")
                    regime_results = self.regime_system.fit_regime_models(period="2y", use_garch=True)
                    print(f"[OK] Regime models fitted successfully")
                    
                    # Get current market regime
                    current_regime_info = self.regime_system.get_current_regime(return_analysis=True)
                    self.current_regime = current_regime_info.get('regime', 'UNKNOWN')
                    self.regime_confidence = current_regime_info.get('confidence', 0.0)
                    
                    print(f"[CHART] Current Market Regime: {self.current_regime} (Confidence: {self.regime_confidence:.2%})")
                    
                except Exception as fit_error:
                    print(f"[WARNING] Regime model fitting failed: {fit_error}")
                    self.current_regime = 'UNKNOWN'
                    self.regime_confidence = 0.0
                    
            except Exception as e:
                print(f"[WARNING] Regime detection initialization failed: {e}")
                self.regime_system = None
                self.regime_ensemble = None
                self.current_regime = 'UNKNOWN'
                self.regime_confidence = 0.0
        else:
            print("[WARNING] Regime detection disabled or not available")
            self.regime_system = None
            self.regime_ensemble = None
            self.current_regime = 'UNKNOWN'
            self.regime_confidence = 0.0
        
        self.results_history = []

    def _run_ml_analysis(self, symbols: List[str]) -> List[Dict]:
        """Run the ML and technical analysis step."""
        try:
            ml_results = self.advanced_scanner.scan_stocks(symbols)
            if not ml_results:
                print("[ERROR] No ML results obtained, creating fallback data")
                return self._create_fallback_ml_results(symbols)
            
            print("🔧 Standardizing result keys...")
            for result in ml_results:
                self._standardize_ml_result(result)
            return ml_results
        except Exception as e:
            print(f"[ERROR] ML analysis failed: {e}")
            return self._create_fallback_ml_results(symbols)

    def _create_fallback_ml_results(self, symbols: List[str]) -> List[Dict]:
        """Create fallback ML results when the main analysis fails."""
        return [
            {
                'symbol': symbol,
                'ml_probability': 0.5,
                'current_price': 0.0,
                'scores': {'ml_prediction': 0.5}
            }
            for symbol in symbols
        ]

    def _standardize_ml_result(self, result: Dict):
        """Standardize the keys in a single ML result dictionary."""
        try:
            if 'scores' in result and 'ml_prediction' in result['scores']:
                result['ml_probability'] = result['scores']['ml_prediction']
            else:
                result['ml_probability'] = 0.5

            if 'symbol' not in result:
                result['symbol'] = 'UNKNOWN'
            if 'current_price' not in result:
                result['current_price'] = 0.0
        except Exception as e:
            print(f"[WARNING] Error standardizing keys for result: {e}")
            result['ml_probability'] = 0.5
            result['symbol'] = result.get('symbol', 'UNKNOWN')
            result['current_price'] = result.get('current_price', 0.0)

    def _run_factor_analysis(self, ml_results: List[Dict]) -> Dict:
        """Run the Fama-French factor analysis."""
        if not (self.factor_model and ml_results):
            return {}

        print(f"\n[CHART] Running Fama-French Factor Analysis for top {min(len(ml_results), self.config.MAX_STOCKS_FOR_FACTOR_ANALYSIS)} stocks...")
        factor_analysis_results = {}
        try:
            factor_symbols = [result['symbol'] for result in ml_results[:self.config.MAX_STOCKS_FOR_FACTOR_ANALYSIS]]
            factor_data = self.factor_model.build_factor_model(factor_symbols)

            if factor_data and 'factors' in factor_data and not factor_data['factors'].empty:
                print(f"[OK] Factor model built successfully with {len(factor_data['factors'])} factor time series")
                for result in ml_results[:self.config.MAX_STOCKS_FOR_FACTOR_ANALYSIS]:
                    self._analyze_stock_factors(result, factor_data, factor_analysis_results)
                print(f"[OK] Factor analysis completed for {len(factor_analysis_results)}/{self.config.MAX_STOCKS_FOR_FACTOR_ANALYSIS} stocks")
            else:
                print("[WARNING] Factor model construction failed - no valid factor data generated")
        except Exception as e:
            print(f"[WARNING] Factor analysis failed: {e}")
        return factor_analysis_results

    def _analyze_stock_factors(self, result: Dict, factor_data: Dict, factor_analysis_results: Dict):
        """Analyze the factors for a single stock."""
        symbol = result['symbol']
        try:
            if hasattr(self.advanced_scanner, 'fetcher'):
                stock_data = self.advanced_scanner.fetcher.fetch_data(symbol)
                if stock_data is not None and len(stock_data) > 60:
                    stock_data['Returns'] = stock_data['Close'].pct_change()
                    stock_factor_analysis = self.factor_model.analyze_stock_factors(
                        symbol, stock_data, factor_data['factors']
                    )
                    if stock_factor_analysis:
                        factor_analysis_results[symbol] = stock_factor_analysis
                        result['factor_analysis'] = stock_factor_analysis
                else:
                    print(f"    [WARNING] Insufficient data for {symbol} (need >60 days, got {len(stock_data) if stock_data is not None else 0})")
        except Exception as e:
            print(f"    [WARNING] Error in factor analysis for {symbol}: {e}")

    def _run_gemini_analysis(self, ml_results: List[Dict], factor_analysis_results: Dict) -> List[Dict]:
        """Run the Gemini pattern and sentiment analysis."""
        if not (self.pattern_analyzer and ml_results):
            return ml_results

        print(f"\n🧠 Running Gemini Pattern Analysis for top {min(len(ml_results), self.config.MAX_STOCKS_FOR_GEMINI)} stocks...")
        enhanced_results = []
        top_stocks = ml_results[:self.config.MAX_STOCKS_FOR_GEMINI]
        symbols_for_sentiment = [result['symbol'] for result in top_stocks]
        sentiment_results = self.gemini_predictor.analyze_news_batch(symbols_for_sentiment)

        for result in top_stocks:
            self._analyze_stock_with_gemini(result, sentiment_results, factor_analysis_results, enhanced_results)
        
        return enhanced_results

    def _analyze_stock_with_gemini(self, result: Dict, sentiment_results: Dict, factor_analysis_results: Dict, enhanced_results: List[Dict]):
        """Analyze a single stock with Gemini."""
        symbol = result['symbol']
        try:
            if hasattr(self.advanced_scanner, 'fetcher'):
                stock_data = self.advanced_scanner.fetcher.fetch_data(symbol)
                if stock_data is not None:
                    indicators = TechnicalIndicators.calculate_all_indicators(stock_data)
                    pattern_analysis = self.pattern_analyzer.analyze_technical_patterns({'symbol': symbol}, indicators)
                    sentiment = sentiment_results.get(symbol, {})
                    stock_factor_analysis = result.get('factor_analysis', {})
                    regime_info = self._get_regime_info()

                    fusion_result = self.fusion_engine.calculate_fusion_score(
                        ml_probability=result.get('ml_probability', 0.5),
                        technical_signals=pattern_analysis,
                        gemini_pattern=pattern_analysis,
                        gemini_sentiment=sentiment,
                        factor_analysis=stock_factor_analysis,
                        regime_info=regime_info
                    )

                    enhanced_result = result.copy()
                    enhanced_result.update({
                        'gemini_pattern': pattern_analysis,
                        'gemini_sentiment': sentiment,
                        'fusion_analysis': fusion_result,
                        'final_score': fusion_result['fusion_score'],
                        'confidence': fusion_result['confidence'],
                        'recommendation': fusion_result['recommendation']
                    })
                    enhanced_results.append(enhanced_result)
        except Exception as e:
            logging.error(f"Error processing {symbol}: {e}")
            enhanced_results.append(result)

    def _get_regime_info(self) -> Optional[Dict]:
        """Get the current market regime information."""
        if self.regime_system and self.config.ENABLE_REGIME_DETECTION:
            try:
                current_regime_analysis = self.regime_system.get_current_regime(return_analysis=True)
                return {
                    'regime': current_regime_analysis.get('regime', 'UNKNOWN'),
                    'confidence': current_regime_analysis.get('confidence', 0.5),
                    'risk_factors': current_regime_analysis.get('risk_factors', []),
                    'regime_characteristics': current_regime_analysis.get('regime_characteristics', {})
                }
            except Exception as regime_error:
                print(f"[WARNING] Error getting regime info: {regime_error}")
        return None

    def _sort_results(self, results: List[Dict]) -> List[Dict]:
        """Sort the analysis results."""
        if not results:
            return []
        try:
            sort_key = 'final_score' if 'final_score' in results[0] else 'ml_probability'
            results.sort(key=lambda x: x.get(sort_key, 0), reverse=True)
        except Exception as sort_error:
            print(f"[WARNING] Error sorting results: {sort_error}")
            print("Using fallback sorting by symbol name...")
            results.sort(key=lambda x: x.get('symbol', 'ZZZ'))
        return results

    def _run_backtesting(self, enhanced_results: List[Dict]) -> Dict:
        """Run the backtesting analysis."""
        if not (self.backtest_engine and enhanced_results):
            return {}

        print(f"\n📈 Running backtesting analysis...")
        try:
            predictions_data = []
            for result in enhanced_results:
                predictions_data.append({
                    'Symbol': result['symbol'],
                    'ML_Probability': result.get('ml_probability', 0.5),
                    'Prediction_Price': result.get('current_price', 0),
                    'prediction_date': datetime.now().strftime('%Y-%m-%d')
                })
            
            if predictions_data:
                predictions_df = pd.DataFrame(predictions_data)
                backtest_results = self.backtest_engine.backtest_predictions(predictions_df)
                if isinstance(backtest_results, pd.DataFrame):
                    return backtest_results.to_dict('records')
                return backtest_results
        except Exception as e:
            print(f"[WARNING] Backtesting failed: {e}")
        return {}

    def _run_portfolio_risk_analysis(self, enhanced_results: List[Dict]) -> Tuple[Dict, Dict]:
        """Run the portfolio risk analysis."""
        if not (self.portfolio_risk_manager and enhanced_results):
            return {}, {}

        print(f"\n🎯 Running portfolio risk analysis...")
        portfolio_risk_analysis = {}
        portfolio_optimization = {}
        try:
            top_predictions = enhanced_results[:20]
            portfolio_methods = ['equal_weight', 'score_weighted']
            if len(top_predictions) >= 3:
                portfolio_methods.append('risk_parity')

            for method in portfolio_methods:
                self._analyze_portfolio_risk_for_method(method, top_predictions, portfolio_risk_analysis)

            if len(top_predictions) >= 3:
                print(f"🔧 Running portfolio optimization...")
                try:
                    symbols_for_opt = [pred['symbol'] for pred in top_predictions]
                    # Try HRP and compare to risk parity
                    rp = self.portfolio_risk_manager.optimize_portfolio_weights(
                        symbols_for_opt, 'risk_parity', self.config.TARGET_VOLATILITY
                    )
                    hrp = self.portfolio_risk_manager.optimize_portfolio_weights(
                        symbols_for_opt, 'hrp', self.config.TARGET_VOLATILITY
                    )
                    # Choose based on lower volatility and higher Sharpe
                    rp_vol = rp.get('optimized_risk_metrics', {}).get('portfolio_volatility', 1)
                    hrp_vol = hrp.get('optimized_risk_metrics', {}).get('portfolio_volatility', 1)
                    rp_sharpe = rp.get('optimized_risk_metrics', {}).get('sharpe_ratio', 0)
                    hrp_sharpe = hrp.get('optimized_risk_metrics', {}).get('sharpe_ratio', 0)
                    portfolio_optimization = hrp if (hrp_vol < rp_vol or hrp_sharpe > rp_sharpe) else rp
                    portfolio_optimization['comparison'] = {
                        'risk_parity': rp.get('optimized_risk_metrics', {}),
                        'hrp': hrp.get('optimized_risk_metrics', {})
                    }
                except Exception as opt_error:
                    print(f"[WARNING] Portfolio optimization failed: {opt_error}")
        except Exception as e:
            print(f"[WARNING] Portfolio risk analysis failed: {e}")
        return portfolio_risk_analysis, portfolio_optimization

    def _analyze_portfolio_risk_for_method(self, method: str, top_predictions: List[Dict], portfolio_risk_analysis: Dict):
        """Analyze portfolio risk for a given construction method."""
        try:
            weights = self._construct_portfolio_weights(top_predictions, method)
            if weights:
                symbols_for_risk = list(weights.keys())
                risk_analysis = self.portfolio_risk_manager.analyze_portfolio_risk(
                    symbols_for_risk, weights, self.config.PORTFOLIO_VALUE
                )
                risk_analysis['construction_method'] = method
                risk_analysis['weights'] = weights
                portfolio_risk_analysis[method] = risk_analysis
        except Exception as method_error:
            print(f"[WARNING] Error in {method} portfolio analysis: {method_error}")

    def _run_kelly_analysis(self, enhanced_results: List[Dict]) -> Tuple[Dict, Dict]:
        """Run the Kelly Criterion position sizing analysis."""
        if not (self.kelly_position_sizer and enhanced_results):
            return {}, {}

        print(f"\n🎯 Running Kelly Criterion position sizing analysis...")
        kelly_position_analysis = {}
        kelly_portfolio_optimization = {}
        try:
            top_kelly_predictions = enhanced_results[:15]
            kelly_individual_results = {}
            historical_data_for_kelly = {}
            ml_probabilities_for_kelly = {}

            for pred in top_kelly_predictions:
                self._calculate_individual_kelly(pred, kelly_individual_results, historical_data_for_kelly, ml_probabilities_for_kelly, enhanced_results)

            kelly_position_analysis = {
                'individual_kelly_results': kelly_individual_results,
                'kelly_enabled_symbols': list(kelly_individual_results.keys()),
                'total_symbols_analyzed': len(kelly_individual_results)
            }

            if len(kelly_individual_results) >= 3:
                print(f"🎲 Running Kelly portfolio optimization...")
                try:
                    symbols_for_kelly_opt = list(kelly_individual_results.keys())
                    kelly_portfolio_optimization = self.kelly_position_sizer.optimize_portfolio_allocation(
                        symbols=symbols_for_kelly_opt,
                        ml_probabilities=ml_probabilities_for_kelly,
                        historical_data=historical_data_for_kelly
                    )
                    kelly_allocations = kelly_portfolio_optimization.get('portfolio_optimization', {}).get('optimal_allocations', {})
                    kelly_position_analysis['portfolio_allocations'] = kelly_allocations
                    kelly_position_analysis['total_portfolio_kelly'] = sum(kelly_allocations.values())
                    kelly_position_analysis['diversification_benefit'] = kelly_portfolio_optimization.get('diversification_benefit', 0)
                except Exception as kelly_opt_error:
                    print(f"[WARNING] Kelly portfolio optimization failed: {kelly_opt_error}")
        except Exception as e:
            print(f"[WARNING] Kelly position sizing analysis failed: {e}")
        return kelly_position_analysis, kelly_portfolio_optimization

    def _calculate_individual_kelly(self, pred: Dict, kelly_individual_results: Dict, historical_data_for_kelly: Dict, ml_probabilities_for_kelly: Dict, enhanced_results: List[Dict]):
        """Calculate the Kelly Criterion for a single stock."""
        symbol = pred['symbol']
        try:
            if hasattr(self.advanced_scanner, 'fetcher'):
                stock_data = self.advanced_scanner.fetcher.fetch_data(symbol)
                if stock_data is not None and len(stock_data) >= self.config.KELLY_LOOKBACK_DAYS:
                    returns = stock_data['Close'].pct_change().dropna()
                    if len(returns) >= 50:
                        historical_data_for_kelly[symbol] = returns.tail(self.config.KELLY_LOOKBACK_DAYS)
            
            ml_prob = pred.get('ml_probability', pred.get('final_score', 0.5))
            if ml_prob >= self.config.MIN_KELLY_CONFIDENCE:
                ml_probabilities_for_kelly[symbol] = ml_prob

            market_conditions = {
                'volatility': getattr(self.advanced_scanner, 'market_context', {}).get('volatility_level', 20),
                'drawdown': 0.0,
                'recent_performance': historical_data_for_kelly.get(symbol, pd.Series()).tail(20) if symbol in historical_data_for_kelly else None
            }

            kelly_result = self.kelly_position_sizer.calculate_position_size(
                symbol=symbol,
                ml_probability=ml_probabilities_for_kelly.get(symbol),
                historical_returns=historical_data_for_kelly.get(symbol),
                market_conditions=market_conditions if self.config.ENABLE_DYNAMIC_KELLY else None
            )

            kelly_individual_results[symbol] = kelly_result

            for enhanced_pred in enhanced_results:
                if enhanced_pred['symbol'] == symbol:
                    enhanced_pred['kelly_position_sizing'] = kelly_result
                    enhanced_pred['recommended_position_size'] = kelly_result['recommended_position_size']
                    enhanced_pred['kelly_confidence'] = kelly_result['position_sizing_confidence']
                    break
        except Exception as kelly_error:
            print(f"[WARNING] Error calculating Kelly position size for {symbol}: {kelly_error}")

    def _run_factor_ranking_analysis(self, factor_analysis_results: Dict) -> Dict:
        """Run the factor-based stock ranking analysis."""
        if not (self.factor_model and factor_analysis_results):
            return {}

        print(f"\n📈 Running factor-based stock ranking...")
        factor_ranking_analysis = {}
        try:
            stock_data_for_ranking = {}
            for symbol in factor_analysis_results:
                if hasattr(self.advanced_scanner, 'fetcher'):
                    stock_data = self.advanced_scanner.fetcher.fetch_data(symbol)
                    if stock_data is not None:
                        stock_data['Returns'] = stock_data['Close'].pct_change()
                        stock_data_for_ranking[symbol] = stock_data
            
            if stock_data_for_ranking:
                ranking_metrics = ['alpha', 'alpha_significance', 'value', 'momentum', 'quality']
                for metric in ranking_metrics:
                    try:
                        ranking = self.factor_model.rank_stocks_by_factors(
                            list(stock_data_for_ranking.keys()), 
                            stock_data_for_ranking,
                            ranking_factor=metric,
                            min_confidence=self.config.MIN_FACTOR_CONFIDENCE
                        )
                        if not ranking.empty:
                            factor_ranking_analysis[f'{metric}_ranking'] = ranking.head(20).to_dict('records')
                    except Exception as e:
                        print(f"    [WARNING] Error creating {metric} ranking: {e}")
            print(f"[OK] Factor ranking analysis completed")
        except Exception as e:
            print(f"[WARNING] Factor ranking analysis failed: {e}")
        return factor_ranking_analysis

    def _get_regime_analysis(self) -> Dict:
        """Get the current market regime analysis."""
        if not (self.regime_system and self.config.ENABLE_REGIME_DETECTION):
            return {}

        try:
            current_regime_info = self.regime_system.get_current_regime(return_analysis=True)
            regime_analysis = {
                'current_regime': current_regime_info.get('regime', 'UNKNOWN'),
                'regime_confidence': current_regime_info.get('confidence', 0.0),
                'regime_characteristics': current_regime_info.get('regime_characteristics', {}),
                'regime_probabilities': current_regime_info.get('regime_probabilities', {}),
                'regime_transition_risks': current_regime_info.get('transition_risks', []),
                'regime_based_recommendations': current_regime_info.get('recommendations', [])
            }
            if hasattr(self.regime_system, 'analyzer'):
                try:
                    transition_forecast = self.regime_system.analyzer.forecast_regime_transitions(
                        self.regime_system.detector or self.regime_system.garch_detector, 
                        horizon=30
                    )
                    regime_analysis['transition_forecast'] = transition_forecast
                except Exception as transition_error:
                    print(f"[WARNING] Regime transition forecast failed: {transition_error}")
            return regime_analysis
        except Exception as regime_error:
            print(f"[WARNING] Error compiling regime analysis: {regime_error}")
        return {}

    def _compile_final_results(self, start_time, symbols, ml_results, enhanced_results, backtest_results, portfolio_risk_analysis, portfolio_optimization, kelly_position_analysis, kelly_portfolio_optimization, factor_analysis_results, factor_ranking_analysis, regime_analysis) -> Dict:
        """Compile the final results dictionary."""
        return {
            'timestamp': datetime.now().isoformat(),
            'analysis_duration': time.time() - start_time,
            'total_symbols_analyzed': len(symbols),
            'ml_results_count': len(ml_results),
            'enhanced_results_count': len(enhanced_results),
            'enhanced_predictions': enhanced_results,
            'backtest_results': backtest_results,
            'portfolio_risk_analysis': portfolio_risk_analysis,
            'portfolio_optimization': portfolio_optimization,
            'kelly_position_analysis': kelly_position_analysis,
            'kelly_portfolio_optimization': kelly_portfolio_optimization,
            'factor_analysis_results': factor_analysis_results,
            'factor_ranking_analysis': factor_ranking_analysis,
            'factor_data_summary': self._create_factor_data_summary(factor_analysis_results),
            'regime_analysis': regime_analysis,
            'market_context': getattr(self.advanced_scanner, 'market_context', {}),
            'gemini_enabled': self.pattern_analyzer is not None,
            'portfolio_risk_enabled': self.portfolio_risk_manager is not None,
            'kelly_sizing_enabled': self.kelly_position_sizer is not None,
            'factor_analysis_enabled': self.factor_model is not None,
            'regime_detection_enabled': self.regime_system is not None
        }
        
    def predict_comprehensive(self, symbols: List[str]) -> Dict:
        """Run comprehensive prediction analysis with robust error handling"""
        
        print(f"\n[ANALYSIS] Starting comprehensive analysis for {len(symbols)} symbols...")
        start_time = time.time()

        # Step 1: Run advanced ML analysis
        print("\n[CHART] Running ML and Technical Analysis...")
        ml_results = self._run_ml_analysis(symbols)

        if not ml_results:
            print("[ERROR] No ML results obtained. Aborting analysis.")
            return {}

        # Step 2: Run factor analysis
        factor_analysis_results = self._run_factor_analysis(ml_results)

        # Step 3: Run Gemini pattern analysis
        enhanced_results = self._run_gemini_analysis(ml_results, factor_analysis_results)

        # Step 4: Sort results
        enhanced_results = self._sort_results(enhanced_results)

        # Step 5: Run backtesting
        backtest_results = self._run_backtesting(enhanced_results)

        # Step 6: Run portfolio risk analysis
        portfolio_risk_analysis, portfolio_optimization = self._run_portfolio_risk_analysis(enhanced_results)

        # Step 7: Run Kelly Criterion analysis
        kelly_position_analysis, kelly_portfolio_optimization = self._run_kelly_analysis(enhanced_results)
        
        # Step 8: Run factor ranking analysis
        factor_ranking_analysis = self._run_factor_ranking_analysis(factor_analysis_results)

        # Step 9: Get regime analysis
        regime_analysis = self._get_regime_analysis()

        # Step 10: Compile final results
        final_results = self._compile_final_results(
            start_time, symbols, ml_results, enhanced_results, backtest_results,
            portfolio_risk_analysis, portfolio_optimization,
            kelly_position_analysis, kelly_portfolio_optimization,
            factor_analysis_results, factor_ranking_analysis, regime_analysis
        )

        # Save and return results
        if self.config.SAVE_DETAILED_ANALYSIS:
            self._save_results(final_results)
        
        self.results_history.append(final_results)
        
        return final_results
    
    def _construct_portfolio_weights(self, predictions: List[Dict], method: str) -> Dict[str, float]:
        """Construct portfolio weights from predictions"""
        try:
            if method == 'equal_weight':
                # Equal weight allocation
                weight = 1.0 / len(predictions)
                return {pred['symbol']: weight for pred in predictions if 'symbol' in pred}
            
            elif method == 'score_weighted':
                # Weight by fusion score or ML probability
                scores = []
                symbols = []
                
                for pred in predictions:
                    if 'symbol' in pred:
                        # Use fusion score if available, otherwise ML probability
                        score = pred.get('final_score', pred.get('ml_probability', 0.5))
                        if score > 0.5:  # Only include positive predictions
                            scores.append(score)
                            symbols.append(pred['symbol'])
                
                if not scores:
                    return {}
                
                # Normalize scores to weights
                total_score = sum(scores)
                weights = {symbol: score / total_score for symbol, score in zip(symbols, scores)}
                return weights
            
            elif method == 'risk_parity':
                # Use risk manager's optimization
                symbols = [pred['symbol'] for pred in predictions if 'symbol' in pred]
                if len(symbols) < 2:
                    return {symbols[0]: 1.0} if symbols else {}
                
                if self.portfolio_risk_manager:
                    optimization_result = self.portfolio_risk_manager.optimize_portfolio_weights(
                        symbols, 'risk_parity', self.config.TARGET_VOLATILITY
                    )
                    return optimization_result.get('optimized_weights', {})
                else:
                    # Fallback to equal weight
                    weight = 1.0 / len(symbols)
                    return {symbol: weight for symbol in symbols}
            
            else:
                raise ValueError(f"Unknown portfolio method: {method}")
                
        except Exception as e:
            print(f"[WARNING] Error constructing portfolio weights: {e}")
            return {}
    
    def _create_factor_data_summary(self, factor_data: Dict) -> Dict:
        """Create summary of factor data for reporting"""
        try:
            if not factor_data or 'factors' not in factor_data:
                return {'status': 'no_factor_data'}
            
            factors_df = factor_data['factors']
            
            # Calculate factor statistics
            summary = {
                'status': 'available',
                'data_period': {
                    'start_date': factors_df.index[0].strftime('%Y-%m-%d') if len(factors_df) > 0 else None,
                    'end_date': factors_df.index[-1].strftime('%Y-%m-%d') if len(factors_df) > 0 else None,
                    'total_days': len(factors_df)
                },
                'factor_statistics': {}
            }
            
            # Statistics for each factor
            for column in factors_df.columns:
                if column != 'RF':  # Skip risk-free rate
                    factor_stats = {
                        'mean_return': factors_df[column].mean(),
                        'volatility': factors_df[column].std(),
                        'sharpe_ratio': factors_df[column].mean() / factors_df[column].std() if factors_df[column].std() > 0 else 0,
                        'skewness': factors_df[column].skew(),
                        'kurtosis': factors_df[column].kurtosis(),
                        'max_drawdown': self._calculate_max_drawdown(factors_df[column])
                    }
                    summary['factor_statistics'][column] = factor_stats
            
            # Factor correlations
            correlations = factors_df.corr()
            summary['factor_correlations'] = correlations.to_dict()
            
            return summary
            
        except Exception as e:
            logging.error(f"Error creating factor data summary: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _calculate_max_drawdown(self, returns_series: pd.Series) -> float:
        """Calculate maximum drawdown for a return series"""
        try:
            cumulative = (1 + returns_series).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            return drawdown.min()
        except:
            return 0.0
    
    def _save_results(self, results: Dict):
        """Save detailed analysis results"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"integrated_analysis_{timestamp}.json"
            filepath = os.path.join(self.config.RESULTS_DIR, filename)
            
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2, default=str)
                
            print(f"💾 Results saved to: {filepath}")
            
        except Exception as e:
            logging.error(f"Error saving results: {e}")
    
    def display_comprehensive_results(self, results: Dict, top_n: int = 15):
        """Display comprehensive results with all analysis components"""
        
        if not results or 'enhanced_predictions' not in results:
            print("[ERROR] No results to display")
            return
        
        enhanced_predictions = results['enhanced_predictions']
        
        print(f"\n{'='*100}")
        print("[ADVANCED] INTEGRATED STOCK PREDICTION RESULTS")
        print(f"Analysis completed in {results['analysis_duration']:.1f} seconds")
        print(f"Symbols analyzed: {results['total_symbols_analyzed']}")
        print(f"Gemini AI: {'[OK] Enabled' if results['gemini_enabled'] else '[ERROR] Disabled'}")
        print(f"Portfolio Risk: {'[OK] Enabled' if results.get('portfolio_risk_enabled', False) else '[ERROR] Disabled'}")
        print(f"Kelly Criterion: {'[OK] Enabled' if results.get('kelly_sizing_enabled', False) else '[ERROR] Disabled'}")
        print(f"Factor Analysis: {'[OK] Enabled' if results.get('factor_analysis_enabled', False) else '[ERROR] Disabled'}")
        print(f"Regime Detection: {'[OK] Enabled' if results.get('regime_detection_enabled', False) else '[ERROR] Disabled'}")
        print(f"{'='*100}")
        
        # Display market context if available
        if 'market_context' in results and results['market_context']:
            self._display_market_context(results['market_context'])
        
        # Display regime analysis if available
        if 'regime_analysis' in results and results['regime_analysis']:
            self._display_regime_analysis(results['regime_analysis'])
        
        # Display top predictions
        print(f"\n[CHART] TOP {min(top_n, len(enhanced_predictions))} PREDICTIONS:")
        print(f"{'='*100}")
        
        headers = ["Rank", "Symbol", "ML Prob", "Fusion Score", "Confidence", "Recommendation", "Kelly Size", "Pattern", "Sentiment", "Alpha", "Factor", "Alloc(HRP/RP)", "Top Drivers"]
        print(f"{headers[0]:<4} {headers[1]:<8} {headers[2]:<8} {headers[3]:<12} {headers[4]:<10} {headers[5]:<14} {headers[6]:<10} {headers[7]:<15} {headers[8]:<10} {headers[9]:<7} {headers[10]:<8} {headers[11]:<14} {headers[12]:<24}")
        print("-" * 175)
        
        for i, pred in enumerate(enhanced_predictions[:top_n], 1):
            try:
                symbol = pred.get('symbol', 'UNKNOWN')
                ml_prob = pred.get('ml_probability', 0.5)
                
                # Fusion analysis with safe defaults
                fusion_score = pred.get('final_score', ml_prob)
                confidence = pred.get('confidence', 0.5)
                recommendation = pred.get('recommendation', 'HOLD')
                
                # Pattern info with safe access
                pattern_data = pred.get('gemini_pattern', {})
                pattern = pattern_data.get('pattern_type', 'N/A')[:14] if isinstance(pattern_data, dict) else 'N/A'
                
                # Kelly position size with safe access
                kelly_size = pred.get('recommended_position_size', 0.0)
                
                # Sentiment with safe access
                sentiment_data = pred.get('gemini_sentiment', {})
                sentiment = sentiment_data.get('trade_signal', 'neutral')[:9] if isinstance(sentiment_data, dict) else 'neutral'
                
                # Factor analysis with safe access
                factor_analysis = pred.get('factor_analysis', {})
                factor_exposures = factor_analysis.get('factor_exposures', {}) if isinstance(factor_analysis, dict) else {}
                five_factor = factor_exposures.get('five_factor_loadings', {}) if isinstance(factor_exposures, dict) else {}
                alpha = five_factor.get('Alpha', 0) if isinstance(five_factor, dict) else 0
                factor_style = factor_exposures.get('factor_style_classification', {}).get('overall_style', 'N/A')[:7] if isinstance(factor_exposures, dict) else 'N/A'
                
                # Optional allocation display if portfolio optimization present
                alloc_str = ""
                if 'portfolio_optimization' in results and results['portfolio_optimization']:
                    allocs = results['portfolio_optimization'].get('optimized_weights', {})
                    if symbol in allocs:
                        alloc_str = f"{allocs[symbol]:.1%}"
                drivers = pred.get('scores', {}).get('top_drivers', [])
                drivers_str = ", ".join(drivers)[:24]
                print(f"{i:<4} {symbol:<8} {ml_prob:.3f}    {fusion_score:.3f}       {confidence:.3f}      {recommendation:<14} {kelly_size:.3f}    {pattern:<15} {sentiment:<10} {alpha:.3f}   {factor_style:<8} {alloc_str:<14} {drivers_str:<24}")
                
            except Exception as display_error:
                print(f"{i:<4} ERROR    Error displaying result {i}: {display_error}")
                continue
        
        # Display detailed analysis for top 5
        print(f"\n[ANALYSIS] DETAILED ANALYSIS - TOP 5:")
        print(f"{'='*100}")
        
        for i, pred in enumerate(enhanced_predictions[:5], 1):
            self._display_detailed_prediction(pred, i)
        
        # Display portfolio risk analysis
        if 'portfolio_risk_analysis' in results and results['portfolio_risk_analysis']:
            self._display_portfolio_risk_summary(results['portfolio_risk_analysis'])
        
        # Display portfolio optimization
        if 'portfolio_optimization' in results and results['portfolio_optimization']:
            self._display_portfolio_optimization_summary(results['portfolio_optimization'])
        
        # Display Kelly position sizing analysis
        if 'kelly_position_analysis' in results and results['kelly_position_analysis']:
            self._display_kelly_analysis_summary(results['kelly_position_analysis'])
        
        # Display Kelly portfolio optimization
        if 'kelly_portfolio_optimization' in results and results['kelly_portfolio_optimization']:
            self._display_kelly_portfolio_summary(results['kelly_portfolio_optimization'])
        
        # Display factor analysis results
        if 'factor_analysis_results' in results and results['factor_analysis_results']:
            self._display_factor_analysis_summary(results['factor_analysis_results'])
        
        # Display factor ranking results
        if 'factor_ranking_analysis' in results and results['factor_ranking_analysis']:
            self._display_factor_ranking_summary(results['factor_ranking_analysis'])
        
        # Display backtesting results
        if 'backtest_results' in results and results['backtest_results']:
            self._display_backtest_summary(results['backtest_results'])
    
    def _display_market_context(self, market_context: Dict):
        """Display market context information"""
        print(f"\n🌍 MARKET CONTEXT:")
        print("-" * 50)
        
        regime = market_context.get('regime', 'UNKNOWN')
        volatility = market_context.get('volatility_level', 'UNKNOWN')
        
        print(f"Market Regime: {regime}")
        print(f"Volatility Level: {volatility}")
        
        if 'adaptive_threshold' in market_context:
            print(f"Adaptive Threshold: {market_context['adaptive_threshold']:.3f}")
    
    def _display_regime_analysis(self, regime_analysis: Dict):
        """Display regime detection analysis information"""
        print(f"\n[CHART] MARKET REGIME ANALYSIS:")
        print("-" * 50)
        
        current_regime = regime_analysis.get('current_regime', 'UNKNOWN')
        regime_confidence = regime_analysis.get('regime_confidence', 0.0)
        
        print(f"Current Market Regime: {current_regime}")
        print(f"Regime Confidence: {regime_confidence:.1%}")
        
        # Display regime characteristics if available
        regime_chars = regime_analysis.get('regime_characteristics', {})
        if regime_chars:
            print(f"Regime Characteristics:")
            for key, value in regime_chars.items():
                if isinstance(value, (int, float)):
                    print(f"  • {key.replace('_', ' ').title()}: {value:.3f}")
                else:
                    print(f"  • {key.replace('_', ' ').title()}: {value}")
        
        # Display regime probabilities if available
        regime_probs = regime_analysis.get('regime_probabilities', {})
        if regime_probs:
            print(f"\nRegime Probabilities:")
            for regime, prob in regime_probs.items():
                print(f"  • {regime}: {prob:.1%}")
        
        # Display transition forecast if available
        transition_forecast = regime_analysis.get('transition_forecast', {})
        if transition_forecast:
            print(f"\nRegime Transition Forecast (30-day):")
            transition_probs = transition_forecast.get('transition_probabilities', {})
            for regime, prob in transition_probs.items():
                if prob > 0.1:  # Only show significant probabilities
                    print(f"  • Transition to {regime}: {prob:.1%}")
        
        # Display regime-based recommendations if available
        recommendations = regime_analysis.get('regime_based_recommendations', [])
        if recommendations:
            print(f"\nRegime-Based Recommendations:")
            for i, rec in enumerate(recommendations[:3], 1):  # Top 3 recommendations
                print(f"  {i}. {rec}")
    
    def _display_detailed_prediction(self, pred: Dict, rank: int):
        """Display detailed analysis for a single prediction"""
        try:
            symbol = pred.get('symbol', 'UNKNOWN')
            
            print(f"\n#{rank}. {symbol} - Detailed Analysis:")
            print("-" * 60)
            
            # Basic metrics with safe access
            ml_prob = pred.get('ml_probability', 0.5)
            print(f"ML Probability: {ml_prob:.3f}")
        except Exception as e:
            print(f"\n#{rank}. ERROR - Failed to display prediction: {e}")
            return
        
        # Fusion analysis with safe access
        fusion_data = pred.get('fusion_analysis', {})
        if fusion_data and isinstance(fusion_data, dict):
            print(f"Fusion Score: {fusion_data.get('fusion_score', 0):.3f}")
            print(f"Confidence: {fusion_data.get('confidence', 0):.3f}")
            print(f"Recommendation: {fusion_data.get('recommendation', 'HOLD')}")
            
            # Component breakdown
            components = fusion_data.get('components', {})
            if isinstance(components, dict):
                print(f"Component Scores:")
                print(f"  • ML: {components.get('ml_score', 0):.3f}")
                print(f"  • Technical: {components.get('technical_score', 0):.3f}")
                print(f"  • Pattern: {components.get('pattern_score', 0):.3f}")
                print(f"  • Sentiment: {components.get('sentiment_score', 0):.3f}")
                print(f"  • Factor: {components.get('factor_score', 0):.3f}")
        
        # Gemini pattern analysis with safe access
        pattern_data = pred.get('gemini_pattern', {})
        if pattern_data and isinstance(pattern_data, dict):
            print(f"Pattern Analysis:")
            print(f"  • Type: {pattern_data.get('pattern_type', 'N/A')}")
            print(f"  • Strength: {pattern_data.get('pattern_strength', 'N/A')}")
            print(f"  • Breakout Probability: {pattern_data.get('breakout_probability', 0):.2f}")
            
            reasoning = pattern_data.get('reasoning')
            if reasoning:
                print(f"  • Reasoning: {reasoning}")
        
        # Sentiment analysis with safe access
        sentiment_data = pred.get('gemini_sentiment', {})
        if sentiment_data and isinstance(sentiment_data, dict):
            print(f"Sentiment Analysis:")
            print(f"  • Score: {sentiment_data.get('sentiment_score', 0):.2f}")
            print(f"  • Signal: {sentiment_data.get('trade_signal', 'neutral')}")
            print(f"  • Impact: {sentiment_data.get('impact_score', 5)}/10")
            
            reasoning = sentiment_data.get('reasoning')
            if reasoning:
                print(f"  • Reasoning: {reasoning}")
        
        # Kelly position sizing with safe access
        kelly_data = pred.get('kelly_position_sizing', {})
        if kelly_data and isinstance(kelly_data, dict):
            print(f"Kelly Position Sizing:")
            print(f"  • Recommended Size: {kelly_data.get('recommended_position_size', 0):.3f}")
            print(f"  • Kelly Confidence: {kelly_data.get('position_sizing_confidence', 0):.3f}")
            
            risk_assessment = kelly_data.get('risk_assessment', {})
            if risk_assessment:
                print(f"  • Risk Level: {risk_assessment.get('risk_level', 'UNKNOWN')}")
                
                risk_factors = risk_assessment.get('risk_factors', [])
                if risk_factors:
                    print(f"  • Risk Factors: {', '.join(risk_factors[:2])}")  # Show first 2
            
            # Kelly calculation details
            kelly_calc = kelly_data.get('kelly_calculation', {})
            if kelly_calc:
                print(f"  • Win Rate: {kelly_calc.get('win_rate', 0):.3f}")
                print(f"  • Payoff Ratio: {kelly_calc.get('payoff_ratio', 0):.3f}")
                print(f"  • Full Kelly: {kelly_calc.get('kelly_fraction', 0):.3f}")
        
        # Factor analysis with safe access
        factor_analysis = pred.get('factor_analysis', {})
        if factor_analysis and isinstance(factor_analysis, dict):
            print(f"Factor Analysis:")
            
            factor_exposures = factor_analysis.get('factor_exposures', {})
            if factor_exposures and isinstance(factor_exposures, dict):
                five_factor = factor_exposures.get('five_factor_loadings', {})
                if five_factor and isinstance(five_factor, dict):
                    print(f"  • Alpha: {five_factor.get('Alpha', 0):.4f} (t-stat: {five_factor.get('Alpha_t_stat', 0):.2f})")
                    print(f"  • Market Beta: {five_factor.get('Market', 1):.3f}")
                    print(f"  • Size Loading: {five_factor.get('Size', 0):.3f}")
                    print(f"  • Value Loading: {five_factor.get('Value', 0):.3f}")
                    print(f"  • R-Squared: {five_factor.get('R_squared', 0):.3f}")
                
                style_classification = factor_exposures.get('factor_style_classification', {})
                if style_classification and isinstance(style_classification, dict):
                    print(f"  • Factor Style: {style_classification.get('overall_style', 'Unknown')}")
                    print(f"  • Style Confidence: {style_classification.get('style_confidence', 0):.3f}")
            
            # Performance attribution
            attribution = factor_analysis.get('performance_attribution', {})
            if attribution and isinstance(attribution, dict):
                factor_attr = attribution.get('factor_attribution', {})
                if factor_attr and isinstance(factor_attr, dict):
                    print(f"  • Alpha Contribution: {factor_attr.get('Alpha_Contribution', 0):.4f}")
                    print(f"  • Total Return Attribution: {factor_attr.get('Total_Return', 0):.4f}")
    
    def _display_portfolio_risk_summary(self, portfolio_risk_analysis: Dict):
        """Display portfolio risk analysis summary"""
        print(f"\n💼 PORTFOLIO RISK ANALYSIS:")
        print("=" * 80)
        
        # Display analysis for each method
        for method, analysis in portfolio_risk_analysis.items():
            if not analysis:
                continue
                
            print(f"\n[CHART] {method.replace('_', ' ').title()} Portfolio:")
            print("-" * 50)
            
            # Key risk metrics
            summary_metrics = analysis.get('summary_metrics', {})
            var_analysis = analysis.get('var_analysis', {})
            correlation_analysis = analysis.get('correlation_analysis', {})
            
            # Portfolio metrics
            portfolio_vol = summary_metrics.get('portfolio_volatility', 0)
            sharpe_ratio = summary_metrics.get('sharpe_ratio', 0)
            var_95_1d = var_analysis.get('var_95_1', {}).get('historical', 0)
            effective_assets = correlation_analysis.get('effective_assets', 0)
            concentration_score = correlation_analysis.get('concentration_score', 0)
            
            print(f"Portfolio Volatility: {portfolio_vol*100:.2f}%")
            print(f"Sharpe Ratio: {sharpe_ratio:.3f}")
            print(f"VaR (95%, 1d): {var_95_1d*100:.2f}% (${var_95_1d * self.config.PORTFOLIO_VALUE:,.0f})")
            print(f"Effective Assets: {effective_assets:.1f}")
            print(f"Concentration Score: {concentration_score:.3f}")
            
            # Risk alerts
            risk_alerts = analysis.get('risk_alerts', [])
            if risk_alerts:
                print(f"\n[WARNING] Risk Alerts ({len(risk_alerts)}):")
                for alert in risk_alerts[:3]:  # Show top 3 alerts
                    print(f"  • [{alert['level']}] {alert['message']}")
            
            # Top positions
            weights = analysis.get('weights', {})
            if weights:
                print(f"\nTop Positions:")
                sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
                for symbol, weight in sorted_weights[:5]:
                    print(f"  • {symbol}: {weight:.1%}")
    
    def _display_portfolio_optimization_summary(self, portfolio_optimization: Dict):
        """Display portfolio optimization summary"""
        print(f"\n🎯 PORTFOLIO OPTIMIZATION:")
        print("=" * 80)
        
        recommended_method = portfolio_optimization.get('recommended_method', 'N/A')
        optimization_summary = portfolio_optimization.get('optimization_summary', {})
        
        print(f"Recommended Method: {recommended_method.replace('_', ' ').title()}")
        
        if optimization_summary:
            print(f"\nMethod Comparison:")
            print("-" * 50)
            headers = ["Method", "Volatility", "Sharpe", "VaR (95%)", "Eff. Assets"]
            print(f"{headers[0]:<15} {headers[1]:<10} {headers[2]:<8} {headers[3]:<10} {headers[4]:<12}")
            print("-" * 60)
            
            for method, metrics in optimization_summary.items():
                volatility = metrics.get('volatility', 0) * 100
                sharpe = metrics.get('sharpe_ratio', 0)
                var_95 = metrics.get('var_95_1d', 0) * 100
                effective_assets = metrics.get('effective_assets', 0)
                
                method_name = method.replace('_', ' ').title()[:14]
                print(f"{method_name:<15} {volatility:<10.2f} {sharpe:<8.3f} {var_95:<10.2f} {effective_assets:<12.1f}")
        
        # Recommended weights
        recommended_weights = portfolio_optimization.get('recommended_weights', {})
        if recommended_weights:
            print(f"\nRecommended Allocation:")
            print("-" * 30)
            sorted_weights = sorted(recommended_weights.items(), key=lambda x: x[1], reverse=True)
            for symbol, weight in sorted_weights:
                print(f"{symbol}: {weight:.1%}")
        
        # Improvement metrics
        improvement_metrics = portfolio_optimization.get('improvement_metrics', {})
        if improvement_metrics:
            vol_reduction = improvement_metrics.get('volatility_reduction', 0)
            sharpe_improvement = improvement_metrics.get('sharpe_improvement', 0)
            print(f"\nImprovement vs Equal Weight:")
            print(f"Volatility Reduction: {vol_reduction*100:+.2f}%")
            print(f"Sharpe Ratio Improvement: {sharpe_improvement:+.3f}")
    
    def _display_kelly_analysis_summary(self, kelly_analysis: Dict):
        """Display Kelly position sizing analysis summary"""
        print(f"\n🎯 KELLY CRITERION POSITION SIZING:")
        print("=" * 80)
        
        symbols_analyzed = kelly_analysis.get('total_symbols_analyzed', 0)
        print(f"Symbols analyzed with Kelly: {symbols_analyzed}")
        
        if kelly_analysis.get('portfolio_allocations'):
            print(f"\n[CHART] Kelly Portfolio Allocations:")
            print("-" * 50)
            allocations = kelly_analysis['portfolio_allocations']
            total_kelly = kelly_analysis.get('total_portfolio_kelly', 0)
            
            print(f"Total Portfolio Kelly: {total_kelly:.3f}")
            print(f"Diversification Benefit: {kelly_analysis.get('diversification_benefit', 0):.3f}")
            
            print(f"\nOptimal Kelly Allocations:")
            sorted_allocations = sorted(allocations.items(), key=lambda x: x[1], reverse=True)
            for symbol, allocation in sorted_allocations:
                print(f"  {symbol}: {allocation:.3f} ({allocation/total_kelly:.1%} of total)" if total_kelly > 0 else f"  {symbol}: {allocation:.3f}")
        
        # Display individual Kelly results summary
        individual_results = kelly_analysis.get('individual_kelly_results', {})
        if individual_results:
            print(f"\n📋 Individual Kelly Analysis Summary:")
            print("-" * 60)
            print(f"{'Symbol':<8} {'Kelly Size':<10} {'Confidence':<10} {'Risk Level':<10} {'Win Rate':<10}")
            print("-" * 60)
            
            for symbol, result in individual_results.items():
                kelly_size = result.get('recommended_position_size', 0)
                confidence = result.get('position_sizing_confidence', 0)
                risk_level = result.get('risk_assessment', {}).get('risk_level', 'UNKNOWN')
                win_rate = result.get('win_rate_analysis', {}).get('final_win_rate', 0)
                
                print(f"{symbol:<8} {kelly_size:<10.3f} {confidence:<10.3f} {risk_level:<10} {win_rate:<10.3f}")
    
    def _display_kelly_portfolio_summary(self, kelly_portfolio: Dict):
        """Display Kelly portfolio optimization summary"""
        print(f"\n🎲 KELLY PORTFOLIO OPTIMIZATION:")
        print("=" * 80)
        
        portfolio_opt = kelly_portfolio.get('portfolio_optimization', {})
        if portfolio_opt:
            print(f"Portfolio Status: {portfolio_opt.get('status', 'Unknown')}")
            
            # Individual vs Portfolio Kelly comparison
            individual_kellys = kelly_portfolio.get('individual_kellys', {})
            optimal_allocations = portfolio_opt.get('optimal_allocations', {})
            
            if individual_kellys and optimal_allocations:
                print(f"\n📈 Individual vs Portfolio Kelly Comparison:")
                print("-" * 70)
                print(f"{'Symbol':<8} {'Individual Kelly':<15} {'Portfolio Kelly':<15} {'Difference':<15}")
                print("-" * 70)
                
                for symbol in individual_kellys:
                    individual = individual_kellys[symbol]
                    portfolio = optimal_allocations.get(symbol, 0)
                    difference = portfolio - individual
                    
                    print(f"{symbol:<8} {individual:<15.3f} {portfolio:<15.3f} {difference:<15.3f}")
                
                total_individual = sum(individual_kellys.values())
                total_portfolio = sum(optimal_allocations.values())
                diversification_benefit = kelly_portfolio.get('diversification_benefit', 0)
                
                print("-" * 70)
                print(f"{'TOTAL':<8} {total_individual:<15.3f} {total_portfolio:<15.3f} {total_portfolio - total_individual:<15.3f}")
                print(f"\nDiversification Benefit: {diversification_benefit:.3f}")
                print(f"Risk Reduction: {(1 - total_portfolio/total_individual)*100:.1f}%" if total_individual > 0 else "Risk Reduction: N/A")
        
        # Validation results
        validation = kelly_portfolio.get('portfolio_validation', {})
        if validation and validation.get('status') != 'error':
            print(f"\n🧪 Monte Carlo Validation Results:")
            print("-" * 50)
            print(f"Mean Final Wealth: {validation.get('mean_final_wealth', 0):.3f}")
            print(f"Probability of Loss: {validation.get('probability_of_loss', 0):.3f}")
            print(f"Mean Max Drawdown: {validation.get('mean_max_drawdown', 0):.3f}")
            print(f"Expected Log Growth: {validation.get('expected_log_growth', 0):.4f}")
    
    def _display_backtest_summary(self, backtest_results: Dict):
        """Display backtesting summary"""
        print(f"\n📈 BACKTESTING SUMMARY:")
        print("-" * 50)
        
        if 'summary' in backtest_results:
            summary = backtest_results['summary']
            print(f"Total Return: {summary.get('total_return', 0)*100:.1f}%")
            print(f"Sharpe Ratio: {summary.get('sharpe_ratio', 0):.2f}")
            print(f"Max Drawdown: {summary.get('max_drawdown', 0)*100:.1f}%")
            print(f"Win Rate: {summary.get('win_rate', 0)*100:.1f}%")
    
    def _display_factor_analysis_summary(self, factor_analysis_results: Dict):
        """Display factor analysis summary"""
        print(f"\n[CHART] FACTOR ANALYSIS SUMMARY:")
        print("=" * 80)
        
        print(f"Stocks analyzed with factor models: {len(factor_analysis_results)}")
        
        # Aggregate statistics
        alpha_stats = []
        style_distribution = {}
        significant_alphas = 0
        
        for symbol, analysis in factor_analysis_results.items():
            try:
                factor_exposures = analysis.get('factor_exposures', {})
                five_factor = factor_exposures.get('five_factor_loadings', {})
                
                if five_factor:
                    alpha = five_factor.get('Alpha', 0)
                    alpha_t_stat = five_factor.get('Alpha_t_stat', 0)
                    alpha_stats.append(alpha)
                    
                    if abs(alpha_t_stat) > 2.0:  # Statistically significant
                        significant_alphas += 1
                
                # Style distribution
                style_class = factor_exposures.get('factor_style_classification', {})
                style = style_class.get('overall_style', 'Unknown')
                style_distribution[style] = style_distribution.get(style, 0) + 1
                
            except Exception as e:
                continue
        
        if alpha_stats:
            print(f"\nAlpha Statistics:")
            print(f"  Average Alpha: {np.mean(alpha_stats):.4f}")
            print(f"  Alpha Volatility: {np.std(alpha_stats):.4f}")
            print(f"  Positive Alphas: {sum(1 for a in alpha_stats if a > 0)}/{len(alpha_stats)}")
            print(f"  Statistically Significant: {significant_alphas}/{len(alpha_stats)}")
        
        if style_distribution:
            print(f"\nFactor Style Distribution:")
            for style, count in sorted(style_distribution.items(), key=lambda x: x[1], reverse=True):
                print(f"  {style}: {count} stocks ({count/len(factor_analysis_results)*100:.1f}%)")
    
    def _display_factor_ranking_summary(self, factor_ranking_analysis: Dict):
        """Display factor ranking summary"""
        print(f"\n📈 FACTOR RANKING ANALYSIS:")
        print("=" * 80)
        
        for ranking_type, rankings in factor_ranking_analysis.items():
            if rankings:
                print(f"\n🏆 Top {ranking_type.replace('_', ' ').title()}:")
                print("-" * 60)
                print(f"{'Rank':<4} {'Symbol':<8} {'Alpha':<8} {'Beta':<6} {'Size':<6} {'Value':<6} {'R²':<6}")
                print("-" * 60)
                
                for i, stock in enumerate(rankings, 1):
                    symbol = stock.get('Symbol', 'N/A')
                    alpha = stock.get('Alpha', 0)
                    beta = stock.get('Market_Beta', 1)
                    size = stock.get('Size_Loading', 0)
                    value = stock.get('Value_Loading', 0)
                    r_squared = stock.get('R_Squared', 0)
                    
                    print(f"{i:<4} {symbol:<8} {alpha:<8.3f} {beta:<6.2f} {size:<6.2f} {value:<6.2f} {r_squared:<6.3f}")
                
                print()  # Empty line between rankings
    
    def validate_prediction_models(self, symbols: List[str], validation_period_days: int = 30) -> Dict:
        """
        Perform comprehensive time series validation of the prediction models.
        
        Parameters
        ----------
        symbols : List[str]
            List of stock symbols to validate on
        validation_period_days : int
            Number of days to use for validation data
            
        Returns
        -------
        validation_results : Dict
            Comprehensive validation results and metrics
        """
        
        if TimeSeriesValidator is None:
            print("[WARNING] Time series validation framework not available")
            return {}
        
        try:
            print("\n" + "="*70)
            print("[ANALYSIS] COMPREHENSIVE MODEL VALIDATION")
            print("="*70)
            
            # Get prediction data for all symbols
            validation_results = {
                'symbols_validated': symbols,
                'validation_period_days': validation_period_days,
                'ml_model_results': {},
                'integrated_model_results': {},
                'leakage_analysis': {},
                'recommendations': []
            }
            
            # Validate the underlying ML models if available
            if hasattr(self.advanced_scanner, 'predictor') and hasattr(self.advanced_scanner.predictor, 'models'):
                print("\n[CHART] Validating ML Models...")
                
                # Get features and targets for validation
                features_dict = {}
                targets_dict = {}
                
                for symbol in symbols[:5]:  # Limit to first 5 for validation performance
                    try:
                        print(f"  Preparing data for {symbol}...")
                        # Get technical indicators
                        indicators = self.advanced_scanner.technical_indicators.calculate_indicators(symbol)
                        
                        if len(indicators) > validation_period_days:
                            # Prepare features and targets
                            features, targets = self.advanced_scanner.predictor._prepare_features(
                                indicators, symbol
                            )
                            
                            if len(features) > 0:
                                features_dict[symbol] = features
                                targets_dict[symbol] = targets
                                
                    except Exception as e:
                        print(f"    [WARNING] Error preparing data for {symbol}: {e}")
                        continue
                
                if features_dict:
                    # Combine all features for validation
                    all_features = []
                    all_targets = []
                    all_groups = []
                    
                    for symbol in features_dict:
                        all_features.append(features_dict[symbol])
                        all_targets.append(targets_dict[symbol])
                        all_groups.extend([symbol] * len(features_dict[symbol]))
                    
                    if all_features:
                        X = pd.concat(all_features)
                        y = pd.concat(all_targets)
                        groups = np.array(all_groups)
                        
                        print(f"  Validation dataset: {len(X)} samples, {len(np.unique(groups))} stocks")
                        
                        # Test different embargo periods
                        embargo_periods = [1, 3, 7]
                        best_results = {}
                        
                        for embargo_days in embargo_periods:
                            print(f"\n  📅 Testing {embargo_days}-day embargo period...")
                            
                            validator = TimeSeriesValidator(
                                n_splits=3,
                                embargo_days=embargo_days,
                                scoring_metrics=['accuracy', 'precision', 'recall', 'f1']
                            )
                            
                            # Validate each ML model
                            for model_name in ['rf', 'gb', 'xgb']:
                                if model_name in self.advanced_scanner.predictor.models:
                                    model = self.advanced_scanner.predictor.models[model_name]
                                    
                                    try:
                                        results = validator.validate_model(
                                            model, X, y, groups
                                        )
                                        
                                        accuracy = results['summary']['test_scores']['accuracy']['mean']
                                        accuracy_std = results['summary']['test_scores']['accuracy']['std']
                                        
                                        print(f"    {model_name.upper()}: {accuracy:.4f} ± {accuracy_std:.4f}")
                                        
                                        # Store best result for each model
                                        if model_name not in best_results or accuracy > best_results[model_name]['accuracy']:
                                            best_results[model_name] = {
                                                'accuracy': accuracy,
                                                'accuracy_std': accuracy_std,
                                                'embargo_days': embargo_days,
                                                'full_results': results
                                            }
                                    
                                    except Exception as e:
                                        print(f"    {model_name.upper()}: Error - {e}")
                            
                            # Check for data leakage
                            leakage_report = validator.detect_data_leakage(X, y, groups)
                            if leakage_report['has_leakage']:
                                print(f"    [WARNING] Data leakage detected with {embargo_days} day embargo!")
                                validation_results['leakage_analysis'][embargo_days] = leakage_report
                            else:
                                print(f"    [OK] No data leakage with {embargo_days} day embargo")
                        
                        validation_results['ml_model_results'] = best_results
                        
                        # Generate recommendations
                        print(f"\n📋 VALIDATION RECOMMENDATIONS:")
                        print("-" * 50)
                        
                        for model_name, result in best_results.items():
                            accuracy = result['accuracy']
                            embargo = result['embargo_days']
                            
                            if accuracy > 0.55:
                                status = "[OK] GOOD"
                            elif accuracy > 0.52:
                                status = "[WARNING] MARGINAL"
                            else:
                                status = "[ERROR] POOR"
                            
                            recommendation = (
                                f"{model_name.upper()}: {status} "
                                f"(Accuracy: {accuracy:.4f}, Best embargo: {embargo} days)"
                            )
                            print(f"  {recommendation}")
                            validation_results['recommendations'].append(recommendation)
                        
                        # Overall recommendation
                        best_model = max(best_results.items(), key=lambda x: x[1]['accuracy'])
                        overall_rec = (
                            f"Best model: {best_model[0].upper()} with {best_model[1]['accuracy']:.4f} accuracy "
                            f"using {best_model[1]['embargo_days']}-day embargo"
                        )
                        print(f"\n🎯 {overall_rec}")
                        validation_results['recommendations'].insert(0, overall_rec)
                        
                else:
                    print("[ERROR] No valid data for ML model validation")
            
            else:
                print("[WARNING] ML models not available for validation")
            
            print("\n[OK] Model validation completed!")
            print("="*70)
            
            return validation_results
            
        except Exception as e:
            print(f"[ERROR] Error during model validation: {e}")
            return {'error': str(e)}


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrated Stock Prediction Engine')
    parser.add_argument('--gemini-api-key', type=str, help='Gemini API key')
    parser.add_argument('--symbols', nargs='+', help='Specific symbols to analyze')
    parser.add_argument('--top-n', type=int, default=15, help='Number of top results to display')
    parser.add_argument('--disable-backtesting', action='store_true', help='Disable backtesting')
    
    args = parser.parse_args()
    
    # Get API key
    gemini_api_key = args.gemini_api_key or os.getenv('GEMINI_API_KEY')
    
    # Override config if needed
    if args.disable_backtesting:
        IntegratedConfig.ENABLE_BACKTESTING = False
    
    # Initialize predictor
    predictor = IntegratedStockPredictor(gemini_api_key=gemini_api_key)
    
    # Determine symbols to analyze
    if args.symbols:
        symbols = args.symbols
    else:
        # Use default symbol list from AdvancedConfig
        symbols = AdvancedConfig.CUSTOM_STOCKS[:50]  # Top 50 for demo
    
    print(f"🎯 Analyzing {len(symbols)} symbols with integrated AI system...")
    
    # Run comprehensive analysis
    results = predictor.predict_comprehensive(symbols)
    
    # Display results
    predictor.display_comprehensive_results(results, top_n=args.top_n)
    
    print(f"\n[OK] Analysis complete! Check {IntegratedConfig.RESULTS_DIR} for detailed reports.")
    
    return results


if __name__ == "__main__":
    results = main()