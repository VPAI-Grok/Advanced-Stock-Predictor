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
    print("✅ Advanced stock predictor imported successfully")
except ImportError as e:
    print(f"❌ Error importing advanced_stock_predictor: {e}")
    sys.exit(1)

try:
    from gemini_hybrid_predictor import (
        GeminiHybridPredictor, GeminiConfig, TokenTracker, NewsAPI, GEMINI_AVAILABLE
    )
    print("✅ Gemini hybrid predictor module imported successfully")
    if GEMINI_AVAILABLE:
        print("✅ Gemini 2.5 Flash API integration available")
    else:
        print("⚠️  Gemini 2.5 Flash API not available (missing google-generativeai package)")
except ImportError as e:
    print(f"❌ Error importing gemini_hybrid_predictor: {e}")
    sys.exit(1)

try:
    from backtest_predictions import (
        BacktestEngine, BacktestConfig
    )
    print("✅ Backtest engine imported successfully")
except ImportError as e:
    print(f"❌ Error importing backtest_predictions: {e}")
    sys.exit(1)

# === CONFIGURATION ===
@dataclass
class IntegratedConfig:
    """Configuration for the integrated prediction system"""
    # Fusion weights for different components
    ML_WEIGHT: float = 0.40          # ML ensemble weight
    TECHNICAL_WEIGHT: float = 0.30   # Technical indicator weight
    GEMINI_PATTERN_WEIGHT: float = 0.20  # Gemini pattern analysis weight
    GEMINI_CONTEXT_WEIGHT: float = 0.10  # Gemini market context weight
    
    # Thresholds
    FUSION_CONFIDENCE_THRESHOLD: float = 0.65  # Minimum confidence for recommendations
    HIGH_CONFIDENCE_THRESHOLD: float = 0.75    # High confidence level
    
    # Processing limits
    MAX_STOCKS_FOR_GEMINI: int = 25           # Limit Gemini analysis to top stocks
    PATTERN_ANALYSIS_BATCH_SIZE: int = 10     # Batch size for pattern analysis
    
    # Output settings
    SAVE_DETAILED_ANALYSIS: bool = True
    RESULTS_DIR: str = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "results")
    
    # Backtesting
    ENABLE_BACKTESTING: bool = True
    BACKTEST_PERIODS: List[int] = field(default_factory=lambda: [5, 10, 20])  # Days to backtest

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
                finally:
                    loop.close()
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
                             gemini_sentiment: Dict) -> Dict:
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
            
            # Weighted fusion calculation
            fusion_score = (
                self.config.ML_WEIGHT * ml_score +
                self.config.TECHNICAL_WEIGHT * tech_score +
                self.config.GEMINI_PATTERN_WEIGHT * pattern_score +
                self.config.GEMINI_CONTEXT_WEIGHT * sentiment_score
            )
            
            # Confidence calculation based on agreement between components
            confidence = self._calculate_confidence(ml_score, tech_score, pattern_score, sentiment_score)
            
            # Risk adjustment
            risk_factors = gemini_pattern.get('risk_factors', [])
            risk_adjustment = max(0.8, 1.0 - len(risk_factors) * 0.05)
            
            adjusted_fusion_score = fusion_score * risk_adjustment
            
            return {
                'fusion_score': adjusted_fusion_score,
                'confidence': confidence,
                'components': {
                    'ml_score': ml_score,
                    'technical_score': tech_score,
                    'pattern_score': pattern_score,
                    'sentiment_score': sentiment_score
                },
                'risk_adjustment': risk_adjustment,
                'risk_factors': risk_factors,
                'recommendation': self._get_recommendation(adjusted_fusion_score, confidence)
            }
            
        except Exception as e:
            logging.error(f"Error calculating fusion score: {e}")
            return {
                'fusion_score': 0.5,
                'confidence': 0.3,
                'components': {'ml_score': ml_probability, 'technical_score': 0.5, 'pattern_score': 0.5, 'sentiment_score': 0.5},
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
    
    def _calculate_confidence(self, ml_score: float, tech_score: float, 
                            pattern_score: float, sentiment_score: float) -> float:
        """Calculate confidence based on component agreement"""
        scores = [ml_score, tech_score, pattern_score, sentiment_score]
        
        # Agreement measure (inverse of standard deviation)
        std_dev = np.std(scores)
        agreement = max(0, 1 - std_dev * 2)  # Higher agreement = higher confidence
        
        # Boost confidence if all components agree on direction
        above_neutral = sum(1 for s in scores if s > 0.55)
        below_neutral = sum(1 for s in scores if s < 0.45)
        
        if above_neutral >= 3 or below_neutral >= 3:
            agreement += 0.2
        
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

class IntegratedStockPredictor:
    """Main integrated prediction system"""
    
    def __init__(self, gemini_api_key: Optional[str] = None):
        self.config = IntegratedConfig()
        
        # Initialize components
        print("🚀 Initializing Integrated Stock Prediction Engine...")
        
        # Advanced stock scanner with ML
        self.advanced_scanner = AdvancedStockScanner()
        
        # Gemini integration with enhanced debugging
        # Check environment variable explicitly
        env_key = os.getenv('GEMINI_API_KEY')
        final_key = gemini_api_key or env_key
        
        print(f"🔍 API Key Debug:")
        print(f"   Provided key: {'Yes' if gemini_api_key else 'No'}")
        print(f"   Environment key: {'Yes' if env_key else 'No'}")
        print(f"   Final key available: {'Yes' if final_key else 'No'}")
        
        if final_key:
            try:
                self.gemini_predictor = GeminiHybridPredictor(gemini_api_key=final_key)
                self.pattern_analyzer = GeminiPatternAnalyzer(self.gemini_predictor)
                print("✅ Gemini integration initialized successfully")
            except Exception as e:
                print(f"⚠️ Gemini initialization failed: {e}")
                print("   This is normal if no API key is set - continuing with ML analysis only")
                self.gemini_predictor = None
                self.pattern_analyzer = None
        else:
            print("⚠️ No Gemini API key provided")
            print("   Set GEMINI_API_KEY environment variable or pass gemini_api_key parameter")
            print("   Continuing with ML and Technical Analysis only...")
            self.gemini_predictor = None
            self.pattern_analyzer = None
        
        # Fusion engine
        self.fusion_engine = FusionIntelligenceEngine(self.config)
        
        # Backtesting (if enabled)
        if self.config.ENABLE_BACKTESTING:
            try:
                self.backtest_engine = BacktestEngine()
                print("✅ Backtesting engine initialized")
            except Exception as e:
                print(f"⚠️ Backtesting initialization failed: {e}")
                self.backtest_engine = None
        
        self.results_history = []
        
    def predict_comprehensive(self, symbols: List[str]) -> Dict:
        """Run comprehensive prediction analysis"""
        
        print(f"\n🔍 Starting comprehensive analysis for {len(symbols)} symbols...")
        start_time = time.time()
        
        # Step 1: Run advanced ML analysis
        print("\n📊 Running ML and Technical Analysis...")
        ml_results = self.advanced_scanner.scan_stocks(symbols)
        
        if not ml_results:
            print("❌ No ML results obtained")
            return {}
        
        # CRITICAL FIX: Standardize key names to prevent KeyError
        # Convert 'scores.ml_prediction' to top-level 'ml_probability'
        print("🔧 Standardizing result keys...")
        for result in ml_results:
            try:
                # Extract ML probability from scores and add to top level
                if 'scores' in result and 'ml_prediction' in result['scores']:
                    result['ml_probability'] = result['scores']['ml_prediction']
                else:
                    result['ml_probability'] = 0.5  # Default safe value
                    
                # Ensure all critical keys exist with safe defaults
                if 'symbol' not in result:
                    result['symbol'] = 'UNKNOWN'
                if 'current_price' not in result:
                    result['current_price'] = 0.0
                    
            except Exception as e:
                print(f"⚠️ Error standardizing keys for result: {e}")
                # Add safe defaults
                result['ml_probability'] = 0.5
                result['symbol'] = result.get('symbol', 'UNKNOWN')
                result['current_price'] = result.get('current_price', 0.0)
        
        # Step 2: Enhanced Gemini pattern analysis
        enhanced_results = []
        
        if self.pattern_analyzer and len(ml_results) > 0:
            print(f"\n🧠 Running Gemini Pattern Analysis for top {min(len(ml_results), self.config.MAX_STOCKS_FOR_GEMINI)} stocks...")
            
            # Get top stocks for Gemini analysis
            top_stocks = ml_results[:self.config.MAX_STOCKS_FOR_GEMINI]
            
            # Get sentiment analysis
            symbols_for_sentiment = [result['symbol'] for result in top_stocks]
            sentiment_results = self.gemini_predictor.analyze_news_batch(symbols_for_sentiment)
            
            # Process each stock
            for result in top_stocks:
                symbol = result['symbol']
                
                try:
                    # Get technical indicators for pattern analysis  
                    if hasattr(self.advanced_scanner, 'fetcher'):
                        stock_data = self.advanced_scanner.fetcher.fetch_data(symbol)
                        if stock_data is not None:
                            indicators = TechnicalIndicators.calculate_all_indicators(stock_data)
                            
                            # Gemini pattern analysis
                            pattern_analysis = self.pattern_analyzer.analyze_technical_patterns(
                                {'symbol': symbol}, indicators
                            )
                            
                            # Get sentiment
                            sentiment = sentiment_results.get(symbol, {})
                            
                            # Calculate fusion score with comprehensive error handling
                            try:
                                fusion_result = self.fusion_engine.calculate_fusion_score(
                                    ml_probability=result.get('ml_probability', 0.5),
                                    technical_signals=pattern_analysis,
                                    gemini_pattern=pattern_analysis,
                                    gemini_sentiment=sentiment
                                )
                            except Exception as fusion_error:
                                print(f"⚠️ Error calculating fusion score for {symbol}: {fusion_error}")
                                # Create safe fallback fusion result
                                fusion_result = {
                                    'fusion_score': result.get('ml_probability', 0.5),
                                    'confidence': 0.3,
                                    'components': {
                                        'ml_score': result.get('ml_probability', 0.5),
                                        'technical_score': 0.5,
                                        'pattern_score': 0.5,
                                        'sentiment_score': 0.5
                                    },
                                    'risk_adjustment': 1.0,
                                    'risk_factors': ['fusion_calculation_error'],
                                    'recommendation': 'HOLD'
                                }
                            
                            # Enhance result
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
                    # Add original result without enhancement
                    enhanced_results.append(result)
        else:
            # No Gemini analysis - use original results
            enhanced_results = ml_results
            
        # Step 3: Sort by fusion score or ML probability with error handling
        if enhanced_results:
            try:
                if 'final_score' in enhanced_results[0]:
                    enhanced_results.sort(key=lambda x: x.get('final_score', 0), reverse=True)
                else:
                    enhanced_results.sort(key=lambda x: x.get('ml_probability', 0), reverse=True)
            except Exception as sort_error:
                print(f"⚠️ Error sorting results: {sort_error}")
                print("Using fallback sorting by symbol name...")
                enhanced_results.sort(key=lambda x: x.get('symbol', 'ZZZ'))
        
        # Step 4: Backtesting (if enabled)
        backtest_results = {}
        if self.backtest_engine and enhanced_results:
            print(f"\n📈 Running backtesting analysis...")
            try:
                # Create predictions DataFrame for backtesting
                predictions_data = []
                for result in enhanced_results[:10]:  # Top 10 only
                    predictions_data.append({
                        'Symbol': result['symbol'],
                        'ML_Probability': result.get('ml_probability', 0.5),
                        'Prediction_Price': result.get('current_price', 0),
                        'prediction_date': datetime.now().strftime('%Y-%m-%d')
                    })
                
                if predictions_data:
                    predictions_df = pd.DataFrame(predictions_data)
                    backtest_results = self.backtest_engine.backtest_predictions(predictions_df)
                    # Convert to dict format for consistency
                    if isinstance(backtest_results, pd.DataFrame):
                        backtest_results = backtest_results.to_dict('records')
            except Exception as e:
                print(f"⚠️ Backtesting failed: {e}")
                backtest_results = {}
        
        # Compile final results
        final_results = {
            'timestamp': datetime.now().isoformat(),
            'analysis_duration': time.time() - start_time,
            'total_symbols_analyzed': len(symbols),
            'ml_results_count': len(ml_results),
            'enhanced_results_count': len(enhanced_results),
            'enhanced_predictions': enhanced_results,
            'backtest_results': backtest_results,
            'market_context': getattr(self.advanced_scanner, 'market_context', {}),
            'gemini_enabled': self.pattern_analyzer is not None
        }
        
        # Save results
        if self.config.SAVE_DETAILED_ANALYSIS:
            self._save_results(final_results)
        
        self.results_history.append(final_results)
        
        return final_results
    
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
            print("❌ No results to display")
            return
        
        enhanced_predictions = results['enhanced_predictions']
        
        print(f"\n{'='*100}")
        print("🚀 INTEGRATED STOCK PREDICTION RESULTS")
        print(f"Analysis completed in {results['analysis_duration']:.1f} seconds")
        print(f"Symbols analyzed: {results['total_symbols_analyzed']}")
        print(f"Gemini AI: {'✅ Enabled' if results['gemini_enabled'] else '❌ Disabled'}")
        print(f"{'='*100}")
        
        # Display market context if available
        if 'market_context' in results and results['market_context']:
            self._display_market_context(results['market_context'])
        
        # Display top predictions
        print(f"\n📊 TOP {min(top_n, len(enhanced_predictions))} PREDICTIONS:")
        print(f"{'='*100}")
        
        headers = ["Rank", "Symbol", "ML Prob", "Fusion Score", "Confidence", "Recommendation", "Pattern", "Sentiment"]
        print(f"{headers[0]:<4} {headers[1]:<8} {headers[2]:<8} {headers[3]:<12} {headers[4]:<10} {headers[5]:<14} {headers[6]:<15} {headers[7]:<10}")
        print("-" * 100)
        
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
                
                # Sentiment with safe access
                sentiment_data = pred.get('gemini_sentiment', {})
                sentiment = sentiment_data.get('trade_signal', 'neutral')[:9] if isinstance(sentiment_data, dict) else 'neutral'
                
                print(f"{i:<4} {symbol:<8} {ml_prob:.3f}    {fusion_score:.3f}       {confidence:.3f}      {recommendation:<14} {pattern:<15} {sentiment:<10}")
                
            except Exception as display_error:
                print(f"{i:<4} ERROR    Error displaying result {i}: {display_error}")
                continue
        
        # Display detailed analysis for top 5
        print(f"\n🔍 DETAILED ANALYSIS - TOP 5:")
        print(f"{'='*100}")
        
        for i, pred in enumerate(enhanced_predictions[:5], 1):
            self._display_detailed_prediction(pred, i)
        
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
    
    print(f"\n✅ Analysis complete! Check {IntegratedConfig.RESULTS_DIR} for detailed reports.")
    
    return results


if __name__ == "__main__":
    results = main()