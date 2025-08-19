"""
Unified Stock Prediction Engine
Integrates Technical Analysis with Gemini 2.5 Flash Pattern Recognition
Single execution point for comprehensive market intelligence
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# === IMPORTS ===
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import json
import asyncio
from typing import Dict, List, Tuple, Optional
import concurrent.futures
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Import existing components
try:
    from advanced_stock_predictor import AdvancedStockPredictor
    from gemini_hybrid_predictor import GeminiHybridPredictor, GeminiConfig
    from backtest_predictions import BacktestEngine
except ImportError as e:
    print(f"Warning: Could not import some modules: {e}")
    print("Please ensure all required files are in the same directory")

# === CONFIGURATION ===
class UnifiedConfig:
    """Configuration for the unified prediction system"""
    
    # Market Configuration
    TARGET_RETURN = 0.02  # 2% target return
    CONFIDENCE_THRESHOLD = 0.6  # High confidence threshold
    
    # Analysis Timeframes
    TIMEFRAMES = {
        'short': 5,    # 5 days
        'medium': 20,  # 20 days
        'long': 60     # 60 days
    }
    
    # Pattern Recognition
    PATTERN_ANALYSIS_SYMBOLS = 50  # Top N symbols for deep pattern analysis
    CORRELATION_THRESHOLD = 0.7    # Correlation threshold for pattern analysis
    
    # Output Configuration
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "unified")
    TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
    
    # Fusion Scoring Weights
    TECHNICAL_WEIGHT = 0.4    # Technical analysis weight
    ML_WEIGHT = 0.3           # Machine learning weight
    GEMINI_WEIGHT = 0.3       # Gemini insights weight
    
    # Risk Management
    MAX_POSITION_SIZE = 0.05  # 5% max position size
    STOP_LOSS = 0.08         # 8% stop loss
    TAKE_PROFIT = 0.15       # 15% take profit

# Create output directories
os.makedirs(UnifiedConfig.OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{UnifiedConfig.OUTPUT_DIR}/predictions", exist_ok=True)
os.makedirs(f"{UnifiedConfig.OUTPUT_DIR}/patterns", exist_ok=True)
os.makedirs(f"{UnifiedConfig.OUTPUT_DIR}/analysis", exist_ok=True)

class PatternAnalyzer:
    """Analyzes technical patterns using Gemini's intelligence"""
    
    def __init__(self, gemini_predictor: 'GeminiHybridPredictor'):
        self.gemini = gemini_predictor
        
    def create_pattern_prompt(self, symbol: str, technical_data: Dict, 
                            market_context: Dict) -> str:
        """Create intelligent prompt for pattern recognition"""
        
        prompt = f"""
        Analyze the technical patterns and market context for {symbol}:

        TECHNICAL INDICATORS:
        - RSI: {technical_data.get('rsi', 'N/A')}
        - MACD: {technical_data.get('macd', 'N/A')}
        - Bollinger Position: {technical_data.get('bb_position', 'N/A')}
        - ATR: {technical_data.get('atr', 'N/A')}
        - Volume Trend: {technical_data.get('volume_trend', 'N/A')}
        - Price vs MA20: {technical_data.get('price_vs_ma20', 'N/A')}%
        - Price vs MA50: {technical_data.get('price_vs_ma50', 'N/A')}%
        - Support Level: ${technical_data.get('support', 'N/A')}
        - Resistance Level: ${technical_data.get('resistance', 'N/A')}

        MARKET CONTEXT:
        - Current Price: ${technical_data.get('current_price', 'N/A')}
        - 5-day Change: {technical_data.get('change_5d', 'N/A')}%
        - Volume vs Average: {technical_data.get('volume_ratio', 'N/A')}x
        - Market Sector: {market_context.get('sector', 'Unknown')}
        - VIX Level: {market_context.get('vix', 'N/A')}

        ANALYSIS REQUIRED:
        1. Pattern Recognition: Identify key technical patterns forming
        2. Momentum Analysis: Assess current momentum and trend strength
        3. Support/Resistance: Evaluate key levels and breakout potential
        4. Risk Assessment: Identify potential risks and catalysts
        5. Timeframe Analysis: Short-term (5d), medium-term (20d) outlook
        
        Provide analysis in this JSON format:
        {
            "pattern_score": 0.0-1.0,
            "momentum_direction": "bullish/bearish/neutral",
            "breakout_probability": 0.0-1.0,
            "key_levels": {"support": 0.0, "resistance": 0.0},
            "risk_factors": ["factor1", "factor2"],
            "catalysts": ["catalyst1", "catalyst2"],
            "timeframe_outlook": {
                "short_term": "bullish/bearish/neutral",
                "medium_term": "bullish/bearish/neutral"
            },
            "confidence": 0.0-1.0,
            "reasoning": "Brief explanation of the analysis"
        }
        """
        
        return prompt
    
    async def analyze_patterns(self, symbols_data: Dict) -> Dict:
        """Analyze patterns for multiple symbols"""
        pattern_results = {}
        
        print("[ANALYSIS] Analyzing patterns with Gemini...")
        
        for symbol, data in tqdm(symbols_data.items(), desc="Pattern Analysis"):
            try:
                # Create market context
                market_context = {
                    'sector': data.get('sector', 'Unknown'),
                    'vix': data.get('vix', 20.0)  # Default VIX
                }
                
                # Generate pattern analysis prompt
                prompt = self.create_pattern_prompt(symbol, data, market_context)
                
                # Get Gemini analysis
                analysis = await self.gemini.analyze_with_retry(prompt)
                
                # Parse JSON response
                try:
                    pattern_data = json.loads(analysis)
                    pattern_results[symbol] = pattern_data
                except json.JSONDecodeError:
                    # Fallback parsing if JSON is malformed
                    pattern_results[symbol] = self._parse_fallback_analysis(analysis)
                    
            except Exception as e:
                print(f"Pattern analysis failed for {symbol}: {e}")
                pattern_results[symbol] = self._create_default_pattern()
                
        return pattern_results
    
    def _parse_fallback_analysis(self, analysis: str) -> Dict:
        """Fallback parsing when JSON parsing fails"""
        return {
            "pattern_score": 0.5,
            "momentum_direction": "neutral",
            "breakout_probability": 0.5,
            "key_levels": {"support": 0.0, "resistance": 0.0},
            "risk_factors": ["Analysis parsing error"],
            "catalysts": [],
            "timeframe_outlook": {
                "short_term": "neutral",
                "medium_term": "neutral"
            },
            "confidence": 0.3,
            "reasoning": "Fallback analysis due to parsing error"
        }
    
    def _create_default_pattern(self) -> Dict:
        """Create default pattern when analysis fails"""
        return {
            "pattern_score": 0.5,
            "momentum_direction": "neutral",
            "breakout_probability": 0.5,
            "key_levels": {"support": 0.0, "resistance": 0.0},
            "risk_factors": ["Analysis unavailable"],
            "catalysts": [],
            "timeframe_outlook": {
                "short_term": "neutral",
                "medium_term": "neutral"
            },
            "confidence": 0.2,
            "reasoning": "Default analysis - pattern recognition unavailable"
        }

class FusionScoring:
    """Combines technical, ML, and AI insights into unified scores"""
    
    def __init__(self, config: UnifiedConfig):
        self.config = config
        
    def calculate_fusion_score(self, technical_score: float, ml_probability: float, 
                             pattern_analysis: Dict) -> Dict:
        """Calculate unified fusion score"""
        
        # Extract Gemini insights
        pattern_score = pattern_analysis.get('pattern_score', 0.5)
        gemini_confidence = pattern_analysis.get('confidence', 0.5)
        breakout_prob = pattern_analysis.get('breakout_probability', 0.5)
        
        # Directional adjustment
        momentum_direction = pattern_analysis.get('momentum_direction', 'neutral')
        direction_multiplier = {
            'bullish': 1.0,
            'neutral': 0.8,
            'bearish': 0.6
        }.get(momentum_direction, 0.8)
        
        # Calculate weighted fusion score
        fusion_score = (
            technical_score * self.config.TECHNICAL_WEIGHT +
            ml_probability * self.config.ML_WEIGHT +
            (pattern_score * gemini_confidence) * self.config.GEMINI_WEIGHT
        ) * direction_multiplier
        
        # Calculate confidence level
        confidence_components = [
            technical_score,
            ml_probability,
            gemini_confidence
        ]
        overall_confidence = np.mean(confidence_components)
        
        # Risk-adjusted score
        risk_factors = len(pattern_analysis.get('risk_factors', []))
        risk_adjustment = max(0.8, 1.0 - (risk_factors * 0.05))
        
        final_score = fusion_score * risk_adjustment
        
        return {
            'fusion_score': final_score,
            'confidence': overall_confidence,
            'technical_component': technical_score * self.config.TECHNICAL_WEIGHT,
            'ml_component': ml_probability * self.config.ML_WEIGHT,
            'gemini_component': (pattern_score * gemini_confidence) * self.config.GEMINI_WEIGHT,
            'direction_multiplier': direction_multiplier,
            'risk_adjustment': risk_adjustment,
            'breakout_probability': breakout_prob
        }

class UnifiedPredictor:
    """Main unified prediction engine"""
    
    def __init__(self):
        self.config = UnifiedConfig()
        self.timestamp = datetime.now().strftime(self.config.TIMESTAMP_FORMAT)
        
        # Initialize components
        try:
            print("[ADVANCED] Initializing Unified Stock Prediction Engine...")
            self.technical_predictor = AdvancedStockPredictor()
            self.gemini_predictor = GeminiHybridPredictor()
            self.pattern_analyzer = PatternAnalyzer(self.gemini_predictor)
            self.fusion_scoring = FusionScoring(self.config)
            
            # Initialize backtest engine if available
            try:
                self.backtest_engine = BacktestEngine()
            except:
                self.backtest_engine = None
                print("[WARNING]  Backtest engine not available")
                
        except Exception as e:
            print(f"[ERROR] Error initializing components: {e}")
            raise
    
    async def run_unified_analysis(self) -> Dict:
        """Run complete unified analysis"""
        
        print("\n" + "="*80)
        print("🎯 UNIFIED STOCK PREDICTION ENGINE - COMPREHENSIVE ANALYSIS")
        print("="*80)
        
        results = {
            'timestamp': self.timestamp,
            'technical_predictions': {},
            'pattern_analysis': {},
            'fusion_scores': {},
            'recommendations': {},
            'market_summary': {}
        }
        
        try:
            # Step 1: Technical Analysis
            print("\n[CHART] Running Technical Analysis...")
            technical_results = await self._run_technical_analysis()
            results['technical_predictions'] = technical_results
            
            # Step 2: Pattern Recognition with Gemini
            print("\n🧠 Running Gemini Pattern Recognition...")
            pattern_results = await self._run_pattern_analysis(technical_results)
            results['pattern_analysis'] = pattern_results
            
            # Step 3: Fusion Scoring
            print("\n⚡ Calculating Fusion Scores...")
            fusion_results = await self._calculate_fusion_scores(
                technical_results, pattern_results
            )
            results['fusion_scores'] = fusion_results
            
            # Step 4: Generate Recommendations
            print("\n🎯 Generating Trading Recommendations...")
            recommendations = self._generate_recommendations(fusion_results)
            results['recommendations'] = recommendations
            
            # Step 5: Market Summary
            print("\n📈 Creating Market Summary...")
            market_summary = self._create_market_summary(results)
            results['market_summary'] = market_summary
            
            # Step 6: Save All Results
            print("\n💾 Saving Analysis Results...")
            self._save_all_results(results)
            
            # Step 7: Display Results
            print("\n🎉 Displaying Comprehensive Results...")
            self._display_results(results)
            
        except Exception as e:
            print(f"[ERROR] Error in unified analysis: {e}")
            raise
            
        return results
    
    async def _run_technical_analysis(self) -> Dict:
        """Run technical analysis using existing predictor"""
        try:
            # Use existing technical predictor
            if hasattr(self.technical_predictor, 'run_full_analysis'):
                return await self.technical_predictor.run_full_analysis()
            else:
                # Fallback: create basic technical analysis
                return self._create_basic_technical_analysis()
        except Exception as e:
            print(f"Technical analysis error: {e}")
            return {}
    
    def _create_basic_technical_analysis(self) -> Dict:
        """Create basic technical analysis as fallback"""
        # This would implement basic technical analysis
        # For now, return mock data structure
        return {
            'predictions': {},
            'market_conditions': {},
            'technical_scores': {}
        }
    
    async def _run_pattern_analysis(self, technical_results: Dict) -> Dict:
        """Run pattern analysis using Gemini"""
        try:
            # Extract top symbols for pattern analysis
            top_symbols = self._extract_top_symbols(
                technical_results, 
                self.config.PATTERN_ANALYSIS_SYMBOLS
            )
            
            # Run pattern analysis
            return await self.pattern_analyzer.analyze_patterns(top_symbols)
            
        except Exception as e:
            print(f"Pattern analysis error: {e}")
            return {}
    
    def _extract_top_symbols(self, technical_results: Dict, limit: int) -> Dict:
        """Extract top symbols from technical analysis"""
        # Extract symbols based on technical scores
        # This is a simplified version - would need to be adapted based on
        # the actual structure of technical_results
        
        symbols_data = {}
        predictions = technical_results.get('predictions', {})
        
        # Get top symbols (mock implementation)
        for i, symbol in enumerate(list(predictions.keys())[:limit]):
            symbols_data[symbol] = {
                'current_price': 100.0,  # Would get from actual data
                'rsi': 50.0,
                'macd': 0.0,
                'volume_trend': 'stable',
                # Add more technical indicators
            }
            
        return symbols_data
    
    async def _calculate_fusion_scores(self, technical_results: Dict, 
                                     pattern_results: Dict) -> Dict:
        """Calculate fusion scores combining all analyses"""
        fusion_results = {}
        
        technical_predictions = technical_results.get('predictions', {})
        
        for symbol in technical_predictions.keys():
            if symbol in pattern_results:
                # Get technical and ML scores
                tech_score = technical_predictions[symbol].get('technical_score', 0.5)
                ml_prob = technical_predictions[symbol].get('ml_probability', 0.5)
                
                # Get pattern analysis
                pattern_analysis = pattern_results[symbol]
                
                # Calculate fusion score
                fusion_data = self.fusion_scoring.calculate_fusion_score(
                    tech_score, ml_prob, pattern_analysis
                )
                
                fusion_results[symbol] = {
                    **fusion_data,
                    'symbol': symbol,
                    'pattern_analysis': pattern_analysis,
                    'technical_data': technical_predictions[symbol]
                }
        
        return fusion_results
    
    def _generate_recommendations(self, fusion_results: Dict) -> Dict:
        """Generate trading recommendations based on fusion scores"""
        recommendations = {
            'buy_signals': [],
            'sell_signals': [],
            'hold_signals': [],
            'high_confidence': [],
            'risk_warnings': []
        }
        
        # Sort by fusion score
        sorted_results = sorted(
            fusion_results.items(),
            key=lambda x: x[1]['fusion_score'],
            reverse=True
        )
        
        for symbol, data in sorted_results:
            fusion_score = data['fusion_score']
            confidence = data['confidence']
            pattern_analysis = data['pattern_analysis']
            
            # Generate recommendation
            if fusion_score > 0.7 and confidence > self.config.CONFIDENCE_THRESHOLD:
                recommendations['buy_signals'].append({
                    'symbol': symbol,
                    'score': fusion_score,
                    'confidence': confidence,
                    'reasoning': pattern_analysis.get('reasoning', ''),
                    'target_return': fusion_score * 0.15,  # Max 15% target
                    'stop_loss': self.config.STOP_LOSS,
                    'position_size': min(self.config.MAX_POSITION_SIZE, confidence * 0.1)
                })
            elif fusion_score < 0.3:
                recommendations['sell_signals'].append({
                    'symbol': symbol,
                    'score': fusion_score,
                    'confidence': confidence,
                    'reasoning': pattern_analysis.get('reasoning', '')
                })
            else:
                recommendations['hold_signals'].append({
                    'symbol': symbol,
                    'score': fusion_score,
                    'confidence': confidence
                })
            
            # High confidence recommendations
            if confidence > 0.8:
                recommendations['high_confidence'].append({
                    'symbol': symbol,
                    'score': fusion_score,
                    'confidence': confidence,
                    'action': 'buy' if fusion_score > 0.6 else 'sell' if fusion_score < 0.4 else 'hold'
                })
            
            # Risk warnings
            risk_factors = pattern_analysis.get('risk_factors', [])
            if len(risk_factors) > 2:
                recommendations['risk_warnings'].append({
                    'symbol': symbol,
                    'risk_factors': risk_factors,
                    'score': fusion_score
                })
        
        return recommendations
    
    def _create_market_summary(self, results: Dict) -> Dict:
        """Create comprehensive market summary"""
        fusion_scores = results.get('fusion_scores', {})
        recommendations = results.get('recommendations', {})
        
        # Calculate market metrics
        all_scores = [data['fusion_score'] for data in fusion_scores.values()]
        
        market_summary = {
            'total_symbols_analyzed': len(fusion_scores),
            'average_fusion_score': np.mean(all_scores) if all_scores else 0,
            'market_sentiment': self._calculate_market_sentiment(all_scores),
            'buy_signals_count': len(recommendations.get('buy_signals', [])),
            'sell_signals_count': len(recommendations.get('sell_signals', [])),
            'high_confidence_count': len(recommendations.get('high_confidence', [])),
            'risk_warnings_count': len(recommendations.get('risk_warnings', [])),
            'top_opportunities': recommendations.get('buy_signals', [])[:5],
            'analysis_timestamp': self.timestamp
        }
        
        return market_summary
    
    def _calculate_market_sentiment(self, scores: List[float]) -> str:
        """Calculate overall market sentiment"""
        if not scores:
            return "neutral"
        
        avg_score = np.mean(scores)
        if avg_score > 0.6:
            return "bullish"
        elif avg_score < 0.4:
            return "bearish"
        else:
            return "neutral"
    
    def _save_all_results(self, results: Dict):
        """Save all analysis results to files"""
        
        # Save fusion scores
        fusion_df = pd.DataFrame.from_dict(results['fusion_scores'], orient='index')
        if not fusion_df.empty:
            fusion_df.to_csv(f"{self.config.OUTPUT_DIR}/predictions/fusion_scores_{self.timestamp}.csv")
        
        # Save recommendations
        recommendations = results['recommendations']
        
        # Buy signals
        if recommendations.get('buy_signals'):
            buy_df = pd.DataFrame(recommendations['buy_signals'])
            buy_df.to_csv(f"{self.config.OUTPUT_DIR}/predictions/buy_signals_{self.timestamp}.csv", index=False)
        
        # High confidence
        if recommendations.get('high_confidence'):
            high_conf_df = pd.DataFrame(recommendations['high_confidence'])
            high_conf_df.to_csv(f"{self.config.OUTPUT_DIR}/predictions/high_confidence_{self.timestamp}.csv", index=False)
        
        # Pattern analysis
        if results.get('pattern_analysis'):
            pattern_df = pd.DataFrame.from_dict(results['pattern_analysis'], orient='index')
            pattern_df.to_csv(f"{self.config.OUTPUT_DIR}/patterns/pattern_analysis_{self.timestamp}.csv")
        
        # Market summary
        summary_df = pd.DataFrame([results['market_summary']])
        summary_df.to_csv(f"{self.config.OUTPUT_DIR}/analysis/market_summary_{self.timestamp}.csv", index=False)
        
        # Complete results as JSON
        with open(f"{self.config.OUTPUT_DIR}/analysis/complete_results_{self.timestamp}.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def _display_results(self, results: Dict):
        """Display comprehensive results"""
        
        print("\n" + "="*80)
        print("🎯 UNIFIED PREDICTION RESULTS")
        print("="*80)
        
        # Market Summary
        market_summary = results['market_summary']
        print(f"\n[CHART] MARKET SUMMARY:")
        print(f"   • Total Symbols Analyzed: {market_summary['total_symbols_analyzed']}")
        print(f"   • Average Fusion Score: {market_summary['average_fusion_score']:.3f}")
        print(f"   • Market Sentiment: {market_summary['market_sentiment'].upper()}")
        print(f"   • Buy Signals: {market_summary['buy_signals_count']}")
        print(f"   • High Confidence: {market_summary['high_confidence_count']}")
        print(f"   • Risk Warnings: {market_summary['risk_warnings_count']}")
        
        # Top Opportunities
        print(f"\n[ADVANCED] TOP OPPORTUNITIES:")
        buy_signals = results['recommendations'].get('buy_signals', [])[:5]
        for i, signal in enumerate(buy_signals, 1):
            print(f"   {i}. {signal['symbol']}")
            print(f"      Score: {signal['score']:.3f} | Confidence: {signal['confidence']:.3f}")
            print(f"      Target: {signal['target_return']:.1%} | Stop Loss: {signal['stop_loss']:.1%}")
            print(f"      Position Size: {signal['position_size']:.1%}")
            print()
        
        # High Confidence Predictions
        print(f"\n⭐ HIGH CONFIDENCE PREDICTIONS:")
        high_conf = results['recommendations'].get('high_confidence', [])
        for signal in high_conf:
            action_emoji = "🟢" if signal['action'] == 'buy' else "🔴" if signal['action'] == 'sell' else "🟡"
            print(f"   {action_emoji} {signal['symbol']}: {signal['action'].upper()} "
                  f"(Score: {signal['score']:.3f}, Confidence: {signal['confidence']:.3f})")
        
        # Risk Warnings
        risk_warnings = results['recommendations'].get('risk_warnings', [])
        if risk_warnings:
            print(f"\n[WARNING]  RISK WARNINGS:")
            for warning in risk_warnings[:5]:
                print(f"   • {warning['symbol']}: {', '.join(warning['risk_factors'])}")
        
        # File Locations
        print(f"\n💾 RESULTS SAVED TO:")
        print(f"   • Fusion Scores: {self.config.OUTPUT_DIR}/predictions/fusion_scores_{self.timestamp}.csv")
        print(f"   • Buy Signals: {self.config.OUTPUT_DIR}/predictions/buy_signals_{self.timestamp}.csv")
        print(f"   • Pattern Analysis: {self.config.OUTPUT_DIR}/patterns/pattern_analysis_{self.timestamp}.csv")
        print(f"   • Complete Results: {self.config.OUTPUT_DIR}/analysis/complete_results_{self.timestamp}.json")
        
        print("\n" + "="*80)

# === MAIN EXECUTION ===
async def main():
    """Main execution function"""
    try:
        # Initialize unified predictor
        predictor = UnifiedPredictor()
        
        # Run comprehensive analysis
        results = await predictor.run_unified_analysis()
        
        print("\n[OK] Unified analysis completed successfully!")
        return results
        
    except Exception as e:
        print(f"\n[ERROR] Error in unified analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Run the unified prediction system
    results = asyncio.run(main())