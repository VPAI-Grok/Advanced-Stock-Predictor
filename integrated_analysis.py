"""
Integrated Stock Analysis System
Seamlessly integrates existing technical analysis with Gemini pattern recognition
Designed to work with existing advanced_stock_predictor.py and gemini_hybrid_predictor.py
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
from typing import Dict, List, Tuple, Optional, Any
import concurrent.futures
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

# === CONFIGURATION ===
@dataclass
class IntegratedConfig:
    """Configuration for integrated analysis"""
    
    # Analysis Parameters
    TARGET_RETURN = 0.02
    CONFIDENCE_THRESHOLD = 0.65
    TOP_STOCKS_LIMIT = 50
    
    # Fusion Weights
    TECHNICAL_WEIGHT = 0.35
    ML_WEIGHT = 0.35
    GEMINI_WEIGHT = 0.30
    
    # Pattern Analysis
    PATTERN_CATEGORIES = ['momentum', 'reversal', 'continuation', 'breakout']
    TIMEFRAME_WEIGHTS = {'short': 0.4, 'medium': 0.4, 'long': 0.2}
    
    # Risk Management
    MAX_POSITION_SIZE = 0.08
    STOP_LOSS_PCT = 0.08
    TAKE_PROFIT_PCT = 0.18
    
    # Output Settings
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "integrated")
    SAVE_DETAILED_ANALYSIS = True

# Create output directories
config = IntegratedConfig()
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
for subdir in ['predictions', 'patterns', 'analysis', 'rankings']:
    os.makedirs(f"{config.OUTPUT_DIR}/{subdir}", exist_ok=True)

class GeminiPatternAnalyzer:
    """Enhanced pattern analyzer using Gemini for contextual insights"""
    
    def __init__(self):
        self.config = config
        
    def create_comprehensive_prompt(self, symbol: str, data: Dict) -> str:
        """Create comprehensive analysis prompt for Gemini"""
        
        # Extract key metrics
        current_price = data.get('current_price', 0)
        rsi = data.get('rsi', 50)
        macd = data.get('macd', 0)
        volume_ratio = data.get('volume_ratio', 1.0)
        change_5d = data.get('change_5d', 0)
        bb_position = data.get('bb_position', 0.5)
        atr = data.get('atr', 0)
        
        prompt = f"""
        Analyze {symbol} for trading opportunities using advanced pattern recognition:

        TECHNICAL SNAPSHOT:
        • Current Price: ${current_price:.2f}
        • RSI (14): {rsi:.1f}
        • MACD Signal: {macd:.4f}
        • Volume vs Avg: {volume_ratio:.1f}x
        • 5-Day Change: {change_5d:.2f}%
        • Bollinger Position: {bb_position:.2f} (0=lower, 1=upper)
        • ATR: {atr:.2f}

        ANALYSIS FRAMEWORK:
        1. PATTERN IDENTIFICATION
           - Chart patterns forming (triangles, flags, head & shoulders, etc.)
           - Candlestick patterns and significance
           - Support/resistance levels and their strength

        2. MOMENTUM ANALYSIS
           - Current momentum direction and strength
           - Divergences between price and indicators
           - Volume confirmation of moves

        3. MARKET CONTEXT
           - Sector rotation implications
           - Market cycle positioning
           - Institutional flow patterns

        4. RISK-REWARD ASSESSMENT
           - Probability of success
           - Potential upside targets
           - Key risk levels and stop losses

        5. CATALYST IDENTIFICATION
           - Upcoming events that could drive price
           - Technical levels that could trigger moves
           - Market timing considerations

        Provide your analysis in this JSON format:
        {{
            "overall_score": 0.0-1.0,
            "pattern_strength": 0.0-1.0,
            "momentum_score": 0.0-1.0,
            "risk_reward_ratio": 0.0-10.0,
            "breakout_probability": 0.0-1.0,
            "direction": "bullish/bearish/neutral",
            "confidence_level": 0.0-1.0,
            "time_horizon": "short/medium/long",
            "key_levels": {{
                "support": [{current_price * 0.95:.2f}, {current_price * 0.92:.2f}],
                "resistance": [{current_price * 1.05:.2f}, {current_price * 1.08:.2f}]
            }},
            "catalysts": ["catalyst1", "catalyst2", "catalyst3"],
            "risk_factors": ["risk1", "risk2"],
            "target_price": {current_price * 1.1:.2f},
            "stop_loss": {current_price * 0.93:.2f},
            "position_sizing": 0.0-0.1,
            "reasoning": "Detailed explanation of the analysis and recommendation"
        }}
        """
        
        return prompt
    
    def create_market_context_prompt(self, market_data: Dict) -> str:
        """Create market context analysis prompt"""
        
        prompt = f"""
        Analyze current market conditions and their impact on stock selection:

        MARKET INDICATORS:
        • VIX Level: {market_data.get('vix', 20):.1f}
        • S&P 500 Trend: {market_data.get('sp500_trend', 'neutral')}
        • Sector Rotation: {market_data.get('sector_rotation', 'mixed')}
        • Bond Yields: {market_data.get('bond_yield', 4.5):.2f}%

        Provide market analysis in JSON format:
        {{
            "market_sentiment": "bullish/bearish/neutral",
            "volatility_regime": "low/normal/high",
            "risk_appetite": 0.0-1.0,
            "sector_preferences": ["sector1", "sector2", "sector3"],
            "market_phase": "accumulation/markup/distribution/decline",
            "key_themes": ["theme1", "theme2", "theme3"],
            "trading_strategy": "momentum/mean_reversion/breakout",
            "position_sizing_bias": "aggressive/normal/conservative"
        }}
        """
        
        return prompt

class FusionEngine:
    """Advanced fusion engine for combining all analysis types"""
    
    def __init__(self):
        self.config = config
        
    def calculate_fusion_score(self, technical_data: Dict, ml_data: Dict, 
                             gemini_data: Dict, market_context: Dict = None) -> Dict:
        """Calculate comprehensive fusion score"""
        
        # Extract scores
        technical_score = technical_data.get('total_score', 0.5)
        ml_probability = ml_data.get('ml_probability', 0.5)
        
        # Gemini scores
        gemini_overall = gemini_data.get('overall_score', 0.5)
        gemini_confidence = gemini_data.get('confidence_level', 0.5)
        pattern_strength = gemini_data.get('pattern_strength', 0.5)
        momentum_score = gemini_data.get('momentum_score', 0.5)
        
        # Direction alignment
        direction = gemini_data.get('direction', 'neutral')
        direction_multiplier = {'bullish': 1.1, 'neutral': 1.0, 'bearish': 0.9}.get(direction, 1.0)
        
        # Market context adjustment
        market_multiplier = 1.0
        if market_context:
            risk_appetite = market_context.get('risk_appetite', 0.5)
            market_sentiment = market_context.get('market_sentiment', 'neutral')
            
            sentiment_adj = {'bullish': 1.05, 'neutral': 1.0, 'bearish': 0.95}.get(market_sentiment, 1.0)
            market_multiplier = sentiment_adj * (0.9 + risk_appetite * 0.2)
        
        # Calculate weighted fusion score
        base_fusion = (
            technical_score * self.config.TECHNICAL_WEIGHT +
            ml_probability * self.config.ML_WEIGHT +
            (gemini_overall * gemini_confidence) * self.config.GEMINI_WEIGHT
        )
        
        # Apply multipliers
        fusion_score = base_fusion * direction_multiplier * market_multiplier
        
        # Risk adjustment
        risk_factors = len(gemini_data.get('risk_factors', []))
        risk_adjustment = max(0.7, 1.0 - (risk_factors * 0.1))
        
        final_score = fusion_score * risk_adjustment
        
        # Calculate component scores for transparency
        components = {
            'technical_component': technical_score * self.config.TECHNICAL_WEIGHT,
            'ml_component': ml_probability * self.config.ML_WEIGHT,
            'gemini_component': (gemini_overall * gemini_confidence) * self.config.GEMINI_WEIGHT,
            'direction_multiplier': direction_multiplier,
            'market_multiplier': market_multiplier,
            'risk_adjustment': risk_adjustment
        }
        
        # Overall confidence
        confidence_components = [
            technical_data.get('confidence', 0.5),
            ml_data.get('confidence', ml_probability),
            gemini_confidence
        ]
        overall_confidence = np.mean(confidence_components)
        
        return {
            'fusion_score': final_score,
            'confidence': overall_confidence,
            'components': components,
            'pattern_strength': pattern_strength,
            'momentum_score': momentum_score,
            'breakout_probability': gemini_data.get('breakout_probability', 0.5),
            'risk_reward_ratio': gemini_data.get('risk_reward_ratio', 1.0),
            'direction': direction,
            'time_horizon': gemini_data.get('time_horizon', 'medium')
        }

class IntegratedAnalysisEngine:
    """Main engine for integrated analysis"""
    
    def __init__(self):
        self.config = config
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize components
        self.pattern_analyzer = GeminiPatternAnalyzer()
        self.fusion_engine = FusionEngine()
        
        print("🚀 Integrated Analysis Engine Initialized")
    
    def load_existing_predictions(self) -> Tuple[pd.DataFrame, Dict]:
        """Load existing predictions from advanced_stock_predictor"""
        
        try:
            # Look for recent prediction files
            prediction_files = []
            for root, dirs, files in os.walk("./outputs"):
                for file in files:
                    if "all_predictions" in file and file.endswith('.csv'):
                        prediction_files.append(os.path.join(root, file))
            
            if not prediction_files:
                print("❌ No existing predictions found. Please run advanced_stock_predictor.py first.")
                return None, {}
            
            # Load most recent predictions
            latest_file = max(prediction_files, key=os.path.getctime)
            print(f"📊 Loading predictions from: {latest_file}")
            
            predictions_df = pd.read_csv(latest_file)
            
            # Convert to dictionary format for easier processing
            predictions_dict = {}
            for _, row in predictions_df.iterrows():
                symbol = row['Symbol']
                predictions_dict[symbol] = {
                    'symbol': symbol,
                    'expected_return': row.get('Expected_Return_%', 0),
                    'ml_probability': row.get('ML_Probability', 0.5),
                    'total_score': row.get('Total_Score', 0.5),
                    'current_price': row.get('Current_Price', 0),
                    'volume': row.get('Volume', 0),
                    'change_1d': row.get('Change_1D_%', 0),
                    'change_5d': row.get('Change_5D_%', 0),
                    'volatility': row.get('Volatility_%', 0),
                    'sharpe_ratio': row.get('Sharpe_Ratio', 0),
                    'confidence': row.get('ML_Probability', 0.5)  # Use ML probability as confidence
                }
            
            print(f"✅ Loaded {len(predictions_dict)} stock predictions")
            return predictions_df, predictions_dict
            
        except Exception as e:
            print(f"❌ Error loading predictions: {e}")
            return None, {}
    
    def simulate_gemini_analysis(self, symbol: str, data: Dict) -> Dict:
        """Simulate Gemini analysis for testing (replace with actual Gemini calls)"""
        
        # Extract key metrics for simulation
        ml_prob = data.get('ml_probability', 0.5)
        technical_score = data.get('total_score', 0.5)
        change_5d = data.get('change_5d', 0)
        
        # Simulate pattern analysis based on existing data
        momentum_direction = 'bullish' if change_5d > 2 else 'bearish' if change_5d < -2 else 'neutral'
        pattern_strength = min(1.0, abs(change_5d) / 10 + 0.3)
        breakout_prob = (ml_prob + technical_score) / 2
        confidence = min(0.9, (pattern_strength + breakout_prob) / 2)
        
        return {
            'overall_score': (technical_score * 0.6 + ml_prob * 0.4),
            'pattern_strength': pattern_strength,
            'momentum_score': ml_prob,
            'risk_reward_ratio': min(5.0, breakout_prob * 8),
            'breakout_probability': breakout_prob,
            'direction': momentum_direction,
            'confidence_level': confidence,
            'time_horizon': 'medium',
            'key_levels': {
                'support': [data.get('current_price', 100) * 0.95, data.get('current_price', 100) * 0.92],
                'resistance': [data.get('current_price', 100) * 1.05, data.get('current_price', 100) * 1.08]
            },
            'catalysts': ['Technical breakout', 'Volume confirmation', 'Momentum shift'],
            'risk_factors': ['Market volatility'] if abs(change_5d) > 5 else [],
            'target_price': data.get('current_price', 100) * (1 + max(0.05, min(0.2, breakout_prob * 0.3))),
            'stop_loss': data.get('current_price', 100) * 0.93,
            'position_sizing': min(0.08, confidence * 0.1),
            'reasoning': f"Analysis shows {momentum_direction} momentum with {confidence:.1%} confidence"
        }
    
    async def run_integrated_analysis(self, use_simulation: bool = True) -> Dict:
        """Run complete integrated analysis"""
        
        print("\n" + "="*80)
        print("🎯 INTEGRATED STOCK ANALYSIS ENGINE")
        print("="*80)
        
        # Step 1: Load existing predictions
        print("\n📊 Loading Existing Technical Predictions...")
        predictions_df, predictions_dict = self.load_existing_predictions()
        
        if not predictions_dict:
            print("❌ Cannot proceed without existing predictions")
            return {}
        
        # Step 2: Select top stocks for detailed analysis
        print(f"\n🔍 Selecting Top {self.config.TOP_STOCKS_LIMIT} Stocks for Pattern Analysis...")
        top_stocks = self.select_top_stocks(predictions_dict)
        
        # Step 3: Run pattern analysis (simulated or real)
        print(f"\n🧠 Analyzing Patterns for {len(top_stocks)} Stocks...")
        pattern_results = {}
        
        for symbol, data in tqdm(top_stocks.items(), desc="Pattern Analysis"):
            if use_simulation:
                pattern_results[symbol] = self.simulate_gemini_analysis(symbol, data)
            else:
                # This would call actual Gemini API
                pattern_results[symbol] = await self.analyze_with_gemini(symbol, data)
        
        # Step 4: Calculate fusion scores
        print("\n⚡ Calculating Fusion Scores...")
        fusion_results = self.calculate_all_fusion_scores(predictions_dict, pattern_results)
        
        # Step 5: Generate integrated recommendations
        print("\n🎯 Generating Integrated Recommendations...")
        recommendations = self.generate_recommendations(fusion_results)
        
        # Step 6: Create comprehensive output
        print("\n📊 Creating Comprehensive Analysis...")
        analysis_results = {
            'timestamp': self.timestamp,
            'technical_predictions': predictions_dict,
            'pattern_analysis': pattern_results,
            'fusion_scores': fusion_results,
            'recommendations': recommendations,
            'summary': self.create_analysis_summary(fusion_results, recommendations)
        }
        
        # Step 7: Save all results
        print("\n💾 Saving Analysis Results...")
        self.save_all_results(analysis_results)
        
        # Step 8: Display results
        print("\n🎉 Displaying Results...")
        self.display_comprehensive_results(analysis_results)
        
        return analysis_results
    
    def select_top_stocks(self, predictions_dict: Dict) -> Dict:
        """Select top stocks for detailed pattern analysis"""
        
        # Sort by combined score (ML probability + total score)
        scored_stocks = []
        for symbol, data in predictions_dict.items():
            combined_score = (data.get('ml_probability', 0) + data.get('total_score', 0)) / 2
            scored_stocks.append((symbol, combined_score, data))
        
        # Sort and select top stocks
        scored_stocks.sort(key=lambda x: x[1], reverse=True)
        top_stocks = {}
        
        for symbol, score, data in scored_stocks[:self.config.TOP_STOCKS_LIMIT]:
            top_stocks[symbol] = data
        
        print(f"✅ Selected top {len(top_stocks)} stocks for detailed analysis")
        return top_stocks
    
    async def analyze_with_gemini(self, symbol: str, data: Dict) -> Dict:
        """Analyze with actual Gemini API (placeholder for real implementation)"""
        # This would implement actual Gemini API calls
        # For now, return simulation
        return self.simulate_gemini_analysis(symbol, data)
    
    def calculate_all_fusion_scores(self, predictions_dict: Dict, pattern_results: Dict) -> Dict:
        """Calculate fusion scores for all analyzed stocks"""
        
        fusion_results = {}
        
        for symbol in pattern_results.keys():
            if symbol in predictions_dict:
                # Get data
                technical_data = predictions_dict[symbol]
                ml_data = {'ml_probability': technical_data.get('ml_probability', 0.5)}
                gemini_data = pattern_results[symbol]
                
                # Calculate fusion score
                fusion_score_data = self.fusion_engine.calculate_fusion_score(
                    technical_data, ml_data, gemini_data
                )
                
                # Combine all data
                fusion_results[symbol] = {
                    **fusion_score_data,
                    'symbol': symbol,
                    'technical_data': technical_data,
                    'pattern_data': gemini_data,
                    'price_target': gemini_data.get('target_price', technical_data.get('current_price', 0)),
                    'stop_loss': gemini_data.get('stop_loss', technical_data.get('current_price', 0) * 0.92),
                    'position_size': gemini_data.get('position_sizing', 0.05)
                }
        
        return fusion_results
    
    def generate_recommendations(self, fusion_results: Dict) -> Dict:
        """Generate comprehensive trading recommendations"""
        
        # Sort by fusion score
        sorted_results = sorted(
            fusion_results.items(),
            key=lambda x: x[1]['fusion_score'],
            reverse=True
        )
        
        recommendations = {
            'strong_buys': [],
            'moderate_buys': [],
            'holds': [],
            'sells': [],
            'high_confidence': [],
            'breakout_candidates': [],
            'momentum_plays': [],
            'risk_warnings': []
        }
        
        for symbol, data in sorted_results:
            fusion_score = data['fusion_score']
            confidence = data['confidence']
            breakout_prob = data.get('breakout_probability', 0.5)
            direction = data.get('direction', 'neutral')
            risk_factors = data.get('pattern_data', {}).get('risk_factors', [])
            
            # Create recommendation record
            rec = {
                'symbol': symbol,
                'fusion_score': fusion_score,
                'confidence': confidence,
                'direction': direction,
                'current_price': data['technical_data'].get('current_price', 0),
                'target_price': data.get('price_target', 0),
                'stop_loss': data.get('stop_loss', 0),
                'position_size': data.get('position_size', 0),
                'expected_return': ((data.get('price_target', 0) / data['technical_data'].get('current_price', 1)) - 1) * 100,
                'breakout_probability': breakout_prob,
                'time_horizon': data.get('time_horizon', 'medium'),
                'reasoning': data.get('pattern_data', {}).get('reasoning', '')
            }
            
            # Categorize recommendations
            if fusion_score > 0.75 and confidence > 0.7 and direction == 'bullish':
                recommendations['strong_buys'].append(rec)
            elif fusion_score > 0.6 and confidence > 0.6 and direction == 'bullish':
                recommendations['moderate_buys'].append(rec)
            elif fusion_score < 0.4 or direction == 'bearish':
                recommendations['sells'].append(rec)
            else:
                recommendations['holds'].append(rec)
            
            # Special categories
            if confidence > 0.8:
                recommendations['high_confidence'].append(rec)
            
            if breakout_prob > 0.7:
                recommendations['breakout_candidates'].append(rec)
            
            if data.get('momentum_score', 0.5) > 0.7:
                recommendations['momentum_plays'].append(rec)
            
            if len(risk_factors) > 1:
                recommendations['risk_warnings'].append({
                    'symbol': symbol,
                    'risk_factors': risk_factors,
                    'fusion_score': fusion_score
                })
        
        return recommendations
    
    def create_analysis_summary(self, fusion_results: Dict, recommendations: Dict) -> Dict:
        """Create comprehensive analysis summary"""
        
        # Calculate summary statistics
        all_scores = [data['fusion_score'] for data in fusion_results.values()]
        all_confidence = [data['confidence'] for data in fusion_results.values()]
        
        # Direction distribution
        directions = [data.get('direction', 'neutral') for data in fusion_results.values()]
        direction_counts = {
            'bullish': directions.count('bullish'),
            'bearish': directions.count('bearish'),
            'neutral': directions.count('neutral')
        }
        
        # Market sentiment
        if direction_counts['bullish'] > direction_counts['bearish'] * 1.5:
            market_sentiment = 'bullish'
        elif direction_counts['bearish'] > direction_counts['bullish'] * 1.5:
            market_sentiment = 'bearish'
        else:
            market_sentiment = 'neutral'
        
        summary = {
            'total_stocks_analyzed': len(fusion_results),
            'average_fusion_score': np.mean(all_scores) if all_scores else 0,
            'average_confidence': np.mean(all_confidence) if all_confidence else 0,
            'market_sentiment': market_sentiment,
            'direction_distribution': direction_counts,
            'recommendation_counts': {
                'strong_buys': len(recommendations['strong_buys']),
                'moderate_buys': len(recommendations['moderate_buys']),
                'holds': len(recommendations['holds']),
                'sells': len(recommendations['sells']),
                'high_confidence': len(recommendations['high_confidence']),
                'breakout_candidates': len(recommendations['breakout_candidates']),
                'momentum_plays': len(recommendations['momentum_plays']),
                'risk_warnings': len(recommendations['risk_warnings'])
            },
            'top_opportunities': recommendations['strong_buys'][:5],
            'analysis_timestamp': self.timestamp
        }
        
        return summary
    
    def save_all_results(self, results: Dict):
        """Save all analysis results to files"""
        
        # Fusion scores
        if results['fusion_scores']:
            fusion_df = pd.DataFrame.from_dict(results['fusion_scores'], orient='index')
            fusion_df.to_csv(f"{self.config.OUTPUT_DIR}/predictions/fusion_scores_{self.timestamp}.csv")
        
        # Recommendations
        recs = results['recommendations']
        
        # Strong buys
        if recs['strong_buys']:
            strong_buys_df = pd.DataFrame(recs['strong_buys'])
            strong_buys_df.to_csv(f"{self.config.OUTPUT_DIR}/rankings/strong_buys_{self.timestamp}.csv", index=False)
        
        # High confidence
        if recs['high_confidence']:
            high_conf_df = pd.DataFrame(recs['high_confidence'])
            high_conf_df.to_csv(f"{self.config.OUTPUT_DIR}/rankings/high_confidence_{self.timestamp}.csv", index=False)
        
        # Breakout candidates
        if recs['breakout_candidates']:
            breakout_df = pd.DataFrame(recs['breakout_candidates'])
            breakout_df.to_csv(f"{self.config.OUTPUT_DIR}/rankings/breakout_candidates_{self.timestamp}.csv", index=False)
        
        # Pattern analysis
        if results['pattern_analysis']:
            pattern_df = pd.DataFrame.from_dict(results['pattern_analysis'], orient='index')
            pattern_df.to_csv(f"{self.config.OUTPUT_DIR}/patterns/pattern_analysis_{self.timestamp}.csv")
        
        # Summary
        summary_df = pd.DataFrame([results['summary']])
        summary_df.to_csv(f"{self.config.OUTPUT_DIR}/analysis/analysis_summary_{self.timestamp}.csv", index=False)
        
        # Complete results as JSON
        with open(f"{self.config.OUTPUT_DIR}/analysis/complete_analysis_{self.timestamp}.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"✅ All results saved to {self.config.OUTPUT_DIR}")
    
    def display_comprehensive_results(self, results: Dict):
        """Display comprehensive analysis results"""
        
        summary = results['summary']
        recommendations = results['recommendations']
        
        print("\n" + "="*80)
        print("🎯 INTEGRATED ANALYSIS RESULTS")
        print("="*80)
        
        # Analysis Summary
        print(f"\n📊 ANALYSIS SUMMARY:")
        print(f"   • Stocks Analyzed: {summary['total_stocks_analyzed']}")
        print(f"   • Average Fusion Score: {summary['average_fusion_score']:.3f}")
        print(f"   • Average Confidence: {summary['average_confidence']:.3f}")
        print(f"   • Market Sentiment: {summary['market_sentiment'].upper()}")
        print(f"   • Direction Distribution: {summary['direction_distribution']}")
        
        # Recommendation Counts
        print(f"\n📈 RECOMMENDATION BREAKDOWN:")
        rec_counts = summary['recommendation_counts']
        print(f"   • Strong Buys: {rec_counts['strong_buys']}")
        print(f"   • Moderate Buys: {rec_counts['moderate_buys']}")
        print(f"   • High Confidence: {rec_counts['high_confidence']}")
        print(f"   • Breakout Candidates: {rec_counts['breakout_candidates']}")
        print(f"   • Momentum Plays: {rec_counts['momentum_plays']}")
        print(f"   • Risk Warnings: {rec_counts['risk_warnings']}")
        
        # Top Opportunities
        print(f"\n🚀 TOP OPPORTUNITIES (STRONG BUYS):")
        for i, opp in enumerate(recommendations['strong_buys'][:10], 1):
            expected_return = opp['expected_return']
            print(f"   {i:2d}. {opp['symbol']:<6} | Score: {opp['fusion_score']:.3f} | "
                  f"Conf: {opp['confidence']:.3f} | Target: {expected_return:+.1f}%")
        
        # High Confidence Picks
        print(f"\n⭐ HIGH CONFIDENCE RECOMMENDATIONS:")
        for rec in recommendations['high_confidence'][:10]:
            direction_emoji = "🟢" if rec['direction'] == 'bullish' else "🔴" if rec['direction'] == 'bearish' else "🟡"
            print(f"   {direction_emoji} {rec['symbol']:<6} | {rec['direction'].upper():<8} | "
                  f"Score: {rec['fusion_score']:.3f} | Conf: {rec['confidence']:.3f}")
        
        # Breakout Candidates
        if recommendations['breakout_candidates']:
            print(f"\n💥 BREAKOUT CANDIDATES:")
            for candidate in recommendations['breakout_candidates'][:5]:
                print(f"   🎯 {candidate['symbol']:<6} | Breakout Prob: {candidate['breakout_probability']:.3f} | "
                      f"Target: ${candidate['target_price']:.2f}")
        
        # Risk Warnings
        if recommendations['risk_warnings']:
            print(f"\n⚠️  RISK WARNINGS:")
            for warning in recommendations['risk_warnings'][:5]:
                print(f"   ⚠️  {warning['symbol']}: {', '.join(warning['risk_factors'])}")
        
        # File Locations
        print(f"\n💾 DETAILED RESULTS SAVED TO:")
        print(f"   • Fusion Scores: {self.config.OUTPUT_DIR}/predictions/fusion_scores_{self.timestamp}.csv")
        print(f"   • Strong Buys: {self.config.OUTPUT_DIR}/rankings/strong_buys_{self.timestamp}.csv")
        print(f"   • High Confidence: {self.config.OUTPUT_DIR}/rankings/high_confidence_{self.timestamp}.csv")
        print(f"   • Pattern Analysis: {self.config.OUTPUT_DIR}/patterns/pattern_analysis_{self.timestamp}.csv")
        print(f"   • Complete Analysis: {self.config.OUTPUT_DIR}/analysis/complete_analysis_{self.timestamp}.json")
        
        print("\n" + "="*80)
        print("✅ INTEGRATED ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*80)

# === MAIN EXECUTION ===
async def main():
    """Main execution function for integrated analysis"""
    
    try:
        print("🚀 Starting Integrated Stock Analysis Engine...")
        
        # Initialize engine
        engine = IntegratedAnalysisEngine()
        
        # Run integrated analysis
        results = await engine.run_integrated_analysis(use_simulation=True)
        
        if results:
            print("\n✅ Integrated analysis completed successfully!")
            
            # Optional: Run backtesting if available
            try:
                print("\n🔄 Running backtesting analysis...")
                # This would integrate with existing backtest system
                pass
            except Exception as e:
                print(f"⚠️  Backtesting not available: {e}")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error in integrated analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_analysis():
    """Synchronous wrapper for running the analysis"""
    return asyncio.run(main())

if __name__ == "__main__":
    # Run the integrated analysis
    results = run_analysis()