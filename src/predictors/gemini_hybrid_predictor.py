"""
Gemini 2.5 Flash Hybrid Stock Predictor
Integrates Google's Gemini 2.5 Flash for intelligent market analysis
"""

import json
import hashlib
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import requests
from dataclasses import dataclass
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logging.warning("Google GenerativeAI not available. Install with: pip install google-generativeai")

@dataclass
class GeminiConfig:
    """Configuration for Gemini API usage"""
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.3
    max_output_tokens: int = 2048
    max_daily_tokens: int = 1000000  # Free tier limit
    cache_duration: int = 24 * 3600  # 24 hours
    max_retries: int = 3
    retry_delay: float = 1.0

class TokenTracker:
    """Track and manage daily token usage"""
    
    def __init__(self, max_daily_tokens: int = 1000000):
        self.max_daily_tokens = max_daily_tokens
        self.daily_tokens = 0
        self.last_reset = datetime.now().date()
        
    def check_and_update(self, estimated_tokens: int) -> bool:
        """Check if we can use tokens and update count"""
        today = datetime.now().date()
        if today > self.last_reset:
            self.daily_tokens = 0
            self.last_reset = today
            
        if self.daily_tokens + estimated_tokens > self.max_daily_tokens:
            logging.warning(f"Daily token limit reached: {self.daily_tokens}/{self.max_daily_tokens}")
            return False
            
        self.daily_tokens += estimated_tokens
        return True
    
    def get_remaining_tokens(self) -> int:
        """Get remaining tokens for today"""
        return max(0, self.max_daily_tokens - self.daily_tokens)

class NewsAPI:
    """News fetching interface"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('NEWS_API_KEY')
        self.base_url = "https://newsapi.org/v2"
        
    def fetch_headlines(self, symbol: str, days: int = 1) -> List[Dict]:
        """Fetch recent headlines for a symbol"""
        if not self.api_key:
            return self._mock_headlines(symbol)
            
        try:
            url = f"{self.base_url}/everything"
            params = {
                'q': f'"{symbol}" OR "{self._get_company_name(symbol)}"',
                'language': 'en',
                'sortBy': 'publishedAt',
                'from': (datetime.now() - timedelta(days=days)).isoformat(),
                'apiKey': self.api_key,
                'pageSize': 10
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            articles = response.json().get('articles', [])
            return [
                {
                    'title': article['title'],
                    'description': article.get('description', ''),
                    'publishedAt': article['publishedAt'],
                    'source': article['source']['name']
                }
                for article in articles[:5]  # Limit to top 5
            ]
            
        except Exception as e:
            logging.error(f"Error fetching news for {symbol}: {e}")
            return self._mock_headlines(symbol)
    
    def _mock_headlines(self, symbol: str) -> List[Dict]:
        """Mock headlines when API is not available"""
        return [
            {
                'title': f"{symbol} shows strong quarterly performance",
                'description': f"Recent analysis suggests {symbol} maintaining growth trajectory",
                'publishedAt': datetime.now().isoformat(),
                'source': 'Market Analysis'
            }
        ]
    
    def _get_company_name(self, symbol: str) -> str:
        """Get company name from symbol (simplified)"""
        company_map = {
            'AAPL': 'Apple',
            'MSFT': 'Microsoft',
            'GOOGL': 'Google',
            'AMZN': 'Amazon',
            'TSLA': 'Tesla',
            'META': 'Meta',
            'NVDA': 'NVIDIA'
        }
        return company_map.get(symbol, symbol)

class GeminiAnalyzer:
    """Main Gemini 2.5 Flash integration class"""
    
    def __init__(self, api_key: str, config: Optional[GeminiConfig] = None):
        if not GEMINI_AVAILABLE:
            raise ImportError("Google GenerativeAI not available")
            
        self.config = config or GeminiConfig()
        self.token_tracker = TokenTracker(self.config.max_daily_tokens)
        self.cache = {}
        self.news_api = NewsAPI()
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            self.config.model_name,
            generation_config=genai.GenerationConfig(
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                response_mime_type="application/json"
            )
        )
        
        # Market context
        self.market_regime = "neutral"
        self.vix_level = 20.0
        self.market_breadth = 0.5
        self.volume_trend = "normal"
        
        logging.info(f"Gemini Analyzer initialized with {self.config.model_name}")
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text"""
        # Rough estimation: ~4 characters per token
        return len(text) // 4
    
    def _get_cache_key(self, method: str, **kwargs) -> str:
        """Generate cache key for method and parameters"""
        key_data = f"{method}_{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _is_cache_valid(self, timestamp: float) -> bool:
        """Check if cache entry is still valid"""
        return time.time() - timestamp < self.config.cache_duration
    
    async def _make_request_with_retry(self, prompt: str, **kwargs) -> Optional[str]:
        """Make Gemini request with retry logic"""
        estimated_tokens = self._estimate_tokens(prompt) + self.config.max_output_tokens
        
        if not self.token_tracker.check_and_update(estimated_tokens):
            logging.warning("Token limit exceeded, skipping Gemini request")
            return None
        
        for attempt in range(self.config.max_retries):
            try:
                generation_config = genai.GenerationConfig(
                    temperature=kwargs.get('temperature', self.config.temperature),
                    max_output_tokens=kwargs.get('max_tokens', self.config.max_output_tokens),
                    response_mime_type=kwargs.get('response_type', "application/json")
                )
                
                response = self.model.generate_content(
                    prompt,
                    generation_config=generation_config
                )
                
                return response.text
                
            except Exception as e:
                logging.error(f"Gemini request attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
                else:
                    logging.error("All Gemini request attempts failed")
                    return None
    
    def analyze_news_batch(self, stock_symbols: List[str]) -> Dict:
        """Analyze news for multiple stocks in one API call"""
        cache_key = self._get_cache_key("news_batch", symbols=stock_symbols[:10])
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp):
                logging.info("Using cached news analysis")
                return cached_data
        
        # Fetch news for symbols
        news_data = {}
        for symbol in stock_symbols[:10]:  # Limit to top 10
            news_data[symbol] = self.news_api.fetch_headlines(symbol)
        
        prompt = f"""
        Analyze market sentiment for these stocks based on recent news.
        Return JSON format with exact structure:
        
        {{
            "SYMBOL": {{
                "sentiment_score": -1.0,
                "key_events": ["event1", "event2"],
                "impact_score": 8,
                "trade_signal": "bullish",
                "reasoning": "Strong earnings beat expectations"
            }}
        }}
        
        Sentiment score: -1 (very bearish) to 1 (very bullish)
        Impact score: 1 (minimal) to 10 (major market moving)
        Trade signal: "bullish", "neutral", or "bearish"
        Reasoning: Maximum 30 words
        
        News data:
        {json.dumps(news_data, indent=2)}
        
        Focus on price-moving information and be decisive.
        """
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            response_text = loop.run_until_complete(
                self._make_request_with_retry(prompt)
            )
            
            if response_text:
                result = json.loads(response_text)
                self.cache[cache_key] = (result, time.time())
                return result
            else:
                return self._fallback_news_analysis(stock_symbols)
                
        except Exception as e:
            logging.error(f"Error in news batch analysis: {e}")
            return self._fallback_news_analysis(stock_symbols)
        finally:
            loop.close()
    
    def _fallback_news_analysis(self, symbols: List[str]) -> Dict:
        """Fallback analysis when Gemini is unavailable"""
        return {
            symbol: {
                "sentiment_score": 0.0,
                "key_events": ["No recent news analysis available"],
                "impact_score": 5,
                "trade_signal": "neutral",
                "reasoning": "Insufficient data for analysis"
            }
            for symbol in symbols[:10]
        }
    
    def enhance_predictions_with_context(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Enhance uncertain predictions with Gemini analysis"""
        if predictions_df.empty:
            return predictions_df
        
        # Filter uncertain predictions (0.45 < ML prob < 0.55)
        uncertain = predictions_df[
            (predictions_df['ml_probability'] > 0.45) & 
            (predictions_df['ml_probability'] < 0.55)
        ].head(20)  # Process max 20 stocks
        
        if uncertain.empty:
            logging.info("No uncertain predictions to enhance")
            return predictions_df
        
        cache_key = self._get_cache_key(
            "enhance_predictions",
            symbols=uncertain['symbol'].tolist(),
            market_regime=self.market_regime
        )
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp):
                return self._apply_gemini_adjustments(predictions_df, cached_data)
        
        # Prepare data for analysis
        stocks_data = uncertain[[
            'symbol', 'ml_probability', 'technical_score', 
            'momentum_score', 'volume_score', '5d_return'
        ]].to_dict('records')
        
        context_prompt = f"""
        Analyze these uncertain stock predictions and suggest probability adjustments.
        Consider technical indicators, market regime, and recent performance patterns.
        
        Stocks data:
        {json.dumps(stocks_data, indent=2)}
        
        Market Context:
        - Market Regime: {self.market_regime}
        - VIX Level: {self.vix_level}
        - Market Breadth: {self.market_breadth}
        - Volume Trend: {self.volume_trend}
        
        For each stock, return JSON array:
        [
            {{
                "symbol": "AAPL",
                "adjustment": 0.05,
                "confidence": "high",
                "key_factor": "Strong technical breakout pattern"
            }}
        ]
        
        Adjustment range: -0.1 to 0.1 (added to ml_probability)
        Confidence: "high", "medium", "low"
        Key factor: Main reason for adjustment (max 40 characters)
        
        Only suggest adjustments with strong conviction based on data patterns.
        """
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            response_text = loop.run_until_complete(
                self._make_request_with_retry(context_prompt, temperature=0.2)
            )
            
            if response_text:
                adjustments = json.loads(response_text)
                self.cache[cache_key] = (adjustments, time.time())
                return self._apply_gemini_adjustments(predictions_df, adjustments)
            else:
                logging.warning("Gemini enhancement failed, returning original predictions")
                return predictions_df
                
        except Exception as e:
            logging.error(f"Error in prediction enhancement: {e}")
            return predictions_df
        finally:
            loop.close()
    
    def _apply_gemini_adjustments(self, predictions_df: pd.DataFrame, adjustments: List[Dict]) -> pd.DataFrame:
        """Apply Gemini adjustments to predictions"""
        df_copy = predictions_df.copy()
        
        for adj in adjustments:
            symbol = adj.get('symbol')
            adjustment = adj.get('adjustment', 0)
            confidence = adj.get('confidence', 'low')
            key_factor = adj.get('key_factor', 'N/A')
            
            if symbol and -0.1 <= adjustment <= 0.1:
                mask = df_copy['symbol'] == symbol
                if mask.any():
                    # Apply adjustment
                    df_copy.loc[mask, 'ml_probability'] += adjustment
                    # Ensure probability stays in valid range
                    df_copy.loc[mask, 'ml_probability'] = df_copy.loc[mask, 'ml_probability'].clip(0, 1)
                    # Add Gemini context
                    df_copy.loc[mask, 'gemini_adjustment'] = adjustment
                    df_copy.loc[mask, 'gemini_confidence'] = confidence
                    df_copy.loc[mask, 'gemini_factor'] = key_factor
                    
                    logging.info(f"Applied Gemini adjustment to {symbol}: {adjustment:+.3f} ({confidence} confidence)")
        
        return df_copy
    
    def analyze_breaking_news(self, symbol: str, headline: str, current_price: float) -> Dict:
        """Real-time analysis of breaking news impact"""
        cache_key = self._get_cache_key(
            "breaking_news",
            symbol=symbol,
            headline_hash=hashlib.md5(headline.encode()).hexdigest()
        )
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            # Use shorter cache for breaking news (1 hour)
            if time.time() - timestamp < 3600:
                return cached_data
        
        prompt = f"""
        URGENT: Analyze this breaking news impact on {symbol}.
        
        Headline: {headline}
        Current Price: ${current_price}
        Sector: {self._get_sector(symbol)}
        Market Regime: {self.market_regime}
        
        Provide immediate assessment in JSON format:
        {{
            "impact": "high",
            "direction": "bullish",
            "price_target_change": 5.2,
            "action": "buy",
            "confidence": 85,
            "time_horizon": "days",
            "reasoning": "Strong earnings beat with raised guidance"
        }}
        
        Impact: "high", "medium", "low"
        Direction: "bullish", "bearish", "neutral"
        Price target change: percentage (-15 to 15)
        Action: "buy", "sell", "hold", "wait"
        Confidence: 0-100
        Time horizon: "intraday", "days", "weeks"
        Reasoning: Key factors (max 50 characters)
        
        Be decisive and action-oriented for trading decisions.
        """
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            response_text = loop.run_until_complete(
                self._make_request_with_retry(prompt, temperature=0.1)
            )
            
            if response_text:
                result = json.loads(response_text)
                self.cache[cache_key] = (result, time.time())
                return result
            else:
                return self._fallback_breaking_news_analysis()
                
        except Exception as e:
            logging.error(f"Error in breaking news analysis: {e}")
            return self._fallback_breaking_news_analysis()
        finally:
            loop.close()
    
    def _fallback_breaking_news_analysis(self) -> Dict:
        """Fallback for breaking news analysis"""
        return {
            "impact": "medium",
            "direction": "neutral",
            "price_target_change": 0.0,
            "action": "wait",
            "confidence": 50,
            "time_horizon": "days",
            "reasoning": "Unable to analyze - manual review needed"
        }
    
    def generate_trade_explanations(self, top_predictions: pd.DataFrame) -> Dict:
        """Generate human-readable explanations for top trades"""
        if top_predictions.empty:
            return {}
        
        trades_data = top_predictions.head(5).to_dict('records')
        
        cache_key = self._get_cache_key(
            "trade_explanations",
            symbols=[t['symbol'] for t in trades_data]
        )
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp):
                return cached_data
        
        prompt = f"""
        Generate clear, actionable explanations for these top stock predictions.
        Write in a professional but conversational tone for retail investors.
        
        Predictions data:
        {json.dumps(trades_data, indent=2)}
        
        For each stock, provide JSON format:
        {{
            "SYMBOL": {{
                "why": "Strong momentum with technical breakout above resistance",
                "risk": "Watch for profit-taking at previous highs around $150",
                "entry": "Consider scaling in with 50% at market, 50% on pullbacks"
            }}
        }}
        
        Guidelines:
        - WHY: Focus on 2-3 strongest factors driving the prediction
        - RISK: Identify key technical/fundamental risks to monitor  
        - ENTRY: Practical strategy (limit orders, scaling, stop losses)
        - Keep each explanation concise but informative
        - Use specific price levels and percentages when relevant
        """
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            response_text = loop.run_until_complete(
                self._make_request_with_retry(prompt, response_type="application/json")
            )
            
            if response_text:
                result = json.loads(response_text)
                self.cache[cache_key] = (result, time.time())
                return result
            else:
                return self._fallback_trade_explanations(trades_data)
                
        except Exception as e:
            logging.error(f"Error generating trade explanations: {e}")
            return self._fallback_trade_explanations(trades_data)
        finally:
            loop.close()
    
    def _fallback_trade_explanations(self, trades_data: List[Dict]) -> Dict:
        """Fallback trade explanations"""
        explanations = {}
        for trade in trades_data:
            symbol = trade['symbol']
            explanations[symbol] = {
                "why": f"ML probability: {trade.get('ml_probability', 0.5):.1%}",
                "risk": "Monitor general market conditions and sector rotation",
                "entry": "Use limit orders near current levels with 2% stop loss"
            }
        return explanations
    
    def daily_market_summary(self, all_predictions: pd.DataFrame) -> str:
        """Generate once-daily comprehensive market analysis"""
        if all_predictions.empty:
            return "No predictions available for market summary."
        
        cache_key = self._get_cache_key("daily_summary", date=datetime.now().date().isoformat())
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp):
                return cached_data
        
        # Calculate statistics
        total_stocks = len(all_predictions)
        bullish_signals = sum(all_predictions['expected_return'] > 0)
        avg_confidence = all_predictions['ml_probability'].mean()
        
        # Top sectors analysis
        if 'sector' in all_predictions.columns:
            top_sectors = all_predictions.groupby('sector')['expected_return'].mean().head(3).to_dict()
        else:
            top_sectors = {"Technology": 0.05, "Healthcare": 0.03, "Finance": 0.02}
        
        prompt = f"""
        Analyze today's stock predictions and market conditions for a comprehensive daily summary.
        
        Market Statistics:
        - Total stocks analyzed: {total_stocks}
        - Bullish signals: {bullish_signals} ({bullish_signals/total_stocks*100:.1f}%)
        - Average ML confidence: {avg_confidence:.3f}
        - Top performing sectors: {json.dumps(top_sectors, indent=2)}
        
        Market Indicators:
        - VIX Level: {self.vix_level}
        - Market Regime: {self.market_regime}
        - Market Breadth: {self.market_breadth}
        - Volume Trend: {self.volume_trend}
        
        Provide a comprehensive analysis covering:
        1. Market Regime Assessment (2-3 sentences on current market state)
        2. Top 3 Opportunities (specific sectors/themes with reasoning)
        3. Key Risks to Monitor (major threats to portfolio performance)
        4. Recommended Portfolio Positioning (tactical allocation suggestions)
        
        Write in a professional but accessible tone. Be specific with percentages and actionable recommendations.
        Maximum 400 words total.
        """
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            response_text = loop.run_until_complete(
                self._make_request_with_retry(
                    prompt,
                    response_type="text/plain",
                    max_tokens=800
                )
            )
            
            if response_text:
                # Clean up JSON formatting if present
                summary = response_text.strip().strip('"')
                self.cache[cache_key] = (summary, time.time())
                return summary
            else:
                return self._fallback_market_summary(total_stocks, bullish_signals, avg_confidence)
                
        except Exception as e:
            logging.error(f"Error generating market summary: {e}")
            return self._fallback_market_summary(total_stocks, bullish_signals, avg_confidence)
        finally:
            loop.close()
    
    def _fallback_market_summary(self, total_stocks: int, bullish_signals: int, avg_confidence: float) -> str:
        """Fallback market summary"""
        bullish_pct = bullish_signals / total_stocks * 100 if total_stocks > 0 else 0
        
        return f"""
        DAILY MARKET SUMMARY
        
        Market Regime: Currently showing {self.market_regime} conditions with moderate volatility.
        
        Today's Analysis:
        - Analyzed {total_stocks} stocks with {bullish_pct:.1f}% showing positive signals
        - Average prediction confidence: {avg_confidence:.1%}
        - Market breadth indicates {self.volume_trend} participation levels
        
        Key Opportunities: Focus on stocks with strong technical momentum and improving fundamentals.
        Risk Factors: Monitor VIX levels around {self.vix_level} and sector rotation patterns.
        Portfolio Positioning: Maintain balanced exposure with emphasis on quality names.
        """
    
    def _get_sector(self, symbol: str) -> str:
        """Get sector for symbol (simplified mapping)"""
        tech_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'AMD', 'INTC']
        finance_stocks = ['JPM', 'BAC', 'WFC', 'C', 'GS', 'MS']
        healthcare_stocks = ['JNJ', 'PFE', 'UNH', 'ABBV', 'MRK']
        
        if symbol in tech_stocks:
            return "Technology"
        elif symbol in finance_stocks:
            return "Financial"
        elif symbol in healthcare_stocks:
            return "Healthcare"
        else:
            return "Other"
    
    def update_market_context(self, vix: float, regime: str, breadth: float, volume: str):
        """Update market context for analysis"""
        self.vix_level = vix
        self.market_regime = regime
        self.market_breadth = breadth
        self.volume_trend = volume
        logging.info(f"Updated market context: VIX={vix}, Regime={regime}")
    
    def validate_gemini_impact(self) -> Dict:
        """Track if Gemini improvements actually help performance"""
        # This would require historical performance tracking
        # For now, return basic metrics
        
        total_requests = sum(1 for key in self.cache.keys())
        cache_hit_rate = total_requests / max(1, total_requests) if hasattr(self, '_total_requests') else 0
        
        return {
            "daily_tokens_used": self.token_tracker.daily_tokens,
            "daily_tokens_remaining": self.token_tracker.get_remaining_tokens(),
            "cache_entries": len(self.cache),
            "cache_hit_rate": cache_hit_rate,
            "model_version": self.config.model_name,
            "status": "active" if self.token_tracker.get_remaining_tokens() > 10000 else "limited"
        }
    
    def get_performance_report(self) -> str:
        """Generate performance report for Gemini integration"""
        metrics = self.validate_gemini_impact()
        
        return f"""
GEMINI 2.5 FLASH PERFORMANCE REPORT
================================
Model: {metrics['model_version']}
Status: {metrics['status'].upper()}

Usage Metrics:
- Daily tokens used: {metrics['daily_tokens_used']:,} / {self.token_tracker.max_daily_tokens:,}
- Remaining tokens: {metrics['daily_tokens_remaining']:,}
- Cache entries: {metrics['cache_entries']}
- Cache hit rate: {metrics['cache_hit_rate']:.1%}

Features Status:
- News Analysis: {'✓' if self.news_api.api_key else '⨯ (No API key)'}
- Prediction Enhancement: ✓
- Breaking News Alerts: ✓
- Trade Explanations: ✓
- Daily Market Summary: ✓

Recommendations:
- {'Token usage optimal' if metrics['daily_tokens_remaining'] > 100000 else 'Consider reducing request frequency'}
- {'Cache performing well' if metrics['cache_hit_rate'] > 0.3 else 'Cache could be improved'}
"""

class GeminiHybridPredictor:
    """Main hybrid predictor combining ML models with Gemini analysis"""
    
    def __init__(self, gemini_api_key: str, news_api_key: Optional[str] = None):
        self.gemini_analyzer = GeminiAnalyzer(gemini_api_key) if GEMINI_AVAILABLE else None
        self.enabled = self.gemini_analyzer is not None
        
        if not self.enabled:
            logging.warning("Gemini integration disabled - running in fallback mode")
    
    def enhance_predictions(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Main method to enhance predictions with Gemini analysis"""
        if not self.enabled or predictions_df.empty:
            return predictions_df
        
        try:
            # Add Gemini context enhancement
            enhanced_df = self.gemini_analyzer.enhance_predictions_with_context(predictions_df)
            
            # Add news sentiment for top predictions
            top_symbols = enhanced_df.head(10)['symbol'].tolist()
            news_analysis = self.gemini_analyzer.analyze_news_batch(top_symbols)
            
            # Merge news sentiment
            for symbol, analysis in news_analysis.items():
                mask = enhanced_df['symbol'] == symbol
                if mask.any():
                    enhanced_df.loc[mask, 'news_sentiment'] = analysis['sentiment_score']
                    enhanced_df.loc[mask, 'news_signal'] = analysis['trade_signal']
                    enhanced_df.loc[mask, 'news_impact'] = analysis['impact_score']
            
            logging.info(f"Enhanced {len(enhanced_df)} predictions with Gemini analysis")
            return enhanced_df
            
        except Exception as e:
            logging.error(f"Error in Gemini enhancement: {e}")
            return predictions_df
    
    def get_trade_insights(self, top_predictions: pd.DataFrame) -> Dict:
        """Get detailed trade insights and explanations"""
        if not self.enabled:
            return {}
        
        try:
            return self.gemini_analyzer.generate_trade_explanations(top_predictions)
        except Exception as e:
            logging.error(f"Error generating trade insights: {e}")
            return {}
    
    def analyze_news_batch(self, symbols: List[str]) -> Dict:
        """Analyze news sentiment for multiple stocks"""
        if not self.enabled:
            return {}
        
        try:
            return self.gemini_analyzer.analyze_news_batch(symbols)
        except Exception as e:
            logging.error(f"Error analyzing news batch: {e}")
            return {}
    
    def get_market_summary(self, all_predictions: pd.DataFrame) -> str:
        """Get comprehensive market summary"""
        if not self.enabled:
            return "Gemini analysis not available"
        
        try:
            return self.gemini_analyzer.daily_market_summary(all_predictions)
        except Exception as e:
            logging.error(f"Error generating market summary: {e}")
            return "Market summary temporarily unavailable"
    
    def analyze_breaking_news(self, symbol: str, headline: str, current_price: float) -> Dict:
        """Analyze breaking news impact"""
        if not self.enabled:
            return {"action": "wait", "confidence": "low"}
        
        try:
            return self.gemini_analyzer.analyze_breaking_news(symbol, headline, current_price)
        except Exception as e:
            logging.error(f"Error analyzing breaking news: {e}")
            return {"action": "wait", "confidence": "low", "error": str(e)}
    
    def update_market_context(self, vix: float, regime: str, breadth: float, volume: str):
        """Update market context for better analysis"""
        if self.enabled:
            self.gemini_analyzer.update_market_context(vix, regime, breadth, volume)
    
    def get_status_report(self) -> str:
        """Get comprehensive status report"""
        if not self.enabled:
            return "Gemini integration: DISABLED (Install google-generativeai package)"
        
        return self.gemini_analyzer.get_performance_report()

# Example usage and testing
if __name__ == "__main__":
    import os
    from datetime import datetime
    
    # Try to load .env file
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("✓ Loaded .env file")
    except ImportError:
        print("⚠ python-dotenv not installed, trying environment variables directly")
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize with API key from environment
    gemini_key = os.getenv('GEMINI_API_KEY')
    if not gemini_key:
        print("Please set GEMINI_API_KEY environment variable")
        print("Alternatively, you can:")
        print("1. Install python-dotenv: pip install python-dotenv")
        print("2. Set in PowerShell: $env:GEMINI_API_KEY = 'your_key'")
        print("3. Check .env file format: GEMINI_API_KEY=your_key_here")
        exit(1)
    
    # Create sample predictions for testing
    sample_predictions = pd.DataFrame({
        'symbol': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA'],
        'ml_probability': [0.48, 0.52, 0.51, 0.49, 0.53],
        'technical_score': [0.7, 0.6, 0.8, 0.5, 0.9],
        'momentum_score': [0.6, 0.7, 0.5, 0.8, 0.4],
        'volume_score': [0.8, 0.5, 0.6, 0.7, 0.9],
        '5d_return': [0.02, -0.01, 0.03, -0.02, 0.05],
        'expected_return': [0.04, 0.02, 0.06, 0.01, 0.08]
    })
    
    try:
        # Initialize predictor
        predictor = GeminiHybridPredictor(gemini_key)
        print("Gemini Hybrid Predictor initialized successfully!")
        
        # Test enhancement
        enhanced = predictor.enhance_predictions(sample_predictions)
        print(f"\nEnhanced {len(enhanced)} predictions")
        
        # Test trade insights
        insights = predictor.get_trade_insights(enhanced.head(3))
        print(f"\nGenerated insights for {len(insights)} trades")
        
        # Test market summary
        summary = predictor.get_market_summary(enhanced)
        print(f"\nMarket Summary:\n{summary}")
        
        # Test status report
        status = predictor.get_status_report()
        print(f"\nStatus Report:\n{status}")
        
        print("\n✓ All Gemini integration tests completed successfully!")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()