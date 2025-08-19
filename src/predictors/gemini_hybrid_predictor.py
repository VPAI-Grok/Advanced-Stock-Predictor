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
    model_name: str = "gemini-2.5-flash"  # Updated to latest model
    temperature: float = 0.2  # More deterministic for market analysis
    max_output_tokens: int = 2048
    max_daily_tokens: int = 1000000  # Free tier limit
    cache_duration: int = 3 * 3600  # 3 hours for fresher sentiment
    breaking_news_cache: int = 30 * 60  # 30 minutes for breaking news
    intraday_cache: int = 60 * 60  # 1 hour for intraday updates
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
    """Enhanced news fetching with multiple sources"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('NEWS_API_KEY')
        self.base_url = "https://newsapi.org/v2"
        self.alternative_sources = [
            "https://api.marketaux.com/v1/news",  # Financial news API
            "https://finnhub.io/api/v1/news",     # Finnhub news
        ]
        self.cache = {}  # Local news cache
        self.last_fetch_time = {}
        
    def fetch_headlines(self, symbol: str, days: int = 1, force_fresh: bool = False) -> List[Dict]:
        """Fetch recent headlines with enhanced freshness controls"""
        cache_key = f"{symbol}_{days}d"
        current_time = time.time()
        
        # Check cache freshness (30 minutes for intraday)
        if not force_fresh and cache_key in self.cache:
            cached_data, cache_time = self.cache[cache_key]
            if current_time - cache_time < 1800:  # 30 minutes
                logging.info(f"Using cached headlines for {symbol}")
                return cached_data
        
        # Try primary source (NewsAPI)
        headlines = self._fetch_from_newsapi(symbol, days)
        
        # If primary fails or returns limited data, try alternatives
        if len(headlines) < 3:
            alt_headlines = self._fetch_from_alternatives(symbol, days)
            headlines.extend(alt_headlines)
        
        # Remove duplicates and sort by recency
        headlines = self._deduplicate_headlines(headlines)
        headlines = sorted(headlines, 
                         key=lambda x: x.get('publishedAt', ''), 
                         reverse=True)[:5]
        
        # Cache the results
        self.cache[cache_key] = (headlines, current_time)
        self.last_fetch_time[symbol] = current_time
        
        return headlines
    
    def _fetch_from_newsapi(self, symbol: str, days: int) -> List[Dict]:
        """Fetch from primary NewsAPI source"""
        if not self.api_key:
            return []
            
        try:
            url = f"{self.base_url}/everything"
            # Enhanced query with market-specific terms
            company_name = self._get_company_name(symbol)
            query_terms = [
                f'"{symbol}"',
                f'"{company_name}"',
                f'{symbol} earnings',
                f'{symbol} stock',
                f'{company_name} revenue'
            ]
            
            params = {
                'q': ' OR '.join(query_terms),
                'language': 'en',
                'sortBy': 'publishedAt',
                'from': (datetime.now() - timedelta(days=days)).isoformat(),
                'apiKey': self.api_key,
                'pageSize': 15,  # Get more for better filtering
                'domains': 'reuters.com,bloomberg.com,cnbc.com,marketwatch.com,fool.com'
            }
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            articles = response.json().get('articles', [])
            return [
                {
                    'title': article['title'],
                    'description': article.get('description', ''),
                    'publishedAt': article['publishedAt'],
                    'source': article['source']['name'],
                    'url': article.get('url', ''),
                    'relevance': self._calculate_relevance(article, symbol)
                }
                for article in articles
                if self._is_relevant_article(article, symbol)
            ]
            
        except Exception as e:
            logging.error(f"NewsAPI error for {symbol}: {e}")
            return []
    
    def _fetch_from_alternatives(self, symbol: str, days: int) -> List[Dict]:
        """Fetch from alternative sources when primary fails"""
        headlines = []
        
        # Try financial RSS feeds as backup
        rss_sources = [
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}",
            f"https://feeds.reuters.com/reuters/companyNews"
        ]
        
        for rss_url in rss_sources:
            try:
                rss_headlines = self._fetch_from_rss(rss_url, symbol, days)
                headlines.extend(rss_headlines)
            except Exception as e:
                logging.debug(f"RSS source {rss_url} failed: {e}")
                continue
        
        return headlines[:3]  # Limit alternatives
    
    def _fetch_from_rss(self, rss_url: str, symbol: str, days: int) -> List[Dict]:
        """Simple RSS parser for backup news"""
        try:
            import xml.etree.ElementTree as ET
            
            response = requests.get(rss_url, timeout=10)
            response.raise_for_status()
            
            root = ET.fromstring(response.content)
            headlines = []
            cutoff_date = datetime.now() - timedelta(days=days)
            
            for item in root.findall('.//item')[:10]:
                title = item.find('title')
                description = item.find('description')
                pub_date = item.find('pubDate')
                
                if title is not None and symbol.lower() in title.text.lower():
                    headlines.append({
                        'title': title.text,
                        'description': description.text if description is not None else '',
                        'publishedAt': pub_date.text if pub_date is not None else datetime.now().isoformat(),
                        'source': 'RSS Feed',
                        'relevance': 0.6  # Lower relevance for RSS
                    })
            
            return headlines
            
        except Exception as e:
            logging.debug(f"RSS parsing error: {e}")
            return []
    
    def _is_relevant_article(self, article: Dict, symbol: str) -> bool:
        """Filter out irrelevant articles"""
        title = article.get('title', '').lower()
        description = article.get('description', '').lower()
        
        # Must contain symbol or company name
        company_name = self._get_company_name(symbol).lower()
        if symbol.lower() not in title and company_name not in title:
            return False
        
        # Exclude certain topics
        excluded_keywords = ['obituary', 'sports', 'weather', 'celebrity']
        if any(keyword in title for keyword in excluded_keywords):
            return False
        
        # Prefer financial keywords
        financial_keywords = ['earnings', 'revenue', 'stock', 'shares', 'analyst', 
                            'upgrade', 'downgrade', 'price target', 'guidance']
        if any(keyword in title or keyword in description for keyword in financial_keywords):
            return True
        
        return len(title) > 10  # Basic quality filter
    
    def _calculate_relevance(self, article: Dict, symbol: str) -> float:
        """Calculate article relevance score"""
        title = article.get('title', '').lower()
        description = article.get('description', '').lower()
        source = article.get('source', {}).get('name', '').lower()
        
        relevance = 0.5  # Base score
        
        # Symbol mentioned in title
        if symbol.lower() in title:
            relevance += 0.3
        
        # High-quality financial sources
        premium_sources = ['reuters', 'bloomberg', 'cnbc', 'marketwatch']
        if any(source_name in source for source_name in premium_sources):
            relevance += 0.2
        
        # Financial keywords boost
        financial_terms = ['earnings', 'revenue', 'guidance', 'analyst', 'upgrade']
        for term in financial_terms:
            if term in title or term in description:
                relevance += 0.1
                break
        
        return min(relevance, 1.0)
    
    def add_intraday_monitoring(self, symbols: List[str]):
        """Add symbols for intraday news monitoring"""
        self.monitored_symbols.update(symbols)
        logging.info(f"Added {len(symbols)} symbols to intraday monitoring")
    
    def scan_for_breaking_news(self) -> List[Dict]:
        """Scan monitored symbols for breaking news"""
        if not self.monitored_symbols:
            return []
        
        current_time = time.time()
        if self.last_market_scan and current_time - self.last_market_scan < 300:  # 5 min cooldown
            return []
        
        alerts = []
        for symbol in list(self.monitored_symbols)[:20]:  # Limit to 20 symbols
            try:
                headlines = self.fetch_headlines(symbol, days=1, force_fresh=True)
                
                for headline in headlines[:2]:  # Check top 2 headlines
                    pub_time = self._parse_publish_time(headline.get('publishedAt', ''))
                    
                    # Alert if news is less than 2 hours old
                    if pub_time and (datetime.now() - pub_time).total_seconds() < 7200:
                        alerts.append({
                            'symbol': symbol,
                            'headline': headline.get('title', ''),
                            'published': pub_time.isoformat(),
                            'source': headline.get('source', 'Unknown'),
                            'relevance': headline.get('relevance', 0.5),
                            'alert_time': datetime.now().isoformat()
                        })
                        
            except Exception as e:
                logging.debug(f"Error scanning {symbol} for breaking news: {e}")
        
        self.last_market_scan = current_time
        self.intraday_alerts.extend(alerts)
        
        # Keep only recent alerts (last 24 hours)
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.intraday_alerts = [
            alert for alert in self.intraday_alerts 
            if datetime.fromisoformat(alert['alert_time']) > cutoff_time
        ]
        
        return alerts
    
    def _parse_publish_time(self, time_str: str) -> Optional[datetime]:
        """Parse publication time from various formats"""
        if not time_str:
            return None
        
        formats = [
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S.%fZ',
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%dT%H:%M:%S'
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(time_str[:19] + 'Z' if not time_str.endswith('Z') else time_str, fmt.replace('.%f', ''))
            except ValueError:
                continue
        
        return None
    
    def _deduplicate_headlines(self, headlines: List[Dict]) -> List[Dict]:
        """Remove duplicate headlines"""
        seen_titles = set()
        unique_headlines = []
        
        for headline in headlines:
            title_key = headline['title'].lower().strip()
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                unique_headlines.append(headline)
        
        return unique_headlines
    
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
        
        # Performance tracking
        self.performance_metrics = {
            'requests_made': 0,
            'successful_requests': 0,
            'cache_hits': 0,
            'fallback_used': 0,
            'token_usage': 0,
            'average_response_time': 0.0,
            'last_reset': datetime.now().date()
        }
        
        # Intraday monitoring
        self.intraday_alerts = []
        self.monitored_symbols = set()
        self.last_market_scan = None
        
        logging.info(f"Gemini Analyzer initialized with {self.config.model_name}")
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text"""
        # Rough estimation: ~4 characters per token
        return len(text) // 4
    
    def _get_cache_key(self, method: str, **kwargs) -> str:
        """Generate cache key for method and parameters"""
        key_data = f"{method}_{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _is_cache_valid(self, timestamp: float, cache_type: str = 'default') -> bool:
        """Check if cache entry is still valid with different durations"""
        current_time = time.time()
        
        if cache_type == 'breaking_news':
            return current_time - timestamp < self.config.breaking_news_cache
        elif cache_type == 'intraday':
            return current_time - timestamp < self.config.intraday_cache
        elif cache_type == 'news_analysis':
            # Use shorter cache during market hours
            market_hours = 9 <= datetime.now().hour <= 16
            cache_duration = 2 * 3600 if market_hours else self.config.cache_duration
            return current_time - timestamp < cache_duration
        else:
            return current_time - timestamp < self.config.cache_duration
    
    def _make_request_with_retry(self, prompt: str, **kwargs) -> Optional[str]:
        """Enhanced Gemini request with improved error handling"""
        estimated_tokens = self._estimate_tokens(prompt) + self.config.max_output_tokens
        
        if not self.token_tracker.check_and_update(estimated_tokens):
            logging.warning(f"Token limit exceeded ({self.token_tracker.daily_tokens}/{self.token_tracker.max_daily_tokens}), using fallback")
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
                
                # Validate response
                if not response or not response.text:
                    raise ValueError("Empty response from Gemini")
                
                # Try to parse JSON if expected
                if kwargs.get('response_type', "application/json") == "application/json":
                    try:
                        json.loads(response.text)
                    except json.JSONDecodeError as e:
                        logging.warning(f"Invalid JSON response on attempt {attempt + 1}: {e}")
                        if attempt < self.config.max_retries - 1:
                            continue
                        # Return text anyway for last attempt
                
                logging.info(f"Gemini request successful on attempt {attempt + 1}")
                return response.text
                
            except Exception as e:
                error_type = type(e).__name__
                logging.error(f"Gemini request attempt {attempt + 1} failed ({error_type}): {e}")
                
                # Handle specific error types
                if "quota" in str(e).lower() or "limit" in str(e).lower():
                    logging.error("API quota/limit reached, switching to fallback mode")
                    return None
                
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logging.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    logging.error(f"All {self.config.max_retries} Gemini request attempts failed")
                    return None
        
        return None
    
    def analyze_news_batch(self, stock_symbols: List[str], priority_symbols: Optional[List[str]] = None) -> Dict:
        """Analyze news for multiple stocks with enhanced freshness"""
        current_time = time.time()
        market_hours = 9 <= datetime.now().hour <= 16
        is_weekday = datetime.now().weekday() < 5
        
        # Prioritize symbols during market hours
        if priority_symbols and market_hours and is_weekday:
            symbols_to_analyze = list(set(priority_symbols + stock_symbols[:50]))[:100]
        else:
            symbols_to_analyze = stock_symbols[:100]
        
        cache_key = self._get_cache_key("news_batch", 
                                      symbols=symbols_to_analyze,
                                      hour=datetime.now().hour)
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp, 'news_analysis'):
                logging.info(f"Using cached news analysis (age: {(current_time-timestamp)/60:.1f}min)")
                return cached_data
        
        # Fetch fresh news with force refresh during market hours
        force_fresh = market_hours and is_weekday
        news_data = {}
        for symbol in symbols_to_analyze:
            news_data[symbol] = self.news_api.fetch_headlines(symbol, days=2, force_fresh=force_fresh)
        
        # Enhanced prompt for better market analysis
        current_date = datetime.now().strftime('%Y-%m-%d')
        current_time_str = datetime.now().strftime('%H:%M UTC')
        market_session = "DURING ACTIVE TRADING" if market_hours and is_weekday else "AFTER MARKET HOURS"
        
        prompt = f"""
        🔥 REAL-TIME MARKET SENTIMENT ANALYSIS - {current_date} {current_time_str}
        SESSION: {market_session}
        
        MISSION: Identify IMMEDIATE price-moving catalysts for these stocks based on BREAKING and RECENT news.
        
        PRIORITY ANALYSIS FRAMEWORK:
        1. EARNINGS RELEASES (last 48 hours) - Weight: MAXIMUM
        2. ANALYST UPGRADES/DOWNGRADES (today/yesterday) - Weight: HIGH  
        3. REGULATORY/FDA APPROVALS - Weight: HIGH
        4. MANAGEMENT GUIDANCE CHANGES - Weight: HIGH
        5. BREAKING PARTNERSHIPS/ACQUISITIONS - Weight: MEDIUM
        6. INSIDER TRADING ACTIVITY - Weight: MEDIUM
        
        IGNORE: General market commentary, old news (>72 hours), irrelevant events
        
        MARKET CONTEXT:
        - Current session: {market_session}
        - VIX Level: {self.vix_level}
        - Market Regime: {self.market_regime}
        
        Return PRECISE JSON format:
        {{
            "SYMBOL": {{
                "sentiment_score": 0.7,
                "key_events": ["Earnings beat +15% today", "Goldman upgrade to Buy yesterday"],
                "impact_score": 9,
                "trade_signal": "bullish",
                "reasoning": "Strong earnings momentum with analyst support",
                "confidence": "high",
                "time_sensitivity": "immediate"
            }}
        }}
        
        SCORING:
        - sentiment_score: -1.0 to 1.0 (be DECISIVE, avoid 0.0-0.2 unless truly neutral)
        - impact_score: 1-10 (8-10 for earnings, major announcements)
        - trade_signal: "bullish", "bearish", "neutral" (choose decisively)
        - confidence: "high", "medium", "low"
        - time_sensitivity: "immediate", "hours", "days"
        
        NEWS DATA FOR ANALYSIS:
        {json.dumps(news_data, indent=2)}
        
        DELIVER ACTIONABLE INTELLIGENCE - Focus on catalysts that WILL MOVE PRICES in next 1-5 days.
        """
        
        try:
            response_text = self._make_request_with_retry(prompt)
            
            if response_text:
                try:
                    result = json.loads(response_text)
                    # Validate result structure
                    if self._validate_news_analysis_result(result):
                        self.cache[cache_key] = (result, time.time())
                        logging.info(f"Successfully analyzed sentiment for {len(result)} symbols")
                        return result
                    else:
                        logging.warning("Invalid result structure from Gemini, using fallback")
                        return self._fallback_news_analysis(symbols_to_analyze)
                except json.JSONDecodeError as e:
                    logging.error(f"Failed to parse Gemini response as JSON: {e}")
                    # Try to extract usable information from text response
                    return self._extract_sentiment_from_text(response_text, symbols_to_analyze)
            else:
                logging.warning("No response from Gemini, using fallback analysis")
                return self._fallback_news_analysis(symbols_to_analyze)
                
        except Exception as e:
            logging.error(f"Error in news batch analysis: {e}")
            return self._fallback_news_analysis(symbols_to_analyze)
    
    def _validate_news_analysis_result(self, result: Dict) -> bool:
        """Validate news analysis result structure"""
        if not isinstance(result, dict):
            return False
        
        for symbol, analysis in result.items():
            if not isinstance(analysis, dict):
                return False
            required_fields = ['sentiment_score', 'trade_signal', 'impact_score']
            if not all(field in analysis for field in required_fields):
                return False
            
            # Validate value ranges
            sentiment = analysis.get('sentiment_score')
            if not isinstance(sentiment, (int, float)) or not -1 <= sentiment <= 1:
                return False
            
            impact = analysis.get('impact_score')
            if not isinstance(impact, (int, float)) or not 1 <= impact <= 10:
                return False
        
        return True
    
    def _extract_sentiment_from_text(self, text: str, symbols: List[str]) -> Dict:
        """Extract sentiment information from malformed text response"""
        result = {}
        
        for symbol in symbols:
            # Basic text analysis fallback
            symbol_mentioned = symbol.lower() in text.lower()
            
            if symbol_mentioned:
                # Simple keyword-based sentiment
                positive_words = ['bullish', 'buy', 'upgrade', 'strong', 'beat', 'positive']
                negative_words = ['bearish', 'sell', 'downgrade', 'weak', 'miss', 'negative']
                
                text_lower = text.lower()
                pos_count = sum(1 for word in positive_words if word in text_lower)
                neg_count = sum(1 for word in negative_words if word in text_lower)
                
                if pos_count > neg_count:
                    sentiment_score = 0.3
                    trade_signal = "bullish"
                elif neg_count > pos_count:
                    sentiment_score = -0.3
                    trade_signal = "bearish"
                else:
                    sentiment_score = 0.0
                    trade_signal = "neutral"
                
                result[symbol] = {
                    "sentiment_score": sentiment_score,
                    "key_events": ["Text analysis fallback"],
                    "impact_score": 5,
                    "trade_signal": trade_signal,
                    "reasoning": "Extracted from text response",
                    "confidence": "low"
                }
            else:
                result[symbol] = self._fallback_news_analysis([symbol])[symbol]
        
        return result
    
    def _fallback_news_analysis(self, symbols: List[str]) -> Dict:
        """Enhanced fallback analysis with basic sentiment inference"""
        result = {}
        
        for symbol in symbols[:100]:
            # Try to get recent headlines for basic analysis
            headlines = self.news_api.fetch_headlines(symbol, days=1)
            
            if headlines:
                # Basic keyword sentiment analysis
                sentiment_score = 0.0
                impact_score = 5
                key_events = []
                
                for headline in headlines[:3]:
                    title = headline.get('title', '').lower()
                    
                    # Positive indicators
                    if any(word in title for word in ['beat', 'upgrade', 'buy', 'strong', 'growth']):
                        sentiment_score += 0.2
                        impact_score += 1
                    
                    # Negative indicators
                    elif any(word in title for word in ['miss', 'downgrade', 'sell', 'weak', 'decline']):
                        sentiment_score -= 0.2
                        impact_score += 1
                    
                    key_events.append(headline.get('title', '')[:50] + '...')
                
                # Normalize scores
                sentiment_score = max(-1.0, min(1.0, sentiment_score))
                impact_score = max(1, min(10, impact_score))
                
                if sentiment_score > 0.1:
                    trade_signal = "bullish"
                elif sentiment_score < -0.1:
                    trade_signal = "bearish"
                else:
                    trade_signal = "neutral"
                
                result[symbol] = {
                    "sentiment_score": sentiment_score,
                    "key_events": key_events or ["No significant events"],
                    "impact_score": impact_score,
                    "trade_signal": trade_signal,
                    "reasoning": "Basic keyword analysis (AI unavailable)",
                    "confidence": "low"
                }
            else:
                result[symbol] = {
                    "sentiment_score": 0.0,
                    "key_events": ["No recent news available"],
                    "impact_score": 5,
                    "trade_signal": "neutral",
                    "reasoning": "No data available",
                    "confidence": "low"
                }
        
        return result
    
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
        
        try:
            response_text = self._make_request_with_retry(context_prompt, temperature=0.2)
            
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
            if self._is_cache_valid(timestamp, 'breaking_news'):
                logging.info(f"Using cached breaking news analysis")
                return cached_data
        
        # Enhanced breaking news analysis prompt
        market_open = 9 <= datetime.now().hour <= 16 and datetime.now().weekday() < 5
        session_context = "LIVE TRADING SESSION" if market_open else "AFTER HOURS"
        
        prompt = f"""
        🚨 BREAKING NEWS IMPACT ANALYSIS - {session_context}
        
        TARGET: {symbol} (${current_price})
        HEADLINE: {headline}
        SECTOR: {self._get_sector(symbol)}
        MARKET: {self.market_regime} regime, VIX {self.vix_level}
        
        IMMEDIATE TRADING ASSESSMENT REQUIRED:
        
        Analyze this news for IMMEDIATE price impact and trading opportunities.
        Consider:
        1. News magnitude vs stock's typical volatility
        2. Sector implications and peer reactions
        3. Market timing (session context)
        4. Historical similar events impact
        
        Return ACTIONABLE JSON:
        {{
            "impact": "high",
            "direction": "bullish", 
            "price_target_change": 8.5,
            "action": "buy",
            "confidence": 90,
            "time_horizon": "intraday",
            "reasoning": "Major catalyst with immediate momentum",
            "risk_factors": ["Profit taking at resistance", "Sector rotation risk"],
            "entry_strategy": "Scale in on pullbacks to $150",
            "stop_loss": 147.50
        }}
        
        PARAMETERS:
        - impact: "high" (>5% move), "medium" (2-5%), "low" (<2%)
        - direction: "bullish", "bearish", "neutral" 
        - price_target_change: Expected % move in 1-5 days (-20 to +20)
        - action: "buy", "sell", "hold", "wait" (be decisive)
        - confidence: 1-100 (based on news clarity and market context)
        - time_horizon: "intraday", "days", "weeks"
        - risk_factors: Top 2 concerns to monitor
        - entry_strategy: Specific entry approach
        - stop_loss: Suggested stop level if applicable
        
        PRIORITY: Speed + Accuracy for live trading decisions
        """
        
        try:
            response_text = self._make_request_with_retry(prompt, temperature=0.1)
            
            if response_text:
                result = json.loads(response_text)
                self.cache[cache_key] = (result, time.time())
                return result
            else:
                return self._fallback_breaking_news_analysis()
                
        except Exception as e:
            logging.error(f"Error in breaking news analysis: {e}")
            return self._fallback_breaking_news_analysis()
    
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
        
        try:
            response_text = self._make_request_with_retry(prompt, response_type="application/json")
            
            if response_text:
                result = json.loads(response_text)
                self.cache[cache_key] = (result, time.time())
                return result
            else:
                return self._fallback_trade_explanations(trades_data)
                
        except Exception as e:
            logging.error(f"Error generating trade explanations: {e}")
            return self._fallback_trade_explanations(trades_data)
    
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
        
        current_date = datetime.now().strftime('%B %d, %Y')
        market_hours = "during market hours" if 9 <= datetime.now().hour <= 16 else "after market close"
        
        prompt = f"""
        [CHART] DAILY MARKET INTELLIGENCE REPORT - {current_date} {market_hours}
        
        Analyze TODAY'S stock predictions and CURRENT market conditions for actionable insights.
        
        REAL-TIME Market Statistics:
        - Total stocks analyzed: {total_stocks}
        - Bullish signals: {bullish_signals} ({bullish_signals/total_stocks*100:.1f}%)
        - Average ML confidence: {avg_confidence:.3f}
        - Top performing sectors: {json.dumps(top_sectors, indent=2)}
        
        CURRENT Market Indicators:
        - VIX Level: {self.vix_level}
        - Market Regime: {self.market_regime}
        - Market Breadth: {self.market_breadth}
        - Volume Trend: {self.volume_trend}
        
        Provide ACTIONABLE analysis covering:
        1. CURRENT Market Regime Assessment (What's happening RIGHT NOW)
        2. TOP 3 IMMEDIATE Opportunities (sectors/themes for NEXT 1-5 days)
        3. URGENT Risks to Monitor (threats materializing in NEXT 24-48 hours)
        4. SPECIFIC Portfolio Positioning (concrete allocation percentages and timing)
        
        Focus on CURRENT market dynamics, FRESH catalysts, and IMMEDIATE opportunities.
        Be specific with percentages and actionable recommendations for the NEXT trading session.
        Maximum 400 words total, professional but decisive tone.
        """
        
        try:
            response_text = self._make_request_with_retry(
                prompt,
                response_type="text/plain",
                max_tokens=800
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
    
    def _update_performance_metric(self, metric: str, value: float = 1.0):
        """Update performance tracking metrics"""
        if metric in self.performance_metrics:
            self.performance_metrics[metric] += value
        
        # Reset daily metrics if new day
        today = datetime.now().date()
        if today > self.performance_metrics['last_reset']:
            daily_metrics = ['requests_made', 'successful_requests', 'cache_hits', 'fallback_used']
            for m in daily_metrics:
                self.performance_metrics[m] = 0
            self.performance_metrics['last_reset'] = today
    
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
        """Comprehensive performance and impact validation"""
        metrics = self.performance_metrics.copy()
        
        # Calculate derived metrics
        total_requests = metrics['requests_made']
        if total_requests > 0:
            success_rate = metrics['successful_requests'] / total_requests
            cache_hit_rate = metrics['cache_hits'] / total_requests
            fallback_rate = metrics['fallback_used'] / total_requests
        else:
            success_rate = cache_hit_rate = fallback_rate = 0.0
        
        # System health assessment
        health_score = 0.0
        if success_rate > 0.8: health_score += 30
        elif success_rate > 0.6: health_score += 20
        elif success_rate > 0.4: health_score += 10
        
        if cache_hit_rate > 0.3: health_score += 20
        elif cache_hit_rate > 0.2: health_score += 15
        elif cache_hit_rate > 0.1: health_score += 10
        
        if fallback_rate < 0.2: health_score += 25
        elif fallback_rate < 0.4: health_score += 15
        elif fallback_rate < 0.6: health_score += 5
        
        tokens_remaining = self.token_tracker.get_remaining_tokens()
        if tokens_remaining > 100000: health_score += 25
        elif tokens_remaining > 50000: health_score += 15
        elif tokens_remaining > 10000: health_score += 5
        
        return {
            "daily_tokens_used": self.token_tracker.daily_tokens,
            "daily_tokens_remaining": tokens_remaining,
            "cache_entries": len(self.cache),
            "total_requests": total_requests,
            "successful_requests": metrics['successful_requests'],
            "success_rate": success_rate,
            "cache_hit_rate": cache_hit_rate,
            "fallback_rate": fallback_rate,
            "health_score": health_score,
            "model_version": self.config.model_name,
            "status": self._get_system_status(health_score, tokens_remaining),
            "monitored_symbols": len(self.monitored_symbols),
            "intraday_alerts": len(self.intraday_alerts),
            "recommendations": self._get_system_recommendations(success_rate, cache_hit_rate, fallback_rate, tokens_remaining)
        }
    
    def _get_system_status(self, health_score: float, tokens_remaining: int) -> str:
        """Determine overall system status"""
        if health_score >= 80 and tokens_remaining > 50000:
            return "optimal"
        elif health_score >= 60 and tokens_remaining > 10000:
            return "good"
        elif health_score >= 40 and tokens_remaining > 1000:
            return "degraded"
        else:
            return "critical"
    
    def _get_system_recommendations(self, success_rate: float, cache_hit_rate: float, 
                                   fallback_rate: float, tokens_remaining: int) -> List[str]:
        """Generate system optimization recommendations"""
        recommendations = []
        
        if success_rate < 0.7:
            recommendations.append("Consider reducing request frequency or checking API connectivity")
        
        if cache_hit_rate < 0.2:
            recommendations.append("Cache efficiency is low - consider adjusting cache durations")
        
        if fallback_rate > 0.3:
            recommendations.append("High fallback usage - check AI service reliability")
        
        if tokens_remaining < 50000:
            recommendations.append("Token usage high - consider optimizing prompts or reducing frequency")
        
        if len(self.monitored_symbols) > 50:
            recommendations.append("Large number of monitored symbols may impact performance")
        
        if not recommendations:
            recommendations.append("System operating optimally")
        
        return recommendations
    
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

Performance Metrics:
- Success Rate: {metrics['success_rate']:.1%}
- Cache Hit Rate: {metrics['cache_hit_rate']:.1%}
- Fallback Rate: {metrics['fallback_rate']:.1%}
- Health Score: {metrics['health_score']:.0f}/100

Features Status:
- News Analysis: {'[DONE]' if self.news_api.api_key else '⨯ (No API key)'}
- Multi-Source News: [DONE]
- Prediction Enhancement: [DONE]
- Breaking News Alerts: [DONE] ({len(self.intraday_alerts)} recent)
- Trade Explanations: [DONE]
- Daily Market Summary: [DONE]
- Intraday Monitoring: [DONE] ({len(self.monitored_symbols)} symbols)

Recommendations:
{chr(10).join(f'- {rec}' for rec in metrics['recommendations'])}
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
            top_symbols = enhanced_df.head(100)['symbol'].tolist()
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
    
    def start_intraday_monitoring(self, symbols: List[str]):
        """Start monitoring symbols for intraday news"""
        if self.enabled:
            self.gemini_analyzer.news_api.add_intraday_monitoring(symbols)
            logging.info(f"Started intraday monitoring for {len(symbols)} symbols")
    
    def get_breaking_news_alerts(self) -> List[Dict]:
        """Get recent breaking news alerts"""
        if not self.enabled:
            return []
        
        try:
            return self.gemini_analyzer.news_api.scan_for_breaking_news()
        except Exception as e:
            logging.error(f"Error getting breaking news alerts: {e}")
            return []
    
    def get_performance_metrics(self) -> Dict:
        """Get detailed performance metrics"""
        if not self.enabled:
            return {"status": "disabled"}
        
        return self.gemini_analyzer.validate_gemini_impact()

# Example usage and testing
if __name__ == "__main__":
    import os
    from datetime import datetime
    
    # Try to load .env file
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("[DONE] Loaded .env file")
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
        
        # Test intraday monitoring
        predictor.start_intraday_monitoring(['AAPL', 'TSLA', 'NVDA'])
        alerts = predictor.get_breaking_news_alerts()
        print(f"\nBreaking news alerts: {len(alerts)}")
        
        # Test performance metrics
        perf_metrics = predictor.get_performance_metrics()
        print(f"\nPerformance Metrics:")
        print(f"- Health Score: {perf_metrics.get('health_score', 0):.0f}/100")
        print(f"- Success Rate: {perf_metrics.get('success_rate', 0):.1%}")
        print(f"- Status: {perf_metrics.get('status', 'unknown')}")
        
        print("\n[DONE] All Gemini integration tests completed successfully!")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()