"""
AI Sentiment Analysis Configuration
Optimized settings for fresh market data and reliable AI integration
"""

import os
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class OptimizedAIConfig:
    """Optimized configuration for AI sentiment analysis"""
    
    # === AI MODEL SETTINGS ===
    model_name: str = "gemini-2.5-flash"  # Latest model
    temperature: float = 0.2  # More deterministic for market analysis
    max_output_tokens: int = 2048
    max_daily_tokens: int = 1000000  # Free tier limit
    
    # === CACHE OPTIMIZATION FOR FRESHNESS ===
    # Shorter caches for fresher sentiment during market hours
    news_cache_market_hours: int = 2 * 3600      # 2 hours during market hours
    news_cache_after_hours: int = 4 * 3600       # 4 hours after market
    breaking_news_cache: int = 30 * 60           # 30 minutes for breaking news
    intraday_monitoring_cache: int = 60 * 60     # 1 hour for intraday updates
    prediction_enhancement_cache: int = 90 * 60  # 1.5 hours for predictions
    
    # === NEWS SOURCE CONFIGURATION ===
    # Primary news sources with quality rankings
    premium_news_domains: List[str] = None
    backup_rss_feeds: List[str] = None
    news_relevance_threshold: float = 0.4  # Minimum relevance score
    max_headlines_per_symbol: int = 5
    max_symbols_per_batch: int = 15  # Increased for better coverage
    
    # === INTRADAY MONITORING ===
    enable_intraday_monitoring: bool = True
    breaking_news_scan_interval: int = 5 * 60    # 5 minutes between scans
    alert_freshness_hours: int = 2               # Only alert on news < 2 hours old
    max_monitored_symbols: int = 50              # Limit for performance
    
    # === ERROR HANDLING & RELIABILITY ===
    max_retries: int = 3
    retry_delay: float = 1.0
    fallback_to_keyword_analysis: bool = True
    enable_response_validation: bool = True
    
    # === PERFORMANCE OPTIMIZATION ===
    # Market hours for adaptive caching
    market_open_hour: int = 9   # 9 AM EST
    market_close_hour: int = 16 # 4 PM EST
    
    # Token usage optimization
    enable_token_conservation: bool = True
    priority_symbols_token_boost: bool = True  # Use more tokens for priority stocks
    
    def __post_init__(self):
        """Initialize default values"""
        if self.premium_news_domains is None:
            self.premium_news_domains = [
                'reuters.com',
                'bloomberg.com', 
                'cnbc.com',
                'marketwatch.com',
                'fool.com',
                'seekingalpha.com',
                'benzinga.com'
            ]
        
        if self.backup_rss_feeds is None:
            self.backup_rss_feeds = [
                'https://feeds.finance.yahoo.com/rss/2.0/headline',
                'https://feeds.reuters.com/reuters/companyNews',
                'https://feeds.cnbc.com/cnbc/economics'
            ]

@dataclass 
class AIPromptTemplates:
    """Optimized prompt templates for different AI analysis types"""
    
    # === NEWS SENTIMENT ANALYSIS ===
    news_sentiment_prompt: str = """
🔥 REAL-TIME MARKET SENTIMENT ANALYSIS - {current_date} {current_time}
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
- VIX Level: {vix_level}
- Market Regime: {market_regime}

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
{news_data}

DELIVER ACTIONABLE INTELLIGENCE - Focus on catalysts that WILL MOVE PRICES in next 1-5 days.
"""

    # === BREAKING NEWS ANALYSIS ===
    breaking_news_prompt: str = """
🚨 BREAKING NEWS IMPACT ANALYSIS - {session_context}

TARGET: {symbol} (${current_price})
HEADLINE: {headline}
SECTOR: {sector}
MARKET: {market_regime} regime, VIX {vix_level}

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

    # === DAILY MARKET SUMMARY ===
    market_summary_prompt: str = """
[CHART] DAILY MARKET INTELLIGENCE REPORT - {current_date} {market_hours}

Analyze TODAY'S stock predictions and CURRENT market conditions for actionable insights.

REAL-TIME Market Statistics:
- Total stocks analyzed: {total_stocks}
- Bullish signals: {bullish_signals} ({bullish_pct:.1f}%)
- Average ML confidence: {avg_confidence:.3f}
- Top performing sectors: {top_sectors}

CURRENT Market Indicators:
- VIX Level: {vix_level}
- Market Regime: {market_regime}
- Market Breadth: {market_breadth}
- Volume Trend: {volume_trend}

Provide ACTIONABLE analysis covering:
1. CURRENT Market Regime Assessment (What's happening RIGHT NOW)
2. TOP 3 IMMEDIATE Opportunities (sectors/themes for NEXT 1-5 days)
3. URGENT Risks to Monitor (threats materializing in NEXT 24-48 hours)
4. SPECIFIC Portfolio Positioning (concrete allocation percentages and timing)

Focus on CURRENT market dynamics, FRESH catalysts, and IMMEDIATE opportunities.
Be specific with percentages and actionable recommendations for the NEXT trading session.
Maximum 400 words total, professional but decisive tone.
"""

def get_optimized_config() -> OptimizedAIConfig:
    """Get optimized AI configuration"""
    return OptimizedAIConfig()

def get_prompt_templates() -> AIPromptTemplates:
    """Get optimized prompt templates"""
    return AIPromptTemplates()

def validate_api_keys() -> dict:
    """Validate required API keys and return status"""
    status = {}
    
    # Check Gemini API key
    gemini_key = os.getenv('GEMINI_API_KEY')
    status['gemini'] = {
        'available': bool(gemini_key),
        'key_length': len(gemini_key) if gemini_key else 0,
        'status': 'configured' if gemini_key else 'missing'
    }
    
    # Check News API key (optional)
    news_key = os.getenv('NEWS_API_KEY')
    status['news_api'] = {
        'available': bool(news_key),
        'key_length': len(news_key) if news_key else 0,
        'status': 'configured' if news_key else 'missing (will use fallback)'
    }
    
    return status

def get_market_session_info() -> dict:
    """Get current market session information"""
    from datetime import datetime
    
    now = datetime.now()
    hour = now.hour
    weekday = now.weekday()
    
    is_market_hours = 9 <= hour <= 16 and weekday < 5
    is_weekday = weekday < 5
    
    if is_market_hours:
        session = "LIVE_TRADING"
    elif is_weekday and (hour < 9 or hour > 16):
        session = "PRE_POST_MARKET"
    else:
        session = "WEEKEND_CLOSED"
    
    return {
        'session': session,
        'is_market_hours': is_market_hours,
        'is_weekday': is_weekday,
        'hour': hour,
        'recommended_cache': 2 * 3600 if is_market_hours else 4 * 3600
    }

if __name__ == "__main__":
    """Test configuration"""
    print("=== AI SENTIMENT CONFIGURATION TEST ===")
    
    # Test configuration
    config = get_optimized_config()
    print(f"[DONE] Model: {config.model_name}")
    print(f"[DONE] Market hours cache: {config.news_cache_market_hours/3600:.1f} hours")
    print(f"[DONE] After hours cache: {config.news_cache_after_hours/3600:.1f} hours")
    print(f"[DONE] Breaking news cache: {config.breaking_news_cache/60:.0f} minutes")
    
    # Test API keys
    print("\n=== API KEY STATUS ===")
    api_status = validate_api_keys()
    for service, status in api_status.items():
        icon = "[DONE]" if status['available'] else "⨯"
        print(f"{icon} {service.upper()}: {status['status']}")
    
    # Test market session
    print("\n=== MARKET SESSION INFO ===")
    session_info = get_market_session_info()
    print(f"Session: {session_info['session']}")
    print(f"Market Hours: {session_info['is_market_hours']}")
    print(f"Recommended Cache: {session_info['recommended_cache']/3600:.1f} hours")
    
    print("\n[DONE] Configuration test completed successfully!")