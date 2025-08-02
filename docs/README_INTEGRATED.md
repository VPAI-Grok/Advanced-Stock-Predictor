# Integrated Stock Prediction Engine

A comprehensive stock prediction system that combines **Technical Analysis**, **Machine Learning**, and **AI Pattern Recognition** for superior market insights.

## 🚀 System Overview

This integrated system unifies three powerful prediction approaches:

### 1. **Advanced Technical Analysis** (`advanced_stock_predictor.py`)
- **35+ Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, OBV, etc.
- **ML Ensemble**: Random Forest, XGBoost, Neural Networks
- **Market Regime Analysis**: Bull/Bear/Neutral market detection
- **Adaptive Thresholds**: Dynamic adjustment based on market conditions

### 2. **Gemini AI Pattern Recognition** (`gemini_hybrid_predictor.py`)
- **News Sentiment Analysis**: Real-time market sentiment
- **Pattern Recognition**: Complex chart pattern identification
- **Market Context Analysis**: Multi-timeframe confluence
- **Risk Assessment**: AI-powered risk factor identification

### 3. **Fusion Intelligence Engine** (`integrated_stock_predictor.py`)
- **Unified Scoring**: Combines all prediction components
- **Confidence Metrics**: Agreement-based confidence calculation
- **Smart Recommendations**: STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL
- **Comprehensive Backtesting**: Historical performance validation

## 📊 Key Features

✅ **Multi-Component Analysis**
- ML ensemble predictions (40% weight)
- Technical indicator signals (30% weight)  
- AI pattern recognition (20% weight)
- Market sentiment analysis (10% weight)

✅ **Advanced Pattern Recognition**
- Chart pattern identification (triangles, flags, head & shoulders)
- Volume confirmation analysis
- Support/resistance level detection
- Momentum divergence identification

✅ **Comprehensive Backtesting**
- Historical performance validation
- Risk-adjusted returns (Sharpe ratio)
- Maximum drawdown analysis
- Win rate statistics

✅ **Intelligent Risk Management**
- Dynamic risk factor assessment
- Market regime-based adjustments
- Volatility-aware thresholds
- Position sizing recommendations

## 🛠 Installation & Setup

### Prerequisites
```bash
pip install yfinance pandas numpy scikit-learn xgboost torch talib matplotlib seaborn tqdm joblib google-generativeai requests
```

### Gemini API Setup
1. Get your Gemini API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Set environment variable:
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### File Structure
```
AdvancedStockPredictor/
├── integrated_stock_predictor.py      # Main integrated system
├── advanced_stock_predictor.py        # Technical analysis & ML
├── gemini_hybrid_predictor.py         # AI pattern recognition
├── backtest_predictions.py            # Backtesting engine
├── run_integrated_demo.py             # Demo script
└── integrated_results/                # Output directory
```

## 🎯 Usage

### Quick Start Demo
```bash
python run_integrated_demo.py
```

### Custom Analysis
```python
from integrated_stock_predictor import IntegratedStockPredictor

# Initialize with Gemini API key
predictor = IntegratedStockPredictor(gemini_api_key="your_key")

# Analyze specific stocks
symbols = ["AAPL", "MSFT", "GOOGL", "TSLA", "NVDA"]
results = predictor.predict_comprehensive(symbols)

# Display results
predictor.display_comprehensive_results(results, top_n=10)
```

### Command Line Usage
```bash
# Full analysis with AI
python integrated_stock_predictor.py --gemini-api-key "your_key"

# Specific symbols
python integrated_stock_predictor.py --symbols AAPL MSFT GOOGL --top-n 5

# Without backtesting (faster)
python integrated_stock_predictor.py --disable-backtesting
```

## 📈 Output Example

```
🚀 INTEGRATED STOCK PREDICTION RESULTS
Analysis completed in 127.3 seconds
Symbols analyzed: 20
Gemini AI: ✅ Enabled
================================================================================

🌍 MARKET CONTEXT:
--------------------------------------------------
Market Regime: BULLISH
Volatility Level: NORMAL
Adaptive Threshold: 0.018

📊 TOP 10 PREDICTIONS:
================================================================================
Rank Symbol   ML Prob  Fusion Score Confidence Recommendation Pattern         Sentiment 
1    NVDA     0.847    0.834        0.891      STRONG_BUY     ascending_tri   bullish   
2    AMD      0.792    0.798        0.845      STRONG_BUY     bull_flag       bullish   
3    AAPL     0.751    0.743        0.782      BUY            cup_handle      neutral   
4    MSFT     0.734    0.721        0.756      BUY            triangle        bullish   
5    GOOGL    0.698    0.682        0.701      BUY            breakout        neutral   

🔍 DETAILED ANALYSIS - TOP 5:
================================================================================

#1. NVDA - Detailed Analysis:
------------------------------------------------------------
ML Probability: 0.847
Fusion Score: 0.834
Confidence: 0.891
Recommendation: STRONG_BUY
Component Scores:
  • ML: 0.847
  • Technical: 0.825
  • Pattern: 0.892
  • Sentiment: 0.741
Pattern Analysis:
  • Type: ascending_triangle
  • Strength: strong
  • Breakout Probability: 0.89
  • Reasoning: Clear ascending triangle with volume confirmation
Sentiment Analysis:
  • Score: 0.74
  • Signal: bullish
  • Impact: 8/10
  • Reasoning: Strong earnings beat expectations driving momentum

📈 BACKTESTING SUMMARY:
--------------------------------------------------
Total Return: 12.4%
Sharpe Ratio: 1.67
Max Drawdown: -3.2%
Win Rate: 78.3%
```

## ⚙️ Configuration

### Fusion Weights (IntegratedConfig)
```python
ML_WEIGHT: float = 0.40              # ML ensemble weight
TECHNICAL_WEIGHT: float = 0.30       # Technical indicator weight  
GEMINI_PATTERN_WEIGHT: float = 0.20  # Pattern analysis weight
GEMINI_CONTEXT_WEIGHT: float = 0.10  # Sentiment analysis weight
```

### Thresholds
```python
FUSION_CONFIDENCE_THRESHOLD: float = 0.65  # Minimum for BUY/SELL
HIGH_CONFIDENCE_THRESHOLD: float = 0.75    # For STRONG_BUY/STRONG_SELL
```

### Processing Limits
```python
MAX_STOCKS_FOR_GEMINI: int = 25           # Limit AI analysis
PATTERN_ANALYSIS_BATCH_SIZE: int = 10     # Batch processing size
```

## 🧠 AI Pattern Recognition Features

### Technical Pattern Detection
- **Chart Patterns**: Triangles, flags, head & shoulders, cups & handles
- **Trend Analysis**: Multi-timeframe trend confirmation
- **Volume Patterns**: Volume surge/divergence detection
- **Support/Resistance**: Dynamic level identification

### Market Context Analysis
- **Sentiment Scoring**: News-based sentiment analysis (-1 to +1)
- **Impact Assessment**: Market-moving event identification (1-10 scale)
- **Risk Factors**: Automated risk factor detection
- **Trade Signals**: Bullish/Neutral/Bearish recommendations

### Confluence Analysis
- **Multi-Indicator Agreement**: Cross-validation of signals
- **Timeframe Alignment**: Short/medium/long-term trend agreement
- **Volume Confirmation**: Volume pattern validation
- **Momentum Divergence**: Early reversal signal detection

## 📊 Backtesting Features

### Performance Metrics
- **Total Return**: Absolute performance measurement
- **Sharpe Ratio**: Risk-adjusted return calculation
- **Maximum Drawdown**: Worst-case loss scenario
- **Win Rate**: Percentage of profitable trades

### Risk Analysis
- **Volatility Assessment**: Standard deviation of returns
- **Beta Analysis**: Market correlation measurement
- **Value at Risk (VaR)**: Potential loss estimation
- **Expected Shortfall**: Tail risk measurement

## 🔧 Advanced Usage

### Custom Symbol Lists
```python
# Tech focus
tech_symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA"]

# Financial sector
finance_symbols = ["JPM", "BAC", "WFC", "GS", "MS", "C", "BRK-B"]

# Run analysis
results = predictor.predict_comprehensive(tech_symbols)
```

### Integration with Trading Systems
```python
# Get high-confidence recommendations
high_confidence_stocks = [
    pred for pred in results['enhanced_predictions'] 
    if pred.get('confidence', 0) > 0.8 and pred.get('recommendation') in ['STRONG_BUY', 'BUY']
]

# Portfolio optimization
for stock in high_confidence_stocks[:5]:  # Top 5
    symbol = stock['symbol']
    confidence = stock['confidence']
    fusion_score = stock['final_score']
    
    # Calculate position size based on confidence
    position_size = min(0.2, confidence * 0.25)  # Max 20% per position
    print(f"{symbol}: {position_size*100:.1f}% allocation")
```

### Real-time Monitoring
```python
import schedule
import time

def run_analysis():
    results = predictor.predict_comprehensive(your_watchlist)
    # Process results, send alerts, etc.

# Schedule analysis
schedule.every(4).hours.do(run_analysis)  # Every 4 hours

while True:
    schedule.run_pending()
    time.sleep(60)
```

## 📝 Output Files

### JSON Results (`integrated_results/`)
```json
{
  "timestamp": "2024-08-02T10:30:00",
  "analysis_duration": 127.3,
  "enhanced_predictions": [...],
  "backtest_results": {...},
  "market_context": {...}
}
```

### CSV Exports
- Prediction summaries
- Technical indicator data
- Backtesting results
- Performance metrics

## 🚀 Performance Tips

### Speed Optimization
- Use `--disable-backtesting` for faster analysis
- Limit symbols for Gemini analysis
- Cache data between runs
- Use concurrent processing

### Accuracy Improvement
- Enable all AI features with Gemini API
- Use market context for regime-aware analysis
- Combine multiple timeframes
- Validate with backtesting

### Resource Management
- Monitor Gemini API usage (free tier: 1M tokens/day)
- Use caching for repeated analysis
- Optimize batch sizes for your system
- Consider GPU acceleration for neural networks

## 🤝 Contributing

This system is designed to be modular and extensible:

1. **Technical Indicators**: Add new indicators in `TechnicalIndicators` class
2. **ML Models**: Extend `MLPredictor` with new algorithms
3. **AI Patterns**: Enhance `GeminiPatternAnalyzer` prompts
4. **Fusion Logic**: Modify `FusionIntelligenceEngine` scoring

## 📞 Support

For issues or questions:
1. Check the demo script: `python run_integrated_demo.py`
2. Review error messages and logs
3. Ensure all dependencies are installed
4. Verify API keys are properly set

## 🔮 Future Enhancements

- **Real-time data streaming**
- **Options analysis integration**
- **Crypto market support**
- **Portfolio optimization**
- **Risk management automation**
- **Mobile app interface**

---

**⚠️ Disclaimer**: This system is for educational and research purposes. Always do your own research and consider consulting with financial advisors before making investment decisions. Past performance does not guarantee future results.