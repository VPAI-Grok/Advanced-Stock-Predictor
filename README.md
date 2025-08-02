# 🚀 Advanced Stock Predictor

A comprehensive stock prediction system that combines **Technical Analysis**, **Machine Learning**, and **AI Pattern Recognition** for superior market insights.

## 📁 Project Structure

```
AdvancedStockPredictor/
├── main.py                     # Main entry point
├── README.md                   # This file
├── 
├── src/                        # Source code
│   ├── predictors/             # Core prediction engines
│   │   ├── advanced_stock_predictor.py      # ML & Technical Analysis
│   │   ├── integrated_stock_predictor.py    # Unified System
│   │   ├── gemini_hybrid_predictor.py       # AI Pattern Recognition
│   │   ├── backtest_predictions.py          # Backtesting Engine
│   │   └── unified_predictor.py             # Legacy predictor
│   └── dashboard/              # Dashboard components
│       ├── dashboard.py        # Streamlit dashboard
│       └── dashboard_config.py # Dashboard configuration
│
├── scripts/                    # Execution scripts
│   ├── run_integrated_demo.py  # Demo script
│   └── run_dashboard.py        # Dashboard launcher
│
├── data/                       # Data storage
│   ├── cache/                  # Cached market data
│   │   ├── stock_cache/        # Stock price cache
│   │   └── backtest_cache/     # Backtest result cache
│   ├── models/                 # Trained ML models
│   └── *.csv                   # Market condition files
│
├── outputs/                    # Generated outputs
│   ├── results/                # Analysis results
│   └── backtests/              # Backtest reports
│
├── docs/                       # Documentation
│   ├── README_INTEGRATED.md    # Detailed system docs
│   ├── requirements.txt        # Python dependencies
│   └── *.md                    # Other documentation
│
└── tests/                      # Test files
    ├── test_integration.py     # Integration tests
    └── test_fix.py             # Fix validation tests
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd AdvancedStockPredictor

# Install dependencies
pip install -r docs/requirements.txt
```

### 2. Running the System

#### Option A: Simple Demo (Recommended)
```bash
python main.py
```

#### Option B: Interactive Dashboard
```bash
python main.py --dashboard
```

#### Option C: Analyze Specific Stocks
```bash
python main.py --symbols AAPL MSFT GOOGL TSLA NVDA
```

## 🎯 Main Execution Files

### For Final Results - Run These:

1. **`python main.py`** - **PRIMARY ENTRY POINT**
   - Complete integrated analysis
   - ML + Technical Analysis + AI (if API key set)
   - Generates comprehensive results

2. **`python main.py --dashboard`** - **INTERACTIVE DASHBOARD**
   - Beautiful Streamlit interface
   - Real-time visualization
   - Opens at http://localhost:8501

3. **`python scripts/run_integrated_demo.py`** - **DETAILED DEMO**
   - Shows step-by-step analysis
   - Comprehensive output with explanations
   - Best for understanding the system

## ⚙️ Configuration

### Gemini AI Setup (Optional)
```bash
# Get API key from https://makersuite.google.com/app/apikey
export GEMINI_API_KEY="your_api_key_here"
```

### Without AI (ML + Technical Analysis Only)
```bash
python main.py --no-ai
```

## 📊 System Components

### 1. **Advanced Technical Analysis** 
- 35+ Technical Indicators (RSI, MACD, Bollinger Bands, etc.)
- Market regime detection
- Adaptive thresholds

### 2. **Machine Learning Ensemble**
- Random Forest, XGBoost, Neural Networks
- GPU acceleration (if available)
- Time-series validation

### 3. **AI Pattern Recognition** (Optional)
- Chart pattern identification
- News sentiment analysis
- Market context analysis

### 4. **Fusion Intelligence**
- Combines all components with weighted scoring
- Confidence-based recommendations
- Risk assessment

## 📈 Output Files

Results are saved in `outputs/results/` with timestamps:
- **JSON**: Complete analysis data
- **CSV**: Summary tables
- **Backtests**: Performance validation

## 🔧 Advanced Usage

```bash
# Analyze specific sectors
python main.py --symbols AAPL MSFT GOOGL AMZN META --top-n 5

# Dashboard only
python main.py --dashboard

# Without AI features
python main.py --no-ai

# Help and options
python main.py --help
```

## 🚨 Troubleshooting

### Common Issues:

1. **Import Errors**: 
   ```bash
   pip install -r docs/requirements.txt
   ```

2. **Missing Data**: 
   - Run analysis first to generate data
   - Check internet connection for data fetching

3. **Dashboard Won't Load**:
   ```bash
   pip install streamlit plotly
   python main.py --dashboard
   ```

## 📝 Dependencies

Key requirements (see `docs/requirements.txt` for full list):
- `yfinance` - Market data
- `pandas`, `numpy` - Data processing  
- `scikit-learn`, `xgboost` - Machine learning
- `torch` - Neural networks
- `talib` - Technical analysis
- `streamlit`, `plotly` - Dashboard
- `google-generativeai` - AI features (optional)

## 🎯 Performance Tips

- **First run**: May take 2-5 minutes to download data and train models
- **Subsequent runs**: Much faster due to caching
- **Dashboard**: Best experience with modern browser
- **AI features**: Require internet connection and API key

## ⚠️ Disclaimer

This system is for educational and research purposes. Always do your own research and consider consulting with financial advisors before making investment decisions.

## 🆘 Support

1. Check this README
2. Run `python main.py --help`
3. Review error messages for specific issues
4. Ensure all dependencies are installed

---

**Ready to start? Run:** `python main.py`