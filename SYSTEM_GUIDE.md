# 📁 System Guide - Essential Files

## 🚀 Launch Scripts (What You Need)
- **`launch_production.py`** - Complete automated workflow (RECOMMENDED)
- **`launch_simple_dashboard.py`** - Launch user-friendly dashboard only  
- **`main.py`** - Generate predictions and AI analysis

## 📊 Core System Files
- **`README.md`** - Full documentation and instructions
- **`requirements.txt`** - Required Python packages
- **`gemini_config.py`** - AI sentiment configuration

## 🗂️ Important Directories

### `/src/` - Source Code
- **`/dashboard/`** - Dashboard interfaces
  - `simple_dashboard.py` - User-friendly dashboard
  - `dashboard.py` - Advanced technical dashboard
- **`/predictors/`** - AI prediction engines
  - `integrated_stock_predictor.py` - Main prediction system
  - `advanced_stock_predictor.py` - ML & technical analysis
  - `gemini_hybrid_predictor.py` - AI sentiment analysis
- **`/utils/`** - Utility functions and tools

### `/outputs/` - Results & Analysis
- **`/predictions/`** - Stock predictions (CSV files)
- **`/results/`** - AI analysis and insights (JSON files)
- **`/kelly/`** - Position sizing recommendations
- **`/market_conditions/`** - Market state analysis

### Other Directories
- **`/stock_cache/`** - Cached price data (faster runs)
- **`/data/`** - Models and factor analysis cache
- **`/venv/`** - Python virtual environment (optional)

## 🎯 What Each File Does

### For Normal Users:
1. **`launch_production.py`** - Run this for complete system
2. **`README.md`** - Read this for instructions
3. **`requirements.txt`** - Install packages: `pip install -r requirements.txt`

### Output Files You'll See:
- **`all_predictions_YYYYMMDD_HHMMSS.csv`** - Stock predictions
- **`integrated_analysis_YYYYMMDD_HHMMSS.json`** - AI insights
- **`kelly_positions_YYYYMMDD_HHMMSS.csv`** - Position sizing

## 🧹 File Management

### Keep These Files:
- All `/src/` files - Core system code
- `main.py`, `launch_*.py` - Launch scripts  
- `README.md`, `requirements.txt` - Documentation
- Recent files in `/outputs/` - Your analysis results
- `/stock_cache/` - Speeds up future runs

### Safe to Delete:
- Old prediction files (older than 1 week)
- `/venv/` if not using virtual environment
- Cache files if running low on space

## 🚨 Don't Delete:
- Anything in `/src/` directory
- Main launch scripts
- `requirements.txt`
- Recent output files (current week)

---

**💡 Quick Start Reminder:**
```bash
pip install -r requirements.txt
python launch_production.py
```

This will run everything automatically!