#!/usr/bin/env python3
"""
Integration Test Script
Validates that all components work together correctly
"""

import os
import sys
import traceback
from datetime import datetime

def test_imports():
    """Test that all required modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        # Test basic imports
        import pandas as pd
        import numpy as np
        import yfinance as yf
        print("✅ Basic packages imported successfully")
        
        # Test advanced imports
        import sklearn
        import xgboost as xgb
        import torch
        print("✅ ML packages imported successfully")
        
        # Test TA-Lib
        import talib
        print("✅ TA-Lib imported successfully")
        
        # Test optional Gemini
        try:
            import google.generativeai as genai
            print("✅ Gemini API available")
            gemini_available = True
        except ImportError:
            print("⚠️ Gemini API not available (install google-generativeai)")
            gemini_available = False
        
        return True, gemini_available
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False, False

def test_data_fetching():
    """Test data fetching functionality"""
    print("\n📊 Testing data fetching...")
    
    try:
        import yfinance as yf
        
        # Test fetching a simple stock
        ticker = yf.Ticker("AAPL")
        data = ticker.history(period="5d")
        
        if len(data) > 0:
            print(f"✅ Successfully fetched {len(data)} days of AAPL data")
            return True
        else:
            print("❌ No data returned")
            return False
            
    except Exception as e:
        print(f"❌ Data fetching error: {e}")
        return False

def test_technical_indicators():
    """Test technical indicators calculation"""
    print("\n📈 Testing technical indicators...")
    
    try:
        import yfinance as yf
        import talib
        import pandas as pd
        import numpy as np
        
        # Fetch sample data
        ticker = yf.Ticker("AAPL")
        data = ticker.history(period="1mo")  # 1 month for sufficient data
        
        if len(data) < 20:
            print("⚠️ Insufficient data for technical indicators")
            return False
        
        # Test basic indicators
        high = data['High'].values.astype(np.float64)
        low = data['Low'].values.astype(np.float64)
        close = data['Close'].values.astype(np.float64)
        volume = data['Volume'].values.astype(np.float64)
        
        # Calculate indicators
        rsi = talib.RSI(close, timeperiod=14)
        sma = talib.SMA(close, timeperiod=10)
        macd, macd_signal, macd_hist = talib.MACD(close)
        bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20)
        
        # Check if indicators have valid values (not all NaN)
        indicators_valid = (
            not np.all(np.isnan(rsi[-5:])) and
            not np.all(np.isnan(sma[-5:])) and
            not np.all(np.isnan(macd[-5:]))
        )
        
        if indicators_valid:
            print(f"✅ Technical indicators calculated successfully")
            print(f"   RSI (last): {rsi[-1]:.2f}")
            print(f"   SMA-10 (last): {sma[-1]:.2f}")
            print(f"   MACD (last): {macd[-1]:.4f}")
            return True
        else:
            print("❌ Technical indicators returned invalid values")
            return False
            
    except Exception as e:
        print(f"❌ Technical indicators error: {e}")
        return False

def test_ml_components():
    """Test ML components"""
    print("\n🤖 Testing ML components...")
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        import xgboost as xgb
        import torch
        import torch.nn as nn
        
        # Test basic model creation
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        scaler = StandardScaler()
        xgb_model = xgb.XGBClassifier(n_estimators=10, random_state=42)
        
        # Test PyTorch
        torch.manual_seed(42)
        simple_net = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 2),
            nn.Softmax(dim=1)
        )
        
        print("✅ ML components initialized successfully")
        print(f"   PyTorch device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
        return True
        
    except Exception as e:
        print(f"❌ ML components error: {e}")
        return False

def test_integrated_system():
    """Test the integrated system import and basic functionality"""
    print("\n🚀 Testing integrated system...")
    
    try:
        # Test importing the integrated system
        from integrated_stock_predictor import (
            IntegratedStockPredictor, 
            FusionIntelligenceEngine,
            GeminiPatternAnalyzer,
            IntegratedConfig
        )
        print("✅ Integrated system imported successfully")
        
        # Test configuration
        config = IntegratedConfig()
        print(f"✅ Configuration loaded: Fusion threshold = {config.FUSION_CONFIDENCE_THRESHOLD}")
        
        # Test initialization without Gemini (safe test)
        predictor = IntegratedStockPredictor(gemini_api_key=None)
        print("✅ Integrated predictor initialized (without Gemini)")
        
        return True
        
    except Exception as e:
        print(f"❌ Integrated system error: {e}")
        print(f"Full traceback: {traceback.format_exc()}")
        return False

def test_gemini_integration():
    """Test Gemini integration if API key is available"""
    print("\n🧠 Testing Gemini integration...")
    
    gemini_api_key = os.getenv('GEMINI_API_KEY')
    if not gemini_api_key:
        print("⚠️ No Gemini API key found - skipping Gemini tests")
        print("   Set GEMINI_API_KEY environment variable to test AI features")
        return True  # Not a failure, just skipped
    
    try:
        from integrated_stock_predictor import IntegratedStockPredictor
        
        # Test initialization with Gemini
        predictor = IntegratedStockPredictor(gemini_api_key=gemini_api_key)
        
        if predictor.gemini_predictor is not None:
            print("✅ Gemini integration initialized successfully")
            return True
        else:
            print("⚠️ Gemini predictor not initialized properly")
            return False
            
    except Exception as e:
        print(f"❌ Gemini integration error: {e}")
        return False

def run_comprehensive_test():
    """Run all tests and provide summary"""
    print("🔬 INTEGRATED STOCK PREDICTOR - SYSTEM TEST")
    print("=" * 60)
    print(f"Test started at: {datetime.now()}")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Data Fetching Test", test_data_fetching),
        ("Technical Indicators Test", test_technical_indicators),
        ("ML Components Test", test_ml_components),
        ("Integrated System Test", test_integrated_system),
        ("Gemini Integration Test", test_gemini_integration),
    ]
    
    results = {}
    gemini_available = False
    
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        
        try:
            if test_name == "Import Test":
                result, gemini_available = test_func()
            else:
                result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*60}")
    print("📋 TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed! The integrated system is ready to use.")
        print("\n🚀 Quick start:")
        print("   python run_integrated_demo.py")
    else:
        print(f"\n⚠️ {total-passed} test(s) failed. Please resolve issues before using the system.")
        print("\n🔧 Common solutions:")
        print("   • Install missing packages: pip install -r requirements.txt")
        print("   • Check internet connection for data fetching")
        print("   • Verify TA-Lib installation")
        if not gemini_available:
            print("   • Install Gemini support: pip install google-generativeai")
    
    # System info
    print(f"\n💻 System Information:")
    print(f"   Python version: {sys.version.split()[0]}")
    print(f"   Platform: {sys.platform}")
    print(f"   Gemini available: {'Yes' if gemini_available else 'No'}")
    
    return passed == total

if __name__ == "__main__":
    success = run_comprehensive_test()
    sys.exit(0 if success else 1)