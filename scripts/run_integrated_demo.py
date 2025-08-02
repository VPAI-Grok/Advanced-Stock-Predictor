#!/usr/bin/env python3
"""
Integrated Stock Predictor - Demonstration Script
Shows the complete unified prediction engine in action
"""

import os
import sys
from datetime import datetime

def main():
    """Run the integrated stock prediction demo"""
    
    print("🚀 INTEGRATED STOCK PREDICTION ENGINE DEMO")
    print("=" * 60)
    print("This system combines:")
    print("• 📊 Advanced Technical Analysis (35+ indicators)")
    print("• 🤖 ML Ensemble (Random Forest, XGBoost, Neural Networks)")
    print("• 🧠 Gemini 2.5 Flash Pattern Recognition")
    print("• 📈 Comprehensive Backtesting")
    print("• 🔮 Fusion Intelligence Scoring")
    print("=" * 60)
    
    # Check for Gemini API key
    gemini_api_key = os.getenv('GEMINI_API_KEY')
    if not gemini_api_key:
        print("\n⚠️  GEMINI API KEY SETUP:")
        print("To enable AI pattern recognition, set your Gemini API key:")
        print("export GEMINI_API_KEY='your_api_key_here'")
        print("\nContinuing with ML and Technical Analysis only...")
        gemini_enabled = False
    else:
        print("✅ Gemini API key detected - AI enhancement enabled")
        gemini_enabled = True
    
    # Import the integrated predictor
    try:
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'predictors'))
        from integrated_stock_predictor import IntegratedStockPredictor, IntegratedConfig
        print("✅ Integrated predictor loaded successfully")
    except ImportError as e:
        print(f"❌ Error importing integrated predictor: {e}")
        print("Make sure all required files are in the same directory")
        return
    
    # Demo configuration
    demo_symbols = [
        # Tech giants
        "AAPL", "MSFT", "GOOGL", "AMZN", "META",
        # Finance 
        "JPM", "BAC", "WFC", "GS", "MS",
        # Consumer
        "TSLA", "NVDA", "AMD", "NFLX", "COST",
        # Healthcare
        "JNJ", "PFE", "ABBV", "MRK", "UNH"
    ]
    
    print(f"\n🎯 Demo analyzing {len(demo_symbols)} popular stocks:")
    print(", ".join(demo_symbols))
    
    # Initialize the integrated predictor
    print(f"\n⚙️  Initializing Integrated Prediction Engine...")
    predictor = IntegratedStockPredictor(gemini_api_key=gemini_api_key)
    
    # Run comprehensive analysis
    print("\n🔍 Starting comprehensive analysis...")
    print("This may take 2-5 minutes depending on system performance...")
    
    try:
        print("\n🔧 DEBUG: Starting prediction process...")
        results = predictor.predict_comprehensive(demo_symbols)
        
        if not results:
            print("⚠️ No results returned from prediction system")
            return None
            
        print(f"✅ Analysis completed - {len(results.get('enhanced_predictions', []))} results obtained")
        
        # Display results
        print(f"\n📊 Displaying comprehensive results...")
        predictor.display_comprehensive_results(results, top_n=10)
        
        # Show summary statistics
        if results.get('enhanced_predictions'):
            predictions = results['enhanced_predictions']
            
            print(f"\n📈 ANALYSIS SUMMARY:")
            print("=" * 50)
            print(f"Total stocks analyzed: {len(predictions)}")
            
            if gemini_enabled:
                high_confidence_count = sum(1 for p in predictions if p.get('confidence', 0) > 0.7)
                print(f"High confidence predictions: {high_confidence_count}")
                
                strong_buy_count = sum(1 for p in predictions if p.get('recommendation') == 'STRONG_BUY')
                buy_count = sum(1 for p in predictions if p.get('recommendation') == 'BUY')
                print(f"Strong Buy signals: {strong_buy_count}")
                print(f"Buy signals: {buy_count}")
            else:
                high_prob_count = sum(1 for p in predictions if p.get('ml_probability', 0) > 0.7)
                print(f"High ML probability (>70%): {high_prob_count}")
            
            # Top performer
            if predictions:
                top_stock = predictions[0]
                print(f"\nTop recommendation: {top_stock.get('symbol', 'N/A')}")
                if gemini_enabled and 'fusion_analysis' in top_stock:
                    fusion = top_stock.get('fusion_analysis', {})
                    print(f"  • Fusion Score: {fusion.get('fusion_score', 0):.3f}")
                    print(f"  • Confidence: {fusion.get('confidence', 0):.3f}")
                    print(f"  • Recommendation: {fusion.get('recommendation', 'N/A')}")
                else:
                    print(f"  • ML Probability: {top_stock.get('ml_probability', 0):.3f}")
        
        # Show file locations
        print(f"\n💾 SAVED FILES:")
        print(f"Detailed results saved in: {IntegratedConfig.RESULTS_DIR}/")
        
        if os.path.exists(IntegratedConfig.RESULTS_DIR):
            files = [f for f in os.listdir(IntegratedConfig.RESULTS_DIR) if f.endswith('.json')]
            if files:
                latest_file = max(files)
                print(f"Latest analysis: {latest_file}")
        
        print(f"\n✅ Demo completed successfully!")
        print(f"Analysis duration: {results.get('analysis_duration', 0):.1f} seconds")
        
        # Usage suggestions
        print(f"\n💡 NEXT STEPS:")
        print("1. Review the detailed JSON results for complete analysis")
        print("2. Set up Gemini API key for AI pattern recognition" if not gemini_enabled else "2. Try with different stock symbols")
        print("3. Modify IntegratedConfig for custom analysis parameters")
        print("4. Use backtesting results to validate strategy performance")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        print(f"Error type: {type(e).__name__}")
        
        # Print the full traceback for debugging
        import traceback
        print(f"\nFull error traceback:")
        traceback.print_exc()
        
        print("\nTroubleshooting:")
        print("1. Check internet connection for data fetching")
        print("2. Ensure all required packages are installed") 
        print("3. Verify API keys are correctly set")
        print("4. Check the error traceback above for specific issues")
        return None

def check_requirements():
    """Check if required packages are installed"""
    required_packages = [
        'yfinance', 'pandas', 'numpy', 'sklearn', 
        'xgboost', 'torch', 'talib', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing required packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    
    return True

if __name__ == "__main__":
    print("🔍 Checking requirements...")
    
    if not check_requirements():
        print("Please install missing packages and try again")
        sys.exit(1)
    
    print("✅ All requirements satisfied")
    
    # Run the demo
    results = main()
    
    if results:
        print(f"\n🎉 Demo completed successfully!")
    else:
        print(f"\n⚠️  Demo encountered issues - check error messages above")