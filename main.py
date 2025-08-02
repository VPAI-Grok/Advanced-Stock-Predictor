#!/usr/bin/env python3
"""
🚀 Advanced Stock Predictor - Main Entry Point
Run the complete integrated stock prediction and analysis system

Usage:
    python main.py                          # Run demo with default settings
    python main.py --dashboard              # Launch dashboard only
    python main.py --symbols AAPL MSFT      # Analyze specific symbols
    python main.py --help                   # Show help
"""

import os
import sys
import argparse
from pathlib import Path

# Add source directories to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src" / "predictors"))
sys.path.insert(0, str(project_root / "src" / "dashboard"))
sys.path.insert(0, str(project_root / "scripts"))

def main():
    """Main entry point for the stock prediction system"""
    
    parser = argparse.ArgumentParser(
        description="Advanced Stock Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Run integrated demo
  python main.py --dashboard                  # Launch dashboard
  python main.py --symbols AAPL MSFT GOOGL   # Analyze specific stocks
  python main.py --demo --no-ai               # Run demo without AI features
        """
    )
    
    parser.add_argument(
        '--dashboard', '-d',
        action='store_true',
        help='Launch the interactive dashboard'
    )
    
    parser.add_argument(
        '--symbols', '-s',
        nargs='+',
        help='Stock symbols to analyze (e.g., AAPL MSFT GOOGL)'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        default=True,
        help='Run the integrated demo (default)'
    )
    
    parser.add_argument(
        '--no-ai',
        action='store_true',
        help='Disable AI features (use ML and technical analysis only)'
    )
    
    parser.add_argument(
        '--top-n',
        type=int,
        default=10,
        help='Number of top results to display (default: 10)'
    )
    
    args = parser.parse_args()
    
    print("🚀 ADVANCED STOCK PREDICTION SYSTEM")
    print("=" * 60)
    
    if args.dashboard:
        print("🎯 Launching Dashboard...")
        launch_dashboard()
    elif args.symbols:
        print(f"🎯 Analyzing symbols: {', '.join(args.symbols)}")
        run_custom_analysis(args.symbols, args.no_ai, args.top_n)
    else:
        print("🎯 Running Integrated Demo...")
        run_demo()

def launch_dashboard():
    """Launch the Streamlit dashboard"""
    try:
        import subprocess
        dashboard_path = project_root / "src" / "dashboard" / "dashboard.py"
        
        if not dashboard_path.exists():
            print("❌ Dashboard file not found!")
            return
            
        print("🚀 Starting dashboard server...")
        print("📈 Dashboard will open at: http://localhost:8501")
        print("⏹️  Press Ctrl+C to stop")
        
        cmd = [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_path),
            "--server.address", "localhost",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ]
        
        subprocess.run(cmd)
        
    except Exception as e:
        print(f"❌ Error launching dashboard: {e}")

def run_demo():
    """Run the integrated demo"""
    try:
        # Import and run the demo
        from run_integrated_demo import main as demo_main
        demo_main()
    except Exception as e:
        print(f"❌ Error running demo: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -r docs/requirements.txt")

def run_custom_analysis(symbols, no_ai=False, top_n=10):
    """Run analysis on custom symbols"""
    try:
        from integrated_stock_predictor import IntegratedStockPredictor
        
        # Set API key if available and AI not disabled
        gemini_api_key = None if no_ai else os.getenv('GEMINI_API_KEY')
        
        if not gemini_api_key and not no_ai:
            print("⚠️  No Gemini API key found. Running without AI features.")
            print("Set GEMINI_API_KEY environment variable to enable AI.")
        
        print(f"\n🔍 Initializing predictor...")
        predictor = IntegratedStockPredictor(gemini_api_key=gemini_api_key)
        
        print(f"📊 Analyzing {len(symbols)} symbols...")
        results = predictor.predict_comprehensive(symbols)
        
        if results:
            print(f"\n✅ Analysis completed!")
            predictor.display_comprehensive_results(results, top_n=top_n)
        else:
            print("❌ Analysis failed - no results returned")
            
    except Exception as e:
        print(f"❌ Error in custom analysis: {e}")

if __name__ == "__main__":
    main()