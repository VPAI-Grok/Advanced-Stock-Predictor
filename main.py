#!/usr/bin/env python3
"""
🚀 Advanced Stock Predictor - Unified System
Complete integrated stock prediction and analysis platform

Usage:
    python main.py                          # Run analysis and launch dashboard
    python main.py --analysis-only          # Run analysis only
    python main.py --dashboard-only         # Launch dashboard only
    python main.py --symbols AAPL MSFT      # Analyze specific symbols
"""

import os
import sys
import argparse
import subprocess
import threading
import time
from pathlib import Path

# Add source directories to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src" / "predictors"))
sys.path.insert(0, str(project_root / "src" / "dashboard"))
sys.path.insert(0, str(project_root / "src" / "utils"))

def check_gpu_support():
    """Checks for PyTorch CUDA support and prints status."""
    print("\n" + "="*60)
    print("CHECKING GPU SUPPORT (CUDA)")
    try:
        import torch
        if torch.cuda.is_available():
            print("[OK] CUDA is available. Deep learning models will run on the GPU.")
            print(f"   GPU Device: {torch.cuda.get_device_name(0)}")
        else:
            print("[INFO] CUDA is not available. Deep learning models will run on the CPU.")
            print("   For faster performance, consider installing PyTorch with CUDA support.")
    except ImportError:
        print("[INFO] PyTorch is not installed. Cannot check for GPU support.")
    except Exception as e:
        print(f"[ERROR] Error checking GPU support: {e}")
    print("="*60 + "\n")

def get_top_100_stocks():
    """Get the top 100 stocks by market cap"""
    return [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK.B', 'UNH', 'JNJ',
        'V', 'XOM', 'PG', 'MA', 'JPM', 'HD', 'CVX', 'ABBV', 'LLY', 'PFE',
        'KO', 'AVGO', 'PEP', 'TMO', 'COST', 'WMT', 'BAC', 'MRK', 'CSCO', 'ACN',
        'ABT', 'DHR', 'VZ', 'ADBE', 'NFLX', 'CRM', 'NKE', 'TXN', 'LIN', 'ORCL',
        'WFC', 'UPS', 'RTX', 'PM', 'QCOM', 'HON', 'T', 'SPGI', 'UNP', 'LOW',
        'AMD', 'IBM', 'SBUX', 'AMGN', 'ELV', 'INTU', 'GE', 'CAT', 'BLK', 'AXP',
        'BKNG', 'DE', 'MDT', 'GILD', 'CVS', 'MMM', 'TJX', 'AMT', 'ISRG', 'PYPL',
        'MO', 'SYK', 'TMUS', 'ZTS', 'ADP', 'C', 'PLD', 'MDLZ', 'AON', 'CB',
        'CL', 'DUK', 'SO', 'EQIX', 'ITW', 'NOC', 'BSX', 'FDX', 'WM', 'CCI',
        'LRCX', 'REGN', 'SHW', 'GD', 'ICE', 'MMC', 'PNC', 'FCX', 'NSC', 'USB'
    ]

def run_stock_analysis(symbols=None, no_ai=False):
    """Run comprehensive stock analysis"""
    try:
        from integrated_stock_predictor import IntegratedStockPredictor
        
        if symbols is None:
            symbols = get_top_100_stocks()
            print(f"[ANALYSIS] Analyzing top {len(symbols)} stocks by market cap...")
        else:
            print(f"[ANALYSIS] Analyzing {len(symbols)} specified symbols...")
        
        # Set API key if available and AI not disabled
        gemini_api_key = None if no_ai else os.getenv('GEMINI_API_KEY')
        
        print(f"[INIT] Initializing predictor...")
        predictor = IntegratedStockPredictor(gemini_api_key=gemini_api_key)
        
        print(f"[RUNNING] Running comprehensive analysis on {len(symbols)} stocks...")
        results = predictor.predict_comprehensive(symbols)
        
        if results:
            print(f"[SUCCESS] Analysis completed successfully!")
            print(f"[SAVED] Results saved to outputs/results/ directory")
            # Display all results, not limited to 10
            predictor.display_comprehensive_results(results, top_n=len(symbols))
            return True
        else:
            print("[ERROR] Analysis failed - no results returned")
            return False
            
    except Exception as e:
        print(f"[ERROR] Error in stock analysis: {e}")
        return False

def launch_unified_dashboard():
    """Launch the unified dashboard that shows all analyzed stocks"""
    try:
        dashboard_path = project_root / "src" / "dashboard" / "dashboard.py"
        
        if not dashboard_path.exists():
            print("[ERROR] Dashboard file not found!")
            return False
            
        print("[DASHBOARD] Starting unified dashboard server...")
        print("[INFO] Dashboard will display ALL analyzed stocks")
        print("[URL] Dashboard available at: http://localhost:8501")
        print("[CTRL] Press Ctrl+C to stop")
        
        cmd = [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_path),
            "--server.address", "localhost",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false",
            "--theme.base", "dark"
        ]
        
        subprocess.run(cmd)
        return True
        
    except Exception as e:
        print(f"[ERROR] Error launching dashboard: {e}")
        return False

def run_analysis_then_dashboard(symbols=None, no_ai=False):
    """Run analysis first, then launch dashboard"""
    print("[SYSTEM] UNIFIED STOCK PREDICTION SYSTEM")
    print("="*60)
    print("[PHASE 1] Running comprehensive stock analysis...")
    
    # Run analysis
    analysis_success = run_stock_analysis(symbols, no_ai)
    
    if analysis_success:
        print("\n" + "="*60)
        print("[PHASE 2] Launching interactive dashboard...")
        print("[WAIT] Starting dashboard in 3 seconds...")
        time.sleep(3)
        
        # Launch dashboard
        launch_unified_dashboard()
    else:
        print("[ERROR] Analysis failed. Cannot launch dashboard without data.")

def main():
    """Main entry point for the unified stock prediction system"""
    check_gpu_support()
    
    parser = argparse.ArgumentParser(
        description="Unified Advanced Stock Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Run analysis + launch dashboard
  python main.py --analysis-only              # Run analysis only
  python main.py --dashboard-only             # Launch dashboard only  
  python main.py --symbols AAPL MSFT GOOGL   # Analyze specific stocks + dashboard
  python main.py --symbols AAPL --analysis-only  # Analyze specific stocks only
        """
    )
    
    parser.add_argument(
        '--analysis-only', '-a',
        action='store_true',
        help='Run stock analysis only (no dashboard)'
    )
    
    parser.add_argument(
        '--dashboard-only', '-d',
        action='store_true',
        help='Launch dashboard only (requires existing analysis data)'
    )
    
    parser.add_argument(
        '--symbols', '-s',
        nargs='+',
        help='Stock symbols to analyze (e.g., AAPL MSFT GOOGL)'
    )
    
    parser.add_argument(
        '--no-ai',
        action='store_true',
        help='Disable AI features (use ML and technical analysis only)'
    )
    
    args = parser.parse_args()
    
    print("[SYSTEM] ADVANCED STOCK PREDICTION SYSTEM")
    print("="*60)
    print("[INFO] Professional-Grade Market Intelligence Platform")
    print("[TARGET] Analyzing Top 100 Stocks with AI-Powered Insights")
    print("="*60)
    
    if args.dashboard_only:
        print("[MODE] Launching Dashboard Only...")
        launch_unified_dashboard()
    elif args.analysis_only:
        print("[MODE] Running Analysis Only...")
        symbols = args.symbols if args.symbols else None
        run_stock_analysis(symbols, args.no_ai)
    else:
        print("[MODE] Running Complete System (Analysis + Dashboard)...")
        symbols = args.symbols if args.symbols else None
        run_analysis_then_dashboard(symbols, args.no_ai)

if __name__ == "__main__":
    main()