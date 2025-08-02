#!/usr/bin/env python3
"""
🚀 Advanced Stock Prediction Dashboard Launcher
Launch the beautiful Streamlit dashboard for stock market intelligence
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'streamlit',
        'plotly',
        'yfinance',
        'pandas',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 To install missing packages, run:")
        print("pip install streamlit plotly")
        return False
    
    return True

def check_data_availability():
    """Check if prediction data is available"""
    data_dirs = [
        "./outputs/predictions",
        "./outputs/market_conditions",
        "./outputs/backtests"
    ]
    
    available_data = []
    missing_data = []
    
    for data_dir in data_dirs:
        if os.path.exists(data_dir) and os.listdir(data_dir):
            available_data.append(data_dir)
        else:
            missing_data.append(data_dir)
    
    print("📊 Data Availability Check:")
    for data_dir in available_data:
        print(f"   ✅ {data_dir}")
    
    for data_dir in missing_data:
        print(f"   ❌ {data_dir}")
    
    if missing_data:
        print("\n⚠️  Some data directories are missing or empty.")
        print("   Run the prediction system first to generate data:")
        print("   python run_integrated_demo.py")
        print("\n   The dashboard will work with whatever data is available.")
    
    return len(available_data) > 0

def launch_dashboard():
    """Launch the Streamlit dashboard"""
    dashboard_file = Path(__file__).parent.parent / "src" / "dashboard" / "dashboard.py"
    
    if not dashboard_file.exists():
        print("❌ Dashboard file not found!")
        return False
    
    print("🚀 Launching Advanced Stock Prediction Dashboard...")
    print("📈 Dashboard will open in your default web browser")
    print("🔗 URL: http://localhost:8501")
    print("\n⏹️  Press Ctrl+C to stop the dashboard")
    print("=" * 60)
    
    try:
        # Launch Streamlit
        cmd = [
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_file),
            "--server.address", "localhost",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false",
            "--theme.base", "dark"
        ]
        
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Dashboard stopped by user")
        return True
    except Exception as e:
        print(f"\n❌ Error launching dashboard: {e}")
        return False

def main():
    """Main launcher function"""
    print("🚀 ADVANCED STOCK PREDICTION DASHBOARD LAUNCHER")
    print("=" * 60)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    if not check_dependencies():
        return
    
    print("✅ All dependencies installed")
    
    # Check data availability
    print("\n🔍 Checking data availability...")
    has_data = check_data_availability()
    
    if not has_data:
        response = input("\n❓ No data found. Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("👋 Exiting...")
            return
    
    print("\n✅ Ready to launch dashboard")
    time.sleep(1)
    
    # Launch dashboard
    launch_dashboard()

if __name__ == "__main__":
    main()