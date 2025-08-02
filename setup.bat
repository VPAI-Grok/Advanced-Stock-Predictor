@echo off
echo ==========================================
echo Advanced Stock Predictor - Quick Setup
echo ==========================================

echo.
echo Step 1: Installing required packages...
pip install google-generativeai python-dotenv

echo.
echo Step 2: Setting up API key...
set /p GEMINI_API_KEY="Enter your Gemini API key (or press Enter to skip): "

if not "%GEMINI_API_KEY%"=="" (
    echo Setting API key...
    setx GEMINI_API_KEY "%GEMINI_API_KEY%"
    echo GEMINI_API_KEY=%GEMINI_API_KEY% > .env
    echo API key configured!
) else (
    echo Skipping API key setup
)

echo.
echo Step 3: Testing setup...
python test_gemini_setup.py

echo.
echo ==========================================
echo Setup complete! You can now run:
echo   python main.py
echo   python main.py --dashboard
echo ==========================================
pause