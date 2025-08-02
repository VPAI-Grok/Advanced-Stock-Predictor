# Advanced Stock Predictor - Simple Windows Setup Script
param(
    [string]$ApiKey = ""
)

Write-Host "Advanced Stock Predictor - Windows Setup" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Green

# Step 1: Install dependencies
Write-Host "`nStep 1: Installing Python packages..." -ForegroundColor Cyan
$packages = @(
    "google-generativeai",
    "python-dotenv"
)

foreach ($package in $packages) {
    Write-Host "Installing $package..." -ForegroundColor Yellow
    pip install $package
}

# Step 2: Set up API key
Write-Host "`nStep 2: Setting up Gemini API key..." -ForegroundColor Cyan

if (-not $ApiKey) {
    $ApiKey = Read-Host "Enter your Gemini API key (or press Enter to skip)"
}

if ($ApiKey -and $ApiKey.Length -gt 10) {
    # Set environment variable for current session
    $env:GEMINI_API_KEY = $ApiKey
    Write-Host "API key set for current session" -ForegroundColor Green
    
    # Try to set permanently
    try {
        [System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", $ApiKey, [System.EnvironmentVariableTarget]::User)
        Write-Host "API key set permanently" -ForegroundColor Green
    }
    catch {
        Write-Host "Could not set permanent environment variable" -ForegroundColor Yellow
    }
    
    # Create .env file
    $envContent = "GEMINI_API_KEY=$ApiKey"
    $envContent | Out-File -FilePath ".env" -Encoding UTF8
    Write-Host ".env file created" -ForegroundColor Green
}
else {
    Write-Host "Skipping API key setup" -ForegroundColor Yellow
}

# Step 3: Test setup
Write-Host "`nStep 3: Testing setup..." -ForegroundColor Cyan
try {
    python test_gemini_setup.py
}
catch {
    Write-Host "Test failed, but continuing..." -ForegroundColor Yellow
}

Write-Host "`nSetup complete! You can now run:" -ForegroundColor Green
Write-Host "  python main.py" -ForegroundColor White
Write-Host "  python main.py --dashboard" -ForegroundColor White