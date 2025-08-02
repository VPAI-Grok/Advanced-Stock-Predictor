#!/usr/bin/env python3
"""
🔍 Gemini API Key Setup Verification Tool
Test and diagnose Gemini API configuration issues
"""

import os
import sys
from pathlib import Path

def test_environment_variables():
    """Test if environment variables are properly set"""
    print("🔍 Testing Environment Variables...")
    
    # Check multiple ways environment variables can be set
    methods = [
        ("os.environ.get()", os.environ.get('GEMINI_API_KEY')),
        ("os.getenv()", os.getenv('GEMINI_API_KEY')),
    ]
    
    for method, value in methods:
        if value:
            print(f"   ✅ {method}: Found (***{value[-4:]})")
            return value
        else:
            print(f"   ❌ {method}: Not found")
    
    return None

def test_dotenv_file():
    """Test if .env file exists and contains API key"""
    print("\n🔍 Testing .env File...")
    
    env_file = Path(".env")
    if env_file.exists():
        try:
            with open(env_file, 'r') as f:
                content = f.read()
                if 'GEMINI_API_KEY' in content:
                    print("   ✅ .env file found with GEMINI_API_KEY")
                    # Try to load with python-dotenv
                    try:
                        from dotenv import load_dotenv
                        load_dotenv()
                        key = os.getenv('GEMINI_API_KEY')
                        if key:
                            print(f"   ✅ Loaded from .env: ***{key[-4:]}")
                            return key
                    except ImportError:
                        print("   ⚠️  python-dotenv not installed")
                else:
                    print("   ❌ .env file exists but no GEMINI_API_KEY found")
        except Exception as e:
            print(f"   ❌ Error reading .env file: {e}")
    else:
        print("   ❌ .env file not found")
    
    return None

def test_google_generativeai():
    """Test if google-generativeai package works"""
    print("\n🔍 Testing Google Generative AI Package...")
    
    try:
        import google.generativeai as genai
        print("   ✅ Package imported successfully")
        return True
    except ImportError as e:
        print(f"   ❌ Import failed: {e}")
        print("   💡 Install with: pip install google-generativeai")
        return False

def test_api_connection(api_key):
    """Test actual API connection"""
    print("\n🔍 Testing API Connection...")
    
    if not api_key:
        print("   ❌ No API key available for testing")
        return False
    
    try:
        import google.generativeai as genai
        
        # Configure the API
        genai.configure(api_key=api_key)
        
        # Test with a simple request
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content("Hello")
        
        if response.text:
            print("   ✅ API connection working")
            print(f"   ✅ Response received: {response.text[:50]}...")
            return True
        else:
            print("   ❌ API responded but no text content")
            return False
            
    except Exception as e:
        print(f"   ❌ API connection failed: {e}")
        
        # Check for common error types
        error_str = str(e).lower()
        if 'quota' in error_str or 'limit' in error_str:
            print("   💡 Quota exceeded - wait or get new API key")
        elif 'permission' in error_str or 'denied' in error_str:
            print("   💡 Permission denied - check API key validity")
        elif 'not found' in error_str:
            print("   💡 Invalid API key format")
        else:
            print("   💡 Check internet connection and API key")
        
        return False

def test_predictor_integration():
    """Test integration with stock predictor system"""
    print("\n🔍 Testing Predictor Integration...")
    
    try:
        # Add src paths
        sys.path.insert(0, str(Path(__file__).parent / "src" / "predictors"))
        
        from gemini_hybrid_predictor import GeminiHybridPredictor
        print("   ✅ Gemini predictor imported successfully")
        
        # Test initialization
        api_key = test_environment_variables() or test_dotenv_file()
        if api_key:
            predictor = GeminiHybridPredictor(api_key=api_key)
            print("   ✅ Predictor initialized successfully")
            return True
        else:
            print("   ❌ No API key available for predictor initialization")
            return False
            
    except Exception as e:
        print(f"   ❌ Predictor integration failed: {e}")
        return False

def create_env_file_template():
    """Create a .env file template"""
    print("\n🔧 Creating .env File Template...")
    
    template = """# Gemini API Configuration
GEMINI_API_KEY=your_api_key_here

# Optional: Rate limiting settings
GEMINI_REQUESTS_PER_MINUTE=15
GEMINI_TOKENS_PER_DAY=1000000

# Optional: Model settings
GEMINI_MODEL=gemini-1.5-flash
"""
    
    try:
        with open('.env', 'w') as f:
            f.write(template)
        print("   ✅ .env template created")
        print("   💡 Edit .env file and add your actual API key")
    except Exception as e:
        print(f"   ❌ Failed to create .env file: {e}")

def main():
    """Main diagnostic function"""
    print("🚀 GEMINI API SETUP VERIFICATION")
    print("=" * 60)
    
    # Test environment variables
    api_key = test_environment_variables()
    
    # Test .env file if env var not found
    if not api_key:
        api_key = test_dotenv_file()
    
    # Test package installation
    package_ok = test_google_generativeai()
    
    # Test API connection if we have key and package
    if api_key and package_ok:
        api_ok = test_api_connection(api_key)
    else:
        api_ok = False
    
    # Test predictor integration
    predictor_ok = test_predictor_integration()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 DIAGNOSTIC SUMMARY")
    print("=" * 60)
    
    status_items = [
        ("Environment Variables", "✅" if api_key else "❌"),
        ("Package Installation", "✅" if package_ok else "❌"),
        ("API Connection", "✅" if api_ok else "❌"),
        ("Predictor Integration", "✅" if predictor_ok else "❌")
    ]
    
    for item, status in status_items:
        print(f"{status} {item}")
    
    # Recommendations
    print("\n💡 RECOMMENDATIONS:")
    
    if not api_key:
        print("1. Get API key from: https://aistudio.google.com/app/apikey")
        print("2. Set environment variable: set GEMINI_API_KEY=your_key")
        print("3. Or create .env file with your API key")
        create_env_file_template()
    
    if not package_ok:
        print("1. Install: pip install google-generativeai python-dotenv")
    
    if api_key and package_ok and not api_ok:
        print("1. Check if API key is valid and not expired")
        print("2. Verify internet connection")
        print("3. Check if you've exceeded quota limits")
        print("4. Try getting a new API key")
    
    if api_ok and not predictor_ok:
        print("1. Check if all predictor files are in correct locations")
        print("2. Verify import paths in predictor modules")
    
    # Final status
    if all([api_key, package_ok, api_ok, predictor_ok]):
        print("\n🎉 ALL TESTS PASSED - System ready to use!")
        return True
    else:
        print("\n⚠️  Some issues found - follow recommendations above")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)