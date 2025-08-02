"""
Gemini API Configuration
Alternative configuration method if environment variables don't work
"""

import os

def get_gemini_api_key():
    """
    Get Gemini API key from multiple sources
    Priority: Environment Variable > .env file > Direct config
    """
    
    # Method 1: Environment variable
    api_key = os.getenv('GEMINI_API_KEY')
    if api_key:
        return api_key
    
    # Method 2: Load from .env file
    try:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv('GEMINI_API_KEY')
        if api_key:
            return api_key
    except ImportError:
        pass
    
    # Method 3: Manual .env file reading
    try:
        with open('.env', 'r') as f:
            for line in f:
                if line.startswith('GEMINI_API_KEY='):
                    return line.split('=', 1)[1].strip()
    except FileNotFoundError:
        pass
    
    # Method 4: Direct configuration (ONLY FOR TESTING)
    # Replace with your actual API key for testing
    # REMOVE THIS BEFORE COMMITTING TO VERSION CONTROL
    DIRECT_API_KEY = "your_api_key_here"  # Replace with your key for testing only
    
    if DIRECT_API_KEY and DIRECT_API_KEY != "your_api_key_here":
        print("⚠️  WARNING: Using direct API key configuration")
        print("   This should only be used for testing!")
        return DIRECT_API_KEY
    
    return None

def test_api_key():
    """Test if API key is valid"""
    api_key = get_gemini_api_key()
    
    if not api_key:
        return False, "No API key found"
    
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Test with a simple request
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content("Say 'API test successful'")
        
        if response and response.text:
            return True, "API key is working"
        else:
            return False, "API key validation failed"
            
    except Exception as e:
        return False, f"API error: {str(e)}"

if __name__ == "__main__":
    api_key = get_gemini_api_key()
    if api_key:
        print(f"✅ API key found: {api_key[:10]}...{api_key[-4:]}")
        
        # Test the key
        is_valid, message = test_api_key()
        print(f"{'✅' if is_valid else '❌'} {message}")
    else:
        print("❌ No API key found")