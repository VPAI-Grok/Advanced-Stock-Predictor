"""
🚀 Advanced Stock Prediction Dashboard Configuration
Centralized configuration for dashboard settings and customization
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class DashboardConfig:
    """Main dashboard configuration class"""
    
    # === DISPLAY SETTINGS ===
    # Page configuration
    PAGE_TITLE: str = "Advanced Stock Prediction Dashboard"
    PAGE_ICON: str = "📈"
    LAYOUT: str = "wide"  # "centered" or "wide"
    INITIAL_SIDEBAR_STATE: str = "expanded"  # "expanded" or "collapsed"
    
    # Theme settings
    DEFAULT_THEME: str = "dark"  # "dark" or "light"
    ENABLE_THEME_SELECTOR: bool = True
    
    # === DATA REFRESH SETTINGS ===
    # Cache TTL in seconds
    PREDICTIONS_CACHE_TTL: int = 300      # 5 minutes
    MARKET_DATA_CACHE_TTL: int = 60       # 1 minute
    BACKTEST_CACHE_TTL: int = 3600        # 1 hour
    STOCK_DATA_CACHE_TTL: int = 60        # 1 minute
    
    # Data directories
    OUTPUTS_DIR: str = None  # Will be set in __post_init__
    PREDICTIONS_DIR: str = None  # Will be set in __post_init__
    MARKET_CONDITIONS_DIR: str = None  # Will be set in __post_init__
    BACKTESTS_DIR: str = None  # Will be set in __post_init__
    RANKINGS_DIR: str = None  # Will be set in __post_init__
    
    def __post_init__(self):
        import os
        base_dir = os.path.join(os.path.dirname(__file__), "..", "..")
        self.OUTPUTS_DIR = os.path.join(base_dir, "outputs")
        self.PREDICTIONS_DIR = os.path.join(base_dir, "outputs", "predictions")
        self.MARKET_CONDITIONS_DIR = os.path.join(base_dir, "outputs", "market_conditions")
        self.BACKTESTS_DIR = os.path.join(base_dir, "outputs", "backtests")
        self.RANKINGS_DIR = os.path.join(base_dir, "outputs", "rankings")
    
    # === VISUALIZATION SETTINGS ===
    # Chart settings
    DEFAULT_CHART_TEMPLATE: str = "plotly_dark"
    CHART_HEIGHT: int = 600
    CANDLESTICK_HEIGHT: int = 800
    GAUGE_HEIGHT: int = 300
    
    # Color schemes
    COLORS: Dict[str, str] = field(default_factory=lambda: {
        "primary": "#3b82f6",
        "secondary": "#10b981", 
        "accent": "#f59e0b",
        "danger": "#ef4444",
        "warning": "#f59e0b",
        "success": "#10b981",
        "bullish": "#10b981",
        "bearish": "#ef4444",
        "neutral": "#6b7280"
    })
    
    # Gradient backgrounds
    GRADIENTS: Dict[str, str] = field(default_factory=lambda: {
        "primary": "linear-gradient(90deg, #1e3a8a 0%, #3b82f6 50%, #06b6d4 100%)",
        "bullish": "linear-gradient(45deg, #10b981, #34d399)",
        "bearish": "linear-gradient(45deg, #ef4444, #f87171)",
        "neutral": "linear-gradient(45deg, #6b7280, #9ca3af)",
        "background": "linear-gradient(135deg, #0c1427 0%, #12213a 100%)"
    })
    
    # === PERFORMANCE SETTINGS ===
    # Display limits
    MAX_STOCKS_DISPLAY: int = 100
    TOP_PREDICTIONS_DISPLAY: int = 10
    PORTFOLIO_MAX_SIZE: int = 50
    PORTFOLIO_DEFAULT_SIZE: int = 10
    
    # Chart performance
    MAX_DATAPOINTS_CHART: int = 1000
    ENABLE_WEBGL: bool = True  # For large datasets
    
    # === FINANCIAL SETTINGS ===
    # Default parameters
    DEFAULT_PERIOD: str = "1y"  # Stock data period
    DEFAULT_MIN_RETURN: float = 0.0
    DEFAULT_MAX_RISK: float = 10.0
    DEFAULT_MIN_CONFIDENCE: float = 0.5
    
    # Risk thresholds
    HIGH_VOLATILITY_THRESHOLD: float = 5.0
    HIGH_CONFIDENCE_THRESHOLD: float = 0.7
    LOW_CONFIDENCE_THRESHOLD: float = 0.3
    
    # === FEATURE FLAGS ===
    # Enable/disable features
    ENABLE_REALTIME_UPDATES: bool = True
    ENABLE_EXPORT_FUNCTIONALITY: bool = True
    ENABLE_ADVANCED_CHARTS: bool = True
    ENABLE_AI_INSIGHTS: bool = True
    ENABLE_PORTFOLIO_ANALYSIS: bool = True
    ENABLE_BACKTESTING: bool = True
    
    # Experimental features
    ENABLE_NOTIFICATIONS: bool = False
    ENABLE_ALERTS: bool = False
    ENABLE_SOCIAL_FEATURES: bool = False
    
    # === TECHNICAL SETTINGS ===
    # Server settings
    DEFAULT_PORT: int = 8501
    SERVER_ADDRESS: str = "localhost"
    
    # Security settings  
    GATHER_USAGE_STATS: bool = False
    DISABLE_STREAMLIT_BRANDING: bool = True
    
    # Debug settings
    DEBUG_MODE: bool = False
    SHOW_ERROR_DETAILS: bool = False
    LOG_LEVEL: str = "INFO"  # DEBUG, INFO, WARNING, ERROR

@dataclass 
class ChartConfig:
    """Chart-specific configuration"""
    
    # Candlestick chart settings
    CANDLESTICK_COLORS: Dict[str, str] = field(default_factory=lambda: {
        "increasing": "#00ff88",
        "decreasing": "#ff4444"
    })
    
    # Technical indicator colors
    INDICATOR_COLORS: Dict[str, str] = field(default_factory=lambda: {
        "ma20": "orange",
        "ma50": "purple", 
        "rsi": "yellow",
        "volume_positive": "green",
        "volume_negative": "red"
    })
    
    # RSI levels
    RSI_OVERBOUGHT: float = 70.0
    RSI_OVERSOLD: float = 30.0
    
    # Moving average periods
    MA_SHORT: int = 20
    MA_LONG: int = 50
    RSI_PERIOD: int = 14

@dataclass
class UIConfig:
    """UI component configuration"""
    
    # Metric card settings
    METRIC_CARD_STYLE: Dict[str, str] = field(default_factory=lambda: {
        "background": "rgba(255, 255, 255, 0.05)",
        "backdrop_filter": "blur(10px)",
        "border": "1px solid rgba(255, 255, 255, 0.1)",
        "border_radius": "15px",
        "padding": "1.5rem",
        "margin": "0.5rem 0"
    })
    
    # Status badge styles
    STATUS_STYLES: Dict[str, Dict[str, str]] = field(default_factory=lambda: {
        "bullish": {
            "background": "linear-gradient(45deg, #10b981, #34d399)",
            "color": "white",
            "padding": "0.3rem 1rem",
            "border_radius": "20px"
        },
        "bearish": {
            "background": "linear-gradient(45deg, #ef4444, #f87171)", 
            "color": "white",
            "padding": "0.3rem 1rem",
            "border_radius": "20px"
        },
        "neutral": {
            "background": "linear-gradient(45deg, #6b7280, #9ca3af)",
            "color": "white", 
            "padding": "0.3rem 1rem",
            "border_radius": "20px"
        }
    })
    
    # Font settings
    PRIMARY_FONT: str = "'Inter', sans-serif"
    FONT_SIZES: Dict[str, str] = field(default_factory=lambda: {
        "header": "3rem",
        "subheader": "1.5rem", 
        "body": "1rem",
        "small": "0.8rem",
        "metric_value": "2.5rem",
        "metric_label": "0.9rem"
    })

# Create global configuration instances
config = DashboardConfig()
chart_config = ChartConfig() 
ui_config = UIConfig()

# Configuration validation
def validate_config():
    """Validate configuration settings"""
    errors = []
    
    # Check required directories exist or can be created
    import os
    try:
        os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
        os.makedirs(config.PREDICTIONS_DIR, exist_ok=True)
        os.makedirs(config.MARKET_CONDITIONS_DIR, exist_ok=True)
        os.makedirs(config.BACKTESTS_DIR, exist_ok=True)
        os.makedirs(config.RANKINGS_DIR, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create data directories: {e}")
    
    # Validate numeric ranges
    if config.PREDICTIONS_CACHE_TTL < 0:
        errors.append("PREDICTIONS_CACHE_TTL must be >= 0")
    
    if config.PORTFOLIO_MAX_SIZE < config.PORTFOLIO_DEFAULT_SIZE:
        errors.append("PORTFOLIO_MAX_SIZE must be >= PORTFOLIO_DEFAULT_SIZE")
    
    if config.DEFAULT_PORT < 1 or config.DEFAULT_PORT > 65535:
        errors.append("DEFAULT_PORT must be between 1 and 65535")
    
    return errors

# Auto-validate on import
_config_errors = validate_config()
if _config_errors:
    print("⚠️  Configuration validation errors:")
    for error in _config_errors:
        print(f"   - {error}")
    print("   Please fix these issues before running the dashboard.")

# Export configuration for easy access
__all__ = ['config', 'chart_config', 'ui_config', 'validate_config']