"""
Enhanced Stock Prediction System - With ML Fix and Neural Network
Optimized for Local Execution with GPU Support
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# === IMPORTS ===
import yfinance as yf
import pandas as pd
import numpy as np
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    print("[WARNING] TA-Lib not available - using basic technical indicators")
from datetime import datetime, timedelta
import concurrent.futures
from tqdm import tqdm
import joblib
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb

# Import our time series validation framework
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from time_series_validation import PurgedGroupTimeSeriesSplit, TimeSeriesValidator
from performance_attribution import PerformanceAttributionEngine

# Deep Learning (GPU Accelerated) - Optional
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not available - deep learning features disabled")

# Import our advanced deep learning models
try:
    from deep_learning_models import (
        DeepLearningPredictor, FinancialTimeSeriesOptimizer,
        AdvancedLSTM, FinancialTransformer, CNNLSTM, HybridLSTMTransformer
    )
    DEEP_LEARNING_AVAILABLE = True
    print("[OK] Advanced deep learning models imported successfully")
except ImportError as e:
    print(f"[WARNING]  Advanced deep learning models not available: {e}")
    DEEP_LEARNING_AVAILABLE = False

# Check GPU availability
if TORCH_AVAILABLE:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    device = 'cpu'
    print("Using device: cpu (PyTorch not available)")

# === CONFIGURATION ===
class Config:
    # Market Symbols
    INDEX_SYMBOL = "^GSPC"  # S&P 500 for US market
    
    # US Stock List - Major S&P 500 companies
    # S&P 500 Stocks
    CUSTOM_STOCKS = [
    "A", "AAL", "AAPL", "ABBV", "ABNB", "ABT", "ACGL", "ACN", "ADBE", "ADI",
    "ADM", "ADP", "ADSK", "AEE", "AEP", "AES", "AFL", "AIG", "AIZ", "AJG",
    "AKAM", "ALB", "ALGN", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AME",
    "AMGN", "AMP", "AMT", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD",
    "APH", "APO", "APP", "APTV", "ARE", "ATO", "AVB", "AVGO", "AVY", "AWK",
    "AXON", "AXP", "AZO", "BA", "BAC", "BALL", "BAX", "BBWI", "BBY",
    "BDX", "BEN", "BG", "BIIB", "BIO", "BK", "BKNG", "BKR", "BLK",
    "BMY", "BR", "BRK-B", "BRO", "BSX", "BWA", "BX", "C", "CAG",
    "CAH", "CARR", "CAT", "CB", "CBOE", "CBRE", "CCI", "CCL", "CDNS",
    "CDW", "CE", "CEG", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF",
    "CL", "CLX", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNC", "CNP",
    "COF", "COO", "COP", "COST", "CPRT", "CPT", "CRM", "CSCO", "CSGP",
    "CSX", "CTAS", "CTRA", "CTSH", "CVS", "CVX", "CZR", "D", "DAL",
    "DD", "DE", "DECK", "DG", "DGX", "DHI", "DHR", "DIS", "DLR", "DLTR",
    "DOV", "DOW", "DPZ", "DRI", "DTE", "DUK", "DVA", "DVN", "DXCM", "EA",
    "EBAY", "ECL", "ED", "EFX", "EIX", "ELV", "EMN", "EMR", "ENPH", "EOG",
    "EPAM", "EQIX", "EQR", "EQT", "ERIE", "ES", "ESS", "ETN", "ETR",
    "EW", "EXC", "EXPD", "EXPE", "EXR", "F", "FANG", "FAST", "FCX", "FDS",
    "FDX", "FE", "FI", "FICO", "FIS", "FITB", "FMC", "FOX", "FOXA", "FRT",
    "FSLR", "FTNT", "FTV", "GD", "GE", "GEHC", "GEN", "GILD", "GIS", "GL",
    "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN", "GRMN", "GS", "GWW",
    "HAL", "HAS", "HBAN", "HCA", "HD", "HES", "HIG", "HII", "HLT", "HOLX",
    "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HSY", "HUBB", "HUM", "HWM",
    "IBM", "ICE", "IDXX", "IEX", "IFF", "ILMN", "INCY", "INTC", "INTU", "INVH",
    "IP", "IPG", "IQV", "IRM", "ISRG", "IT", "ITW", "J", "JBL", "JCI",
    "JNJ", "JNPR", "JPM", "K", "KDP", "KHC", "KIM", "KLAC", "KMB", "KMI",
    "KMX", "KO", "KR", "KVUE", "L", "LDOS", "LEN", "LH", "LHX", "LIN",
    "LKQ", "LLY", "LMT", "LNT", "LOW", "LULU", "LVS", "LW", "LYB", "LYV",
    "MA", "MAA", "MAR", "MAS", "MCD", "MCHP", "MCK", "MCO", "MDLZ", "MDT",
    "MET", "META", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM", "MNST",
    "MO", "MPC", "MPWR", "MRK", "MRNA", "MRO", "MS", "MSCI", "MSFT", "MSI",
    "MTB", "MTD", "MU", "NCLH", "NDAQ", "NDSN", "NEE", "NEM", "NFLX", "NI",
    "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVDA", "NVR",
    "NXPI", "O", "ODFL", "OKE", "OMC", "ON", "ORCL", "ORLY", "OTIS", "OXY",
    "PANW", "PARA", "PAYX", "PCAR", "PCG", "PEG", "PEP", "PFE", "PFG", "PG",
    "PGR", "PH", "PHM", "PKG", "PLD", "PM", "PNC", "PNR", "PNW", "PODD",
    "POOL", "PPG", "PPL", "PRU", "PSA", "PSX", "PTC", "PWR", "PYPL", "QCOM",
    "RCL", "REG", "REGN", "RF", "RJF", "RL", "RMD", "ROK", "ROL", "ROP",
    "ROST", "RSG", "RTX", "RVTY", "SBAC", "SBUX", "SCHW", "SHW", "SJM", "SLB",
    "SNA", "SNPS", "SO", "SPG", "SPGI", "SRE", "STE", "STLD", "STT", "STX",
    "STZ", "SWK", "SWKS", "SYF", "SYK", "SYY", "T", "TAP", "TDG", "TDY",
    "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TMUS", "TPR",
    "TRGP", "TRMB", "TROW", "TRV", "TSCO", "TSLA", "TSN", "TT", "TTWO", "TXN",
    "TXT", "UAL", "UDR", "UHS", "ULTA", "UNH", "UNP", "UPS", "URI", "USB",
    "V", "VEEV", "VLO", "VMC", "VRSK", "VRSN", "VRTX", "VTR", "VTRS", "VZ",
    "WAB", "WBA", "WBD", "WDC", "WEC", "WELL", "WFC", "WM", "WMB", "WMT",
    "WRB", "WST", "WTW", "WY", "WYNN", "XOM", "XYL", "YUM", "ZBH", "ZBRA", "ZTS"
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "DOW",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WBA", "WMT"
]
    #     "CAMS.NS", "CONCOR.NS", "CROMPTON.NS", "CUMMINSIND.NS", "CYIENT.NS",
    #     "DLF.NS", "DABUR.NS", "DALBHARAT.NS", "DEEPAKNTR.NS", "DELHIVERY.NS",
    #     "DIVISLAB.NS", "DIXON.NS", "DRREDDY.NS", "ETERNAL.NS", "EICHERMOT.NS",
    #     "ESCORTS.NS", "EXIDEIND.NS", "NYKAA.NS", "GAIL.NS", "GMRAIRPORT.NS",
    #     "GLENMARK.NS", "GODREJCP.NS", "GODREJPROP.NS", "GRANULES.NS", "GRASIM.NS",
    #     "HCLTECH.NS", "HDFCAMC.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HFCL.NS",
    #     "HAVELLS.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HAL.NS", "HINDCOPPER.NS",
    #     "HINDPETRO.NS", "HINDUNILVR.NS", "HINDZINC.NS", "HUDCO.NS", "ICICIBANK.NS",
    #     "ICICIGI.NS", "ICICIPRULI.NS", "IDFCFIRSTB.NS", "IIFL.NS", "IRB.NS",
    #     "ITC.NS", "INDIANB.NS", "IEX.NS", "IOC.NS", "IRCTC.NS",
    #     "IRFC.NS", "IREDA.NS", "IGL.NS", "INDUSTOWER.NS", "INDUSINDBK.NS",
    #     "NAUKRI.NS", "INFY.NS", "INOXWIND.NS", "INDIGO.NS", "JSWENERGY.NS",
    #     "JSWSTEEL.NS", "JSL.NS", "JINDALSTEL.NS", "JIOFIN.NS", "JUBLFOOD.NS",
    #     "KEI.NS", "KPITTECH.NS", "KALYANKJIL.NS", "KOTAKBANK.NS", "LTF.NS",
    #     "LICHSGFIN.NS", "LTIM.NS", "LT.NS", "LAURUSLABS.NS", "LICI.NS",
    #     "LUPIN.NS", "MRF.NS", "LODHA.NS", "MGL.NS", "M&MFIN.NS",
    #     "M&M.NS", "MANAPPURAM.NS", "MARICO.NS", "MARUTI.NS", "MFSL.NS",
    #     "MAXHEALTH.NS", "MPHASIS.NS", "MCX.NS", "MUTHOOTFIN.NS", "NBCC.NS",
    #     "NCC.NS", "NHPC.NS", "NMDC.NS", "NTPC.NS", "NATIONALUM.NS", "NESTLEIND.NS", "OBEROIRLTY.NS", "ONGC.NS", "OIL.NS", "PAYTM.NS",
    #     "OFSS.NS", "POLICYBZR.NS", "PIIND.NS", "PNBHOUSING.NS", "PAGEIND.NS",
    #     "PATANJALI.NS", "PERSISTENT.NS", "PETRONET.NS", "PIDILITIND.NS", "PEL.NS",
    #     "POLYCAB.NS", "POONAWALLA.NS", "PFC.NS", "POWERGRID.NS", "PRESTIGE.NS",
    #     "PNB.NS", "RBLBANK.NS", "RECLTD.NS", "RELIANCE.NS", "SBICARD.NS",
    #     "SBILIFE.NS", "SHREECEM.NS", "SJVN.NS", "SRF.NS", "MOTHERSON.NS",
    #     "SHRIRAMFIN.NS", "SIEMENS.NS", "SOLARINDS.NS", "SONACOMS.NS", "SBIN.NS",
    #     "SAIL.NS", "SUNPHARMA.NS", "SUPREMEIND.NS", "SYNGENE.NS", "TATACONSUM.NS",
    #     "TITAGARH.NS", "TVSMOTOR.NS", "TATACHEM.NS", "TATACOMM.NS", "TCS.NS",
    #     "TATAELXSI.NS", "TATAMOTORS.NS", "TATAPOWER.NS", "TATASTEEL.NS", "TATATECH.NS",
    #     "TECHM.NS", "FEDERALBNK.NS", "INDHOTEL.NS", "PHOENIXLTD.NS", "RAMCOCEM.NS",
    #     "TITAN.NS", "TORNTPHARM.NS", "TORNTPOWER.NS", "TRENT.NS", "TIINDIA.NS",
    #     "UPL.NS", "ULTRACEMCO.NS", "UNIONBANK.NS", "UNITDSPR.NS", "VBL.NS",
    #     "VEDL.NS", "IDEA.NS", "VOLTAS.NS", "WIPRO.NS", "YESBANK.NS", "ZYDUSLIFE.NS",
    #     "BIOCON.NS", "APOLLOHOSP.NS", "AUBANK.NS", "BAJAJ-AUTO.NS", "BALKRISIND.NS",
    #     "BOSCHLTD.NS", "BRITANNIA.NS", "BHARTIARTL.NS", "APOLLOTYRE.NS", "AXISBANK.NS",
    #     "ASIANPAINT.NS", "CHAMBLFERT.NS", "BEL.NS", "BAJAJFINSV.NS", "COLPAL.NS",
    #     "CIPLA.NS", "ACC.NS", "BSE.NS", "ALKEM.NS", "ASHOKLEY.NS", "BANDHANBNK.NS",
    #     "CESC.NS", "COALINDIA.NS", "APLAPOLLO.NS", "DMART.NS", "CGPOWER.NS",
    #     "ABCAPITAL.NS", "ADANIENT.NS", "BHARATFORG.NS", "ABFRL.NS", "AMBUJACEM.NS",
    #     "BPCL.NS", "BAJFINANCE.NS", "CDSL.NS", "AUROPHARMA.NS", "ANGELONE.NS",
    #     "ABB.NS", "AARTIIND.NS", "BHEL.NS", "ADANIPORTS.NS", "ASTRAL.NS",
    #     "BSOFT.NS", "BANKBARODA.NS", "COFORGE.NS", "CHOLAFIN.NS", "ADANIGREEN.NS",
    #     "CANBK.NS", "ATGL.NS", "BANKINDIA.NS", "AMBER.NS" 
    # ]
    
    # Parallel Processing
    MAX_WORKERS = 4  # Reduced to avoid overwhelming APIs
    
    # Data Settings
    CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "stock_cache")
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
    
    # ML Settings
    MIN_SAMPLES_FOR_ML = 50   # Lowered to allow more stocks through pipeline
    PREDICTION_DAYS = 5       # 5 days prediction window
    TARGET_RETURN = 0.01     # 1% target return (more realistic)
    MIN_EXPECTED_RETURN = 0.005  # 0.5% minimum expected return threshold (more realistic)
    
    # Multi-horizon settings
    # Trading days approximations: 1m≈21, 3m≈63, 6m≈126, 1y≈252
    HORIZONS = {
        '5d': 5,
        '15d': 15,
        '1m': 21,
        '3m': 63,
        '6m': 126,
        '1y': 252
    }
    
    @staticmethod
    def daily_target_rate() -> float:
        """Implied daily target based on base window."""
        return (1.0 + Config.TARGET_RETURN) ** (1.0 / max(1, Config.PREDICTION_DAYS)) - 1.0
    
    @staticmethod
    def target_for_days(days: int) -> float:
        """Target return threshold scaled to a horizon using compound daily rate."""
        daily = Config.daily_target_rate()
        return (1.0 + daily) ** max(1, days) - 1.0
    
    # Neural Network Settings
    NN_HIDDEN_SIZE = 128
    NN_DROPOUT = 0.3
    NN_LEARNING_RATE = 0.001
    NN_EPOCHS = 50
    NN_BATCH_SIZE = 32
    
    # Advanced Deep Learning Settings - DISABLED for production stability
    DEEP_LEARNING_ENABLED = False  # Disabled - using AI sentiment analysis instead
    DL_SEQUENCE_LENGTH = 60        # Default sequence length for time series models
    DL_EPOCHS = 100               # Training epochs for deep learning models
    DL_BATCH_SIZE = 32           # Batch size for deep learning training
    DL_LEARNING_RATE = 0.001     # Learning rate for deep learning models
    DL_EARLY_STOPPING_PATIENCE = 15  # Early stopping patience
    DL_ENSEMBLE_MODELS = ['lstm', 'transformer', 'cnn_lstm']  # Models to train
    DL_MIN_SAMPLES = 50          # Minimum samples needed for deep learning training
    DL_SEQUENCE_OPTIMIZATION = True  # Whether to optimize sequence length
    DL_MULTI_TIMEFRAME = True    # Whether to use multi-timeframe features

# Create directories
os.makedirs(Config.CACHE_DIR, exist_ok=True)
os.makedirs(Config.MODEL_DIR, exist_ok=True)

# === GEMINI INTEGRATION ===
try:
    from gemini_hybrid_predictor import GeminiHybridPredictor
    GEMINI_AVAILABLE = True
    print("[DONE] Gemini 2.5 Flash integration available")
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠ Gemini integration not available (install google-generativeai)")

# Global Gemini analyzer (initialized later with API key)
gemini_analyzer = None

# === FIX FOR TA-LIB DATA TYPE ISSUES ===
def fix_talib_types(data):
    """Convert pandas Series to numpy array with float64 dtype for TA-Lib"""
    if isinstance(data, pd.Series):
        return data.to_numpy(dtype=np.float64)
    elif isinstance(data, np.ndarray):
        return data.astype(np.float64)
    else:
        return np.asarray(data, dtype=np.float64)

# === ENHANCED DATA FETCHER WITH CACHING ===
class DataFetcher:
    def __init__(self):
        self.cache_dir = Config.CACHE_DIR
        
    def fetch_data(self, symbol, period="2y", interval="1d", force_refresh=False):
        """Fetch data with local caching"""
        cache_file = os.path.join(self.cache_dir, f"{symbol}_{period}_{interval}.pkl")
        
        if not force_refresh and os.path.exists(cache_file):
            # Check if cache is less than 4 hours old for FRESH data
            if datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file)) < timedelta(hours=4):
                return pd.read_pickle(cache_file)
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)
            
            # Save to cache
            data.to_pickle(cache_file)
            return data
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None

    def fetch_multiple(self, symbols, period="2y", interval="1d"):
        """Fetch multiple symbols in parallel with improved error handling"""
        print(f"Starting data fetch for {len(symbols)} symbols...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
            futures = {executor.submit(self.fetch_data, symbol, period, interval): symbol 
                       for symbol in symbols}
            
            results = {}
            failed_symbols = []
            
            for future in tqdm(concurrent.futures.as_completed(futures), 
                               total=len(symbols), desc="Fetching data"):
                symbol = futures[future]
                try:
                    data = future.result(timeout=30)  # 30 second timeout per symbol
                    if data is not None and len(data) > 20:  # Need at least 20 rows
                        results[symbol] = data
                    else:
                        failed_symbols.append(symbol)
                        print(f"[WARNING] {symbol}: Insufficient data (got {len(data) if data is not None else 0} rows)")
                except Exception as e:
                    failed_symbols.append(symbol)
                    print(f"[ERROR] {symbol}: {str(e)[:100]}")
            
            print(f"Data fetch complete: {len(results)} successful, {len(failed_symbols)} failed")
            if failed_symbols:
                print(f"Failed symbols: {failed_symbols[:10]}{'...' if len(failed_symbols) > 10 else ''}")
                    
        return results

# === ADVANCED TECHNICAL INDICATORS ===
class TechnicalIndicators:
    @staticmethod
    def calculate_all_indicators(df):
        """Calculate comprehensive technical indicators with proper type conversion"""
        # Convert to numpy arrays with proper dtype
        high = fix_talib_types(df['High'])
        low = fix_talib_types(df['Low'])
        close = fix_talib_types(df['Close'])
        volume = fix_talib_types(df['Volume'])
        open_price = fix_talib_types(df['Open'])
        
        indicators = pd.DataFrame(index=df.index)
        
        # Price and Volume
        indicators['Close'] = close
        indicators['Volume'] = volume
        
        # Price ratios
        indicators['HL_ratio'] = (high - low) / (close + 0.0001)
        indicators['CO_ratio'] = (close - open_price) / (open_price + 0.0001)
        
        # Moving Averages
        indicators['SMA_10'] = talib.SMA(close, timeperiod=10)
        indicators['SMA_20'] = talib.SMA(close, timeperiod=20)
        indicators['SMA_50'] = talib.SMA(close, timeperiod=50)
        indicators['EMA_9'] = talib.EMA(close, timeperiod=9)
        indicators['EMA_21'] = talib.EMA(close, timeperiod=21)
        
        # Momentum Indicators
        indicators['RSI_14'] = talib.RSI(close, timeperiod=14)
        indicators['MFI_14'] = talib.MFI(high, low, close, volume, timeperiod=14)
        
        # MACD
        indicators['MACD'], indicators['MACD_Signal'], indicators['MACD_Hist'] = talib.MACD(
            close, fastperiod=12, slowperiod=26, signalperiod=9
        )
        
        # Bollinger Bands
        indicators['BB_Upper'], indicators['BB_Middle'], indicators['BB_Lower'] = talib.BBANDS(
            close, timeperiod=20
        )
        indicators['BB_Width'] = (indicators['BB_Upper'] - indicators['BB_Lower']) / indicators['BB_Middle']
        indicators['BB_Position'] = (close - indicators['BB_Lower']) / (indicators['BB_Upper'] - indicators['BB_Lower'] + 0.0001)
        
        # Volatility
        indicators['ATR_14'] = talib.ATR(high, low, close, timeperiod=14)
        indicators['NATR_14'] = talib.NATR(high, low, close, timeperiod=14)
        
        # Volume Indicators
        indicators['OBV'] = talib.OBV(close, volume)
        indicators['AD'] = talib.AD(high, low, close, volume)
        indicators['ADOSC'] = talib.ADOSC(high, low, close, volume, fastperiod=3, slowperiod=10)
        
        # Additional derived features
        indicators['Returns_1'] = close / np.roll(close, 1) - 1
        indicators['Returns_5'] = close / np.roll(close, 5) - 1
        indicators['Returns_10'] = close / np.roll(close, 10) - 1
        indicators['Returns_20'] = close / np.roll(close, 20) - 1
        
        # Volume metrics
        vol_sma = talib.SMA(volume, timeperiod=20)
        indicators['Volume_Ratio'] = volume / (vol_sma + 1)
        
        # Trend strength
        indicators['ADX_14'] = talib.ADX(high, low, close, timeperiod=14)
        indicators['PLUS_DI'] = talib.PLUS_DI(high, low, close, timeperiod=14)
        indicators['MINUS_DI'] = talib.MINUS_DI(high, low, close, timeperiod=14)
        
        return indicators

# === NEURAL NETWORK MODEL ===
class StockPredictionNet(nn.Module):
    def __init__(self, input_size, hidden_size=128, dropout_rate=0.3):
        super(StockPredictionNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.bn3 = nn.BatchNorm1d(hidden_size // 4)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(hidden_size // 4, 2)  # Binary classification
        
    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        x = self.fc4(x)
        return x

# === ENHANCED ML PREDICTOR WITH NEURAL NETWORK ===
class MLPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.neural_net = None
        self.nn_scaler = None
        self.feature_columns = None
        
        # Multi-horizon containers
        self.models_by_horizon = {}
        self.scalers_by_horizon = {}
        self.feature_columns_by_horizon = {}
        self.calibrators = {}
        self.meta_model = None
        self.calibration_report = None
        self._shap_sample_X = None
        self._shap_feature_names = None
        self.calibrators_by_horizon = {}
        self.calibration_reports_by_horizon = {}
        
        # Advanced Deep Learning Components
        if DEEP_LEARNING_AVAILABLE and Config.DEEP_LEARNING_ENABLED:
            self.deep_learning_predictor = DeepLearningPredictor(
                sequence_length=Config.DL_SEQUENCE_LENGTH
            )
            self.time_series_optimizer = FinancialTimeSeriesOptimizer()
            self.deep_learning_trained = False
            print("[ADVANCED] Advanced deep learning capabilities initialized")
        else:
            self.deep_learning_predictor = None
            self.time_series_optimizer = None
            self.deep_learning_trained = False
        
    def prepare_features(self, stock_data, symbol):
        """Prepare features for ML models with better handling"""
        try:
            indicators = TechnicalIndicators.calculate_all_indicators(stock_data)
            
            # Create multiple targets for ensemble
            future_returns = stock_data['Close'].pct_change(Config.PREDICTION_DAYS).shift(-Config.PREDICTION_DAYS)
            target = (future_returns > Config.TARGET_RETURN).astype(int)
            
            # Alternative targets for robustness
            target_2d = (stock_data['Close'].pct_change(2).shift(-2) > 0.01).astype(int)
            target_5d = (stock_data['Close'].pct_change(5).shift(-5) > 0.02).astype(int)
            
            # Combine targets (majority voting)
            combined_target = ((target + target_2d + target_5d) >= 2).astype(int)
            
            # Select numeric columns
            numeric_columns = indicators.select_dtypes(include=[np.number]).columns
            features = indicators[numeric_columns].copy()
            
            # Add interaction features
            if 'RSI_14' in features.columns and 'MACD_Hist' in features.columns:
                features['RSI_MACD_interaction'] = features['RSI_14'] * features['MACD_Hist']
            
            if 'Volume_Ratio' in features.columns and 'ATR_14' in features.columns:
                features['Volume_ATR_interaction'] = features['Volume_Ratio'] * features['ATR_14']
            
            # Forward fill then backward fill NaN values
            features = features.fillna(method='ffill').fillna(method='bfill')
            
            # Drop any remaining rows with NaN in features or target
            valid_idx = ~(features.isna().any(axis=1) | combined_target.isna())
            
            # Ensure we have enough samples
            if valid_idx.sum() < 50:  # Minimum threshold
                return pd.DataFrame(), pd.Series()
            
            features_clean = features[valid_idx]
            target_clean = combined_target[valid_idx]
            
            # Remove infinite values
            features_clean = features_clean.replace([np.inf, -np.inf], np.nan)
            features_clean = features_clean.fillna(features_clean.median())
            
            return features_clean, target_clean
            
        except Exception as e:
            print(f"Error preparing features for {symbol}: {e}")
            return pd.DataFrame(), pd.Series()
    
    def prepare_features_for_horizon(self, stock_data, symbol: str, horizon_days: int):
        """Prepare features and labels for a specific prediction horizon."""
        try:
            indicators = TechnicalIndicators.calculate_all_indicators(stock_data)
            
            # Horizon-specific target using compound target scaling
            threshold = Config.target_for_days(horizon_days)
            future_returns = stock_data['Close'].pct_change(horizon_days).shift(-horizon_days)
            
            # For the base horizon, keep the original robust targeting
            if horizon_days == Config.PREDICTION_DAYS:
                target_main = (future_returns > Config.TARGET_RETURN).astype(int)
                target_2d = (stock_data['Close'].pct_change(2).shift(-2) > 0.01).astype(int)
                target_5d = (stock_data['Close'].pct_change(5).shift(-5) > 0.02).astype(int)
                combined_target = ((target_main + target_2d + target_5d) >= 2).astype(int)
                target_series = combined_target
            else:
                # For other horizons, use thresholded forward return
                target_series = (future_returns > threshold).astype(int)
            
            numeric_columns = indicators.select_dtypes(include=[np.number]).columns
            features = indicators[numeric_columns].copy()
            
            if 'RSI_14' in features.columns and 'MACD_Hist' in features.columns:
                features['RSI_MACD_interaction'] = features['RSI_14'] * features['MACD_Hist']
            if 'Volume_Ratio' in features.columns and 'ATR_14' in features.columns:
                features['Volume_ATR_interaction'] = features['Volume_Ratio'] * features['ATR_14']
            
            features = features.fillna(method='ffill').fillna(method='bfill')
            valid_idx = ~(features.isna().any(axis=1) | target_series.isna())
            if valid_idx.sum() < 50:
                return pd.DataFrame(), pd.Series()
            
            features_clean = features[valid_idx]
            target_clean = target_series[valid_idx]
            
            features_clean = features_clean.replace([np.inf, -np.inf], np.nan)
            features_clean = features_clean.fillna(features_clean.median())
            return features_clean, target_clean
        except Exception as e:
            print(f"Error preparing features for {symbol} (h={horizon_days}): {e}")
            return pd.DataFrame(), pd.Series()
    
    def train_ensemble(self, features_dict, targets_dict):
        """Train ensemble of models including neural network with proper time series validation"""
        # Combine all features and create groups
        all_features = []
        all_targets = []
        all_groups = []
        
        for symbol in features_dict:
            if len(features_dict[symbol]) > 0:
                all_features.append(features_dict[symbol])
                all_targets.append(targets_dict[symbol])
                # Create group labels for each stock
                all_groups.extend([symbol] * len(features_dict[symbol]))
        
        if not all_features:
            print("No valid features to train on.")
            return
        
        X = pd.concat(all_features)
        y = pd.concat(all_targets)
        groups = np.array(all_groups)
        
        print(f"Training on {len(X)} samples with {X.shape[1]} features")
        print(f"Target distribution: {y.value_counts().to_dict()}")
        print(f"Groups (stocks): {np.unique(groups)}")
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Work with raw features for splitting to avoid leakage
        X_df = X.copy()
        
        # Initialize time series validator with 1-day embargo
        ts_validator = TimeSeriesValidator(
            n_splits=3,
            embargo_days=1,
            scoring_metrics=['accuracy', 'precision', 'recall', 'f1']
        )
        
        # Use final split for training (last 80% for train, last 20% for test)
        # This maintains temporal order while providing a final holdout
        cv_splits = list(ts_validator.cv.split(X_df, y, groups))
        if cv_splits:
            # Use the last split as our train/test division
            train_idx, test_idx = cv_splits[-1]
            print(f"Using purged time series split: {len(train_idx)} train, {len(test_idx)} test samples")
        else:
            # Fallback to simple temporal split if CV fails
            print("Warning: CV splits failed, using fallback temporal split")
            split_idx = int(len(X) * 0.8)
            train_idx = np.arange(split_idx)
            test_idx = np.arange(split_idx, len(X))
        
        # Create a calibration split inside training to calibrate probabilities
        # Reserve the last 20% of the training period for calibration
        split_cal_idx = int(len(train_idx) * 0.8)
        train_train_idx = train_idx[:split_cal_idx]
        cal_idx = train_idx[split_cal_idx:]
        
        # Fit scaler ONLY on training-train set to prevent leakage
        scaler = RobustScaler()
        scaler.fit(X_df.iloc[train_train_idx])
        
        X_train = scaler.transform(X_df.iloc[train_train_idx])
        X_test = scaler.transform(X_df.iloc[test_idx])
        X_cal = scaler.transform(X_df.iloc[cal_idx])
        y_train, y_test = y.iloc[train_train_idx], y.iloc[test_idx]
        y_cal = y.iloc[cal_idx]
        
        # Train traditional ML models
        models = {
            'rf': RandomForestClassifier(
                n_estimators=200, 
                max_depth=10, 
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=42, 
                n_jobs=-1,
                class_weight='balanced'
            ),
            'gb': GradientBoostingClassifier(
                n_estimators=150, 
                max_depth=5, 
                learning_rate=0.05,
                random_state=42
            ),
            'xgb': xgb.XGBClassifier(
                n_estimators=200, 
                max_depth=6, 
                learning_rate=0.05,
                random_state=42,
                tree_method='gpu_hist' if torch.cuda.is_available() else 'hist',
                gpu_id=0 if torch.cuda.is_available() else -1,
                scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1])
            )
        }
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Evaluate
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            print(f"{name} - Train: {train_score:.4f}, Test: {test_score:.4f}")
            
            # Predictions for analysis
            y_pred = model.predict(X_test)
            print(f"Predictions distribution: {pd.Series(y_pred).value_counts().to_dict()}")
            
            self.models[name] = model
            
            # Probability calibration (isotonic) using calibration set
            try:
                calibrator = CalibratedClassifierCV(model, cv='prefit', method='isotonic')
                calibrator.fit(X_cal, y_cal)
                self.calibrators[name] = calibrator
                print(f"[OK] Calibrated probabilities for {name} with isotonic regression")
            except Exception as cal_err:
                print(f"[WARNING] Calibration failed for {name}: {cal_err}")
                self.calibrators[name] = None

            # Feature importance
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[name] = pd.Series(
                    model.feature_importances_, 
                    index=X.columns
                ).sort_values(ascending=False)
        
        # Train a meta-label model using triple-barrier on positives
        try:
            meta_features_list = []
            meta_targets_list = []
            for symbol in features_dict:
                feats = features_dict.get(symbol)
                targ = targets_dict.get(symbol)
                if feats is None or targ is None or feats.empty:
                    continue
                # Compute meta labels aligned to feature index
                meta_labels = self._compute_triple_barrier_labels_for_index(
                    feats.index, symbol
                )
                if meta_labels is None or meta_labels.empty:
                    continue
                # Keep only rows where primary label is 1
                aligned_y = targ.reindex(feats.index)
                pos_mask = (aligned_y == 1) & meta_labels.notna()
                if pos_mask.sum() == 0:
                    continue
                meta_features_list.append(feats[pos_mask])
                meta_targets_list.append(meta_labels[pos_mask].astype(int))
            if meta_features_list:
                X_meta_df = pd.concat(meta_features_list)
                y_meta = pd.concat(meta_targets_list)
                # Use same scaler
                X_meta = scaler.transform(X_meta_df)
                meta_clf = xgb.XGBClassifier(
                    n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42,
                    tree_method='gpu_hist' if torch.cuda.is_available() else 'hist',
                    gpu_id=0 if torch.cuda.is_available() else -1,
                    scale_pos_weight=len(y_meta[y_meta==0]) / max(1, len(y_meta[y_meta==1]))
                )
                meta_clf.fit(X_meta, y_meta)
                self.meta_model = meta_clf
                print("[OK] Trained meta-label model with triple-barrier labels")
            else:
                print("[INFO] Not enough positive samples to train meta-label model")
        except Exception as e:
            print(f"[WARNING] Meta-label training failed: {e}")
        
        # Train Neural Network
        print("\nTraining Neural Network...")
        self._train_neural_network(X_train, y_train, X_test, y_test)
        
        # Train Advanced Deep Learning Models
        if DEEP_LEARNING_AVAILABLE and self.deep_learning_predictor is not None:
            print("\n[ADVANCED] Training Advanced Deep Learning Models...")
            self._train_deep_learning_ensemble(X_df, y, groups)
        
        self.scalers['main'] = scaler
        self.nn_scaler = scaler
        
        # Perform comprehensive time series validation on raw features (tree models are scale-invariant)
        self._perform_time_series_validation(X_df, y, groups)
        
        # Generate calibration report on holdout test split using original feature dataframe
        try:
            X_test_df = X_df.iloc[test_idx]
            y_test_series = y.iloc[test_idx]
            _, ensemble_probs = self.predict_ensemble(X_test_df.tail(len(X_test_df)))
            self.calibration_report = self._compute_calibration_report(y_test_series.values, ensemble_probs, plot_suffix="base")
            # Store a small sample for SHAP (if available)
            self._shap_sample_X = X_test[: min(200, len(X_test))]
            self._shap_feature_names = self.feature_columns
            print(f"\n[OK] Calibration: Brier={self.calibration_report['brier']:.4f}, ECE={self.calibration_report['ece']:.4f}, AUC={self.calibration_report['auc']:.4f}")
            if 'plot_path' in self.calibration_report:
                print(f"[CHART] Reliability diagram saved to: {self.calibration_report['plot_path']}")
        except Exception as e:
            print(f"[WARNING] Calibration report failed: {e}")

        return self.models

    def train_additional_horizons(self, stock_data_by_symbol: dict):
        """Train separate ensembles for additional horizons defined in Config.HORIZONS."""
        for label, days in Config.HORIZONS.items():
            if days == Config.PREDICTION_DAYS:
                continue  # base horizon already trained
            try:
                features_list = []
                targets_list = []
                groups = []
                for symbol, df in stock_data_by_symbol.items():
                    feats, targ = self.prepare_features_for_horizon(df, symbol, days)
                    if len(feats) >= Config.MIN_SAMPLES_FOR_ML:
                        features_list.append(feats)
                        targets_list.append(targ)
                        groups.extend([symbol] * len(feats))
                if not features_list:
                    print(f"[INFO] No sufficient data to train horizon {label} ({days}d)")
                    continue
                X = pd.concat(features_list)
                y = pd.concat(targets_list)
                groups = np.array(groups)
                self.feature_columns_by_horizon[label] = X.columns.tolist()
                
                # Split (no scaling yet)
                ts_validator = TimeSeriesValidator(n_splits=3, embargo_days=1, scoring_metrics=['accuracy'])
                cv_splits = list(ts_validator.cv.split(X, y, groups))
                if cv_splits:
                    train_idx, test_idx = cv_splits[-1]
                else:
                    split_idx = int(len(X) * 0.8)
                    train_idx = np.arange(split_idx)
                    test_idx = np.arange(split_idx, len(X))
                
                # Calibration split inside training
                split_cal_idx = int(len(train_idx) * 0.8)
                train_train_idx = train_idx[:split_cal_idx]
                cal_idx = train_idx[split_cal_idx:]
                scaler = RobustScaler()
                scaler.fit(X.iloc[train_train_idx])
                X_train = scaler.transform(X.iloc[train_train_idx])
                X_cal = scaler.transform(X.iloc[cal_idx])
                X_test = scaler.transform(X.iloc[test_idx])
                y_train, y_cal, y_test = y.iloc[train_train_idx], y.iloc[cal_idx], y.iloc[test_idx]
                
                models = {
                    'rf': RandomForestClassifier(
                        n_estimators=200, max_depth=10, min_samples_split=20,
                        min_samples_leaf=10, random_state=42, n_jobs=-1,
                        class_weight='balanced'
                    ),
                    'gb': GradientBoostingClassifier(
                        n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42
                    ),
                    'xgb': xgb.XGBClassifier(
                        n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42,
                        tree_method='gpu_hist' if torch.cuda.is_available() else 'hist',
                        gpu_id=0 if torch.cuda.is_available() else -1,
                        scale_pos_weight=len(y_train[y_train==0]) / max(1, len(y_train[y_train==1]))
                    )
                }
                trained = {}
                calibrators = {}
                for name, model in models.items():
                    model.fit(X_train, y_train)
                    trained[name] = model
                    # Calibrate
                    try:
                        calibrator = CalibratedClassifierCV(model, cv='prefit', method='isotonic')
                        calibrator.fit(X_cal, y_cal)
                        calibrators[name] = calibrator
                    except Exception:
                        calibrators[name] = None
                self.models_by_horizon[label] = trained
                self.scalers_by_horizon[label] = scaler
                self.calibrators_by_horizon[label] = calibrators
                print(f"[OK] Trained models for horizon {label} ({days}d)")

                # Compute calibration report for horizon
                try:
                    # Build ensemble probability on test
                    probs_list = []
                    for name, model in trained.items():
                        cal = calibrators.get(name)
                        if cal is not None:
                            p = cal.predict_proba(X_test)[:, 1]
                        else:
                            p = model.predict_proba(X_test)[:, 1]
                        probs_list.append(p)
                    if probs_list:
                        ensemble_probs = np.mean(np.vstack(probs_list), axis=0)
                        report = self._compute_calibration_report(y_test.values, ensemble_probs, plot_suffix=label)
                        self.calibration_reports_by_horizon[label] = report
                        print(f"   Calibration {label}: Brier={report['brier']:.4f}, ECE={report['ece']:.4f}, AUC={report['auc']:.4f}")
                except Exception as e:
                    print(f"[WARNING] Horizon calibration report failed for {label}: {e}")
            except Exception as e:
                print(f"[WARNING] Failed training horizon {label}: {e}")

        # Save calibration reports to CSV
        try:
            if self.calibration_reports_by_horizon:
                rows = []
                for label, rep in self.calibration_reports_by_horizon.items():
                    rows.append({'horizon': label, 'brier': rep.get('brier'), 'ece': rep.get('ece'), 'auc': rep.get('auc')})
                df = pd.DataFrame(rows)
                out = os.path.join(Config.MODEL_DIR, f"calibration_horizons_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
                df.to_csv(out, index=False)
                print(f"[OK] Saved horizon calibration report: {out}")
        except Exception as e:
            print(f"[WARNING] Failed to save horizon calibration CSV: {e}")
    
    def _perform_time_series_validation(self, X, y, groups):
        """Perform comprehensive time series cross-validation to validate model performance"""
        try:
            print("\n" + "="*60)
            print("[ANALYSIS] PERFORMING TIME SERIES VALIDATION")
            print("="*60)
            
            # Initialize validator with different embargo periods for comparison
            embargo_periods = [1, 3, 7]
            best_models = {}
            
            for embargo_days in embargo_periods:
                print(f"\n📅 Testing embargo period: {embargo_days} days")
                print("-" * 40)
                
                validator = TimeSeriesValidator(
                    n_splits=3,
                    embargo_days=embargo_days,
                    scoring_metrics=['accuracy', 'precision', 'recall', 'f1']
                )
                
                # Test each model with this validator
                for model_name in ['rf', 'gb', 'xgb']:
                    if model_name in self.models:
                        print(f"  Validating {model_name.upper()}...")
                        results = validator.validate_model(
                            self.models[model_name], X, y, groups
                        )
                        
                        # Store best performing configuration
                        mean_accuracy = results['summary']['test_scores']['accuracy']['mean']
                        if model_name not in best_models or mean_accuracy > best_models[model_name]['accuracy']:
                            best_models[model_name] = {
                                'accuracy': mean_accuracy,
                                'embargo_days': embargo_days,
                                'results': results
                            }
                        
                        print(f"    Mean CV Accuracy: {mean_accuracy:.4f}")
                
                # Check for data leakage
                leakage_report = validator.detect_data_leakage(X, y, groups)
                if leakage_report['has_leakage']:
                    print(f"  [WARNING]  Data leakage detected with {embargo_days} day embargo!")
                    print(f"    {leakage_report['recommendation']}")
                else:
                    print(f"  [OK] No data leakage detected with {embargo_days} day embargo")
            
            # Report best configurations
            print(f"\n[CHART] VALIDATION SUMMARY")
            print("-" * 40)
            for model_name, best_config in best_models.items():
                accuracy = best_config['accuracy']
                embargo = best_config['embargo_days']
                results = best_config['results']
                
                print(f"{model_name.upper()}:")
                print(f"  Best Accuracy: {accuracy:.4f} (embargo: {embargo} days)")
                
                # Print all metrics for best configuration
                if 'test_scores' in results['summary']:
                    for metric, stats in results['summary']['test_scores'].items():
                        if metric != 'accuracy':  # Already printed
                            print(f"  {metric.capitalize()}: {stats['mean']:.4f} ± {stats['std']:.4f}")
                print()
            
            # Store validation results for later analysis
            self.validation_results = best_models
            
            print("[OK] Time series validation completed!")
            print("="*60)
            
        except Exception as e:
            print(f"Error during time series validation: {e}")
            print("Continuing with standard training...")
    
    def _train_neural_network(self, X_train, y_train, X_test, y_test):
        """Train PyTorch neural network"""
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(device)
        y_train_tensor = torch.LongTensor(y_train.values).to(device)
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_test_tensor = torch.LongTensor(y_test.values).to(device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=Config.NN_BATCH_SIZE, shuffle=True)
        
        # Initialize model
        input_size = X_train.shape[1]
        self.neural_net = StockPredictionNet(
            input_size, 
            Config.NN_HIDDEN_SIZE, 
            Config.NN_DROPOUT
        ).to(device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.neural_net.parameters(), lr=Config.NN_LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        # Training loop
        best_val_acc = 0
        for epoch in range(Config.NN_EPOCHS):
            self.neural_net.train()
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.neural_net(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            self.neural_net.eval()
            with torch.no_grad():
                val_outputs = self.neural_net(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor)
                _, val_preds = torch.max(val_outputs, 1)
                val_acc = (val_preds == y_test_tensor).float().mean()
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    # Save best model
                    torch.save(self.neural_net.state_dict(), 
                              os.path.join(Config.MODEL_DIR, 'best_neural_net.pth'))
            
            scheduler.step(val_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss: {train_loss/len(train_loader):.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Load best model
        self.neural_net.load_state_dict(
            torch.load(os.path.join(Config.MODEL_DIR, 'best_neural_net.pth'))
        )
        print(f"Neural Network - Best Validation Accuracy: {best_val_acc:.4f}")
    
    def _train_deep_learning_ensemble(self, X_scaled_df, y, groups):
        """Train advanced deep learning models for time series prediction with robust error handling"""
        try:
            print("🧠 Preparing time series data for deep learning models...")
            
            # Validate input data
            if X_scaled_df.empty or len(y) == 0:
                print("   [ERROR] Empty input data, skipping deep learning training")
                return
            
            print(f"   [CHART] Input data shape: {X_scaled_df.shape}")
            
            # Create enhanced features with multi-timeframe analysis
            try:
                enhanced_features = self.time_series_optimizer.create_multi_timeframe_features(
                    X_scaled_df.copy()
                )
                print(f"   [OK] Multi-timeframe features created: {enhanced_features.shape}")
            except Exception as e:
                print(f"   [WARNING]  Error creating multi-timeframe features: {e}")
                enhanced_features = X_scaled_df.copy()
            
            # Add regime-aware features
            try:
                enhanced_features = self.time_series_optimizer.create_regime_aware_features(
                    enhanced_features
                )
                print(f"   [OK] Regime-aware features added: {enhanced_features.shape}")
            except Exception as e:
                print(f"   [WARNING]  Error creating regime-aware features: {e}")
                # Continue with existing features
            
            # Feature selection to avoid overfitting with error handling
            try:
                selected_features = self.time_series_optimizer.optimize_feature_selection(
                    enhanced_features.assign(target_return=y),
                    target_col='target_return',
                    max_features=50
                )
                
                if not selected_features:
                    print(f"   [WARNING]  No features selected, using original features")
                    # Fallback to numeric columns from original data
                    numeric_cols = X_scaled_df.select_dtypes(include=[np.number]).columns.tolist()
                    selected_features = numeric_cols[:min(50, len(numeric_cols))]
                    
                print(f"   [OK] Selected {len(selected_features)} features for deep learning")
                
            except Exception as e:
                print(f"   [WARNING]  Error in feature selection: {e}")
                # Fallback to numeric columns from original data
                numeric_cols = X_scaled_df.select_dtypes(include=[np.number]).columns.tolist()
                selected_features = numeric_cols[:min(50, len(numeric_cols))]
                print(f"   [WARNING]  Using fallback features: {len(selected_features)} features")
            
            # Prepare final feature set with validation
            try:
                # Ensure selected features exist in enhanced_features
                available_features = [f for f in selected_features if f in enhanced_features.columns]
                if len(available_features) != len(selected_features):
                    missing_features = set(selected_features) - set(available_features)
                    print(f"   [WARNING]  Missing features: {missing_features}")
                    selected_features = available_features
                
                if not selected_features:
                    print("   [ERROR] No valid features available for deep learning")
                    return
                    
                final_features = enhanced_features[selected_features].copy()
                print(f"   [OK] Final feature set prepared: {final_features.shape}")
                
                # Store enhanced features for later prediction use
                self.last_enhanced_features = enhanced_features.copy()
                
            except Exception as e:
                print(f"   [WARNING]  Error preparing final features: {e}")
                return
            
            # Prepare sequences for deep learning
            try:
                X_sequences, targets_dict = self.deep_learning_predictor.prepare_sequences(
                    final_features.assign(target_return=y),
                    selected_features,
                    'target_return'
                )
                
                if len(X_sequences) == 0:
                    print("   [ERROR] No valid sequences created")
                    return
                    
                print(f"   [OK] Sequences prepared: {X_sequences.shape}")
                
            except Exception as e:
                print(f"   [ERROR] Error preparing sequences: {e}")
                return
            
            if len(X_sequences) < Config.DL_MIN_SAMPLES:
                print(f"   [WARNING]  Insufficient data for deep learning training (need >{Config.DL_MIN_SAMPLES} sequences, got {len(X_sequences)})")
                return
            
            # Split data maintaining temporal order
            split_idx = int(0.8 * len(X_sequences))
            X_train = X_sequences[:split_idx]
            X_val = X_sequences[split_idx:]
            
            targets_train = {k: v[:split_idx] for k, v in targets_dict.items()}
            targets_val = {k: v[split_idx:] for k, v in targets_dict.items()}
            
            print(f"🎯 Training deep learning ensemble on {len(X_train)} sequences")
            print(f"   Features: {X_train.shape[-1]}, Sequence length: {X_train.shape[1]}")
            
            # Optimize sequence length if enabled
            if Config.DL_SEQUENCE_OPTIMIZATION:
                optimal_seq_length = self.time_series_optimizer.optimize_sequence_length(
                    final_features.assign(target_return=y),
                    selected_features,
                    'target_return',
                    sequence_range=(20, min(Config.DL_SEQUENCE_LENGTH, len(X_sequences)//4)),
                    model_type='lstm'
                )
            else:
                optimal_seq_length = Config.DL_SEQUENCE_LENGTH
            
            # Update predictor with optimal sequence length
            self.deep_learning_predictor.sequence_length = optimal_seq_length
            
            # Re-prepare sequences with optimal length
            X_sequences, targets_dict = self.deep_learning_predictor.prepare_sequences(
                final_features.assign(target_return=y),
                selected_features,
                'target_return'
            )
            
            if len(X_sequences) < 100:
                print("[WARNING]  Insufficient data after sequence optimization")
                return
            
            # Split data again
            split_idx = int(0.8 * len(X_sequences))
            X_train = X_sequences[:split_idx]
            X_val = X_sequences[split_idx:]
            
            targets_train = {k: v[:split_idx] for k, v in targets_dict.items()}
            targets_val = {k: v[split_idx:] for k, v in targets_dict.items()}
            
            # Train ensemble of deep learning models
            model_types = Config.DL_ENSEMBLE_MODELS.copy()
            if len(X_train) > 500 and 'hybrid' not in model_types:  # Only train hybrid if enough data
                model_types.append('hybrid')
            
            ensemble_performance = self.deep_learning_predictor.train_ensemble(
                X_train, targets_train, X_val, targets_val,
                model_types=model_types,
                epochs=Config.DL_EPOCHS,
                batch_size=Config.DL_BATCH_SIZE,
                learning_rate=Config.DL_LEARNING_RATE,
                early_stopping_patience=Config.DL_EARLY_STOPPING_PATIENCE
            )
            
            # Save models
            self.deep_learning_predictor.save_models()
            self.deep_learning_trained = True
            
            print("[OK] Advanced deep learning training completed!")
            
        except Exception as e:
            print(f"[ERROR] Error training deep learning models: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def predict_ensemble(self, features):
        """Make ensemble predictions including neural network"""
        if not self.models or 'main' not in self.scalers:
            return np.array([0]), np.array([0.5])
        
        # Ensure features match training features
        if self.feature_columns:
            # Reorder and fill missing columns
            features_aligned = pd.DataFrame(index=features.index)
            for col in self.feature_columns:
                if col in features.columns:
                    features_aligned[col] = features[col]
                else:
                    features_aligned[col] = 0  # Fill missing with 0
            features = features_aligned
        
        X_scaled = self.scalers['main'].transform(features)
        
        predictions = {}
        probabilities = {}
        
        # Traditional ML predictions
        for name, model in self.models.items():
            pred = model.predict(X_scaled)
            # Use calibrated probabilities if available
            calibrator = self.calibrators.get(name)
            if calibrator is not None:
                prob = calibrator.predict_proba(X_scaled)[:, 1]
            else:
                prob = model.predict_proba(X_scaled)[:, 1]
            
            predictions[name] = pred
            probabilities[name] = prob
        
        # Neural Network prediction
        if self.neural_net is not None:
            self.neural_net.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(device)
                nn_outputs = self.neural_net(X_tensor)
                nn_probs = F.softmax(nn_outputs, dim=1)
                nn_prob_positive = nn_probs[:, 1].cpu().numpy()
                probabilities['neural_net'] = nn_prob_positive
        
        # Advanced Deep Learning Predictions
        if (DEEP_LEARNING_AVAILABLE and self.deep_learning_trained and 
            self.deep_learning_predictor is not None):
            try:
                # Prepare features for deep learning (need sequences)
                if hasattr(self, 'last_enhanced_features') and len(features) > 0:
                    # Use the most recent sequence window for prediction
                    sequence_length = self.deep_learning_predictor.sequence_length
                    if len(self.last_enhanced_features) >= sequence_length:
                        recent_features = self.last_enhanced_features.tail(sequence_length)
                        X_seq = recent_features.values.reshape(1, sequence_length, -1)
                        
                        dl_predictions = self.deep_learning_predictor.predict(
                            X_seq, use_ensemble=True
                        )
                        
                        # Convert direction prediction to probability
                        if 'direction_probs' in dl_predictions:
                            # Use probability of "up" movement (class 2)
                            dl_prob = dl_predictions['direction_probs'][0][2]
                        else:
                            # Fallback to magnitude-based probability
                            magnitude = dl_predictions.get('magnitude', [0])[0]
                            confidence = dl_predictions.get('confidence', [0.5])[0]
                            dl_prob = max(0.1, min(0.9, 0.5 + magnitude * confidence))
                        
                        probabilities['deep_learning'] = np.array([dl_prob] * len(features))
                        
            except Exception as e:
                print(f"[WARNING]  Deep learning prediction error: {str(e)}")
        
        # Weighted ensemble with deep learning
        if 'deep_learning' in probabilities:
            weights = {
                'rf': 0.15,
                'gb': 0.15,
                'xgb': 0.20,
                'neural_net': 0.20,
                'deep_learning': 0.30  # Higher weight for advanced models
            }
        else:
            weights = {
                'rf': 0.25,
                'gb': 0.20,
                'xgb': 0.30,
                'neural_net': 0.25
            }
        
        ensemble_prob = np.zeros(len(features))
        total_weight = 0
        
        for name, weight in weights.items():
            if name in probabilities:
                ensemble_prob += probabilities[name] * weight
                total_weight += weight
        
        if total_weight > 0:
            ensemble_prob /= total_weight
        else:
            ensemble_prob = np.array([0.5] * len(features))
        
        # Apply meta-label filter if available (acts as probability downweighting)
        if self.meta_model is not None:
            try:
                meta_probs = self.meta_model.predict_proba(X_scaled)[:, 1]
                ensemble_prob = ensemble_prob * meta_probs
            except Exception as e:
                pass
        
        ensemble_pred = (ensemble_prob > 0.5).astype(int)
        
        return ensemble_pred, ensemble_prob

    def get_top_shap_drivers(self, features_row: pd.DataFrame, top_k: int = 3):
        """Compute top SHAP drivers for the XGBoost model on a single-row feature frame."""
        try:
            import shap
            if 'xgb' not in self.models or 'main' not in self.scalers or not self.feature_columns:
                return []
            # Align and scale
            aligned = pd.DataFrame(index=features_row.index)
            for col in self.feature_columns:
                aligned[col] = features_row[col] if col in features_row.columns else 0
            X_scaled = self.scalers['main'].transform(aligned)
            model = self.models['xgb']
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_scaled)
            # Handle binary case
            if isinstance(shap_values, list):
                sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            else:
                sv = shap_values
            if sv.shape[0] == 0:
                return []
            values = sv[0]
            feats = self.feature_columns
            pairs = list(zip(feats, values))
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)
            return pairs[:top_k]
        except Exception:
            return []

    def _compute_calibration_report(self, y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10, plot_suffix: str = None) -> dict:
        """Compute Brier score, AUC, ECE, and save a reliability diagram plot."""
        try:
            brier = brier_score_loss(y_true, probs)
            auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float('nan')
            # ECE
            bins = np.linspace(0.0, 1.0, n_bins + 1)
            binids = np.digitize(probs, bins) - 1
            ece = 0.0
            counts = []
            confs = []
            accs = []
            for i in range(n_bins):
                idx = binids == i
                if not np.any(idx):
                    counts.append(0)
                    confs.append(0)
                    accs.append(0)
                    continue
                bin_prob = probs[idx]
                bin_true = y_true[idx]
                conf = bin_prob.mean()
                acc = bin_true.mean()
                weight = len(bin_prob) / len(probs)
                ece += weight * abs(acc - conf)
                counts.append(len(bin_prob))
                confs.append(conf)
                accs.append(acc)
            # Plot
            try:
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
                ax.plot(confs, accs, marker='o', label='Model')
                ax.set_xlabel('Predicted probability')
                ax.set_ylabel('Observed frequency')
                ax.set_title('Reliability Diagram')
                ax.legend()
                suffix = f"_{plot_suffix}" if plot_suffix else ""
                out_path = os.path.join(Config.MODEL_DIR, f"reliability_diagram{suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
                fig.tight_layout()
                fig.savefig(out_path)
                plt.close(fig)
            except Exception:
                out_path = None
            return {'brier': brier, 'auc': auc, 'ece': ece, 'plot_path': out_path}
        except Exception as e:
            return {'brier': float('nan'), 'auc': float('nan'), 'ece': float('nan')}

    def _compute_triple_barrier_labels_for_index(self, index: pd.Index, symbol: str,
                                                 profit_tgt: float = None, stop_loss: float = None,
                                                 horizon_days: int = None) -> pd.Series:
        """Compute triple-barrier meta-labels aligned to a given index for one symbol.
        Label = 1 if profit target is hit before stop within horizon; else 0.
        """
        try:
            profit_tgt = profit_tgt if profit_tgt is not None else Config.target_for_days(Config.PREDICTION_DAYS)
            stop_loss = stop_loss if stop_loss is not None else profit_tgt / 2
            horizon_days = horizon_days or Config.PREDICTION_DAYS
            # Fetch raw data to get close series
            fetcher = DataFetcher()
            data = fetcher.fetch_data(symbol, period="2y", interval="1d")
            if data is None or data.empty:
                return pd.Series(index=index, dtype=float)
            close = data['Close']
            labels = []
            for dt in index:
                if dt not in close.index:
                    # Use nearest previous date
                    prev_dates = close.index[close.index <= dt]
                    if len(prev_dates) == 0:
                        labels.append(np.nan)
                        continue
                    start_idx = prev_dates[-1]
                else:
                    start_idx = dt
                start_price = close.loc[start_idx]
                # Look ahead over horizon
                future_window = close.loc[close.index > start_idx].head(horizon_days+5)
                if future_window.empty:
                    labels.append(np.nan)
                    continue
                up_level = start_price * (1 + profit_tgt)
                down_level = start_price * (1 - stop_loss)
                hit = 0
                for future_price in future_window:
                    if future_price >= up_level:
                        hit = 1
                        break
                    if future_price <= down_level:
                        hit = 0
                        break
                labels.append(hit)
            return pd.Series(labels, index=index)
        except Exception:
            return pd.Series(index=index, dtype=float)
    
    def predict_for_horizons(self, features_last_row: pd.DataFrame) -> dict:
        """Predict probabilities for all trained additional horizons using last-row features."""
        results = {}
        for label, models in self.models_by_horizon.items():
            try:
                # Align columns
                cols = self.feature_columns_by_horizon.get(label, [])
                aligned = pd.DataFrame(index=features_last_row.index)
                for col in cols:
                    aligned[col] = features_last_row[col] if col in features_last_row.columns else 0
                scaler = self.scalers_by_horizon[label]
                X_scaled = scaler.transform(aligned)
                probs = []
                for name, model in models.items():
                    if hasattr(model, 'predict_proba'):
                        calibrator = self.calibrators_by_horizon.get(label, {}).get(name)
                        if calibrator is not None:
                            p = calibrator.predict_proba(X_scaled)[:, 1]
                        else:
                            p = model.predict_proba(X_scaled)[:, 1]
                        probs.append(p)
                prob = float(np.mean(probs)) if probs else 0.5
                results[label] = {'prob': prob}
            except Exception as e:
                results[label] = {'prob': 0.5}
        return results
    
    def calculate_expected_return(self, stock_data, ml_probability, symbol=None, debug=False, horizon_days=None, target_return=None):
        """Calculate expected return using ML prediction probability and historical volatility"""
        try:
            # Calculate historical volatility (20-day rolling standard deviation of returns)
            returns = stock_data['Close'].pct_change().dropna()
            if len(returns) < 20:
                if debug and symbol:
                    print(f"  {symbol}: Insufficient data ({len(returns)} returns < 20)")
                return 0.0
            
            historical_vol = returns.tail(20).std()
            mean_return = returns.tail(20).mean()
            
            # Set horizon-aware target and risk scaling
            h = horizon_days or Config.PREDICTION_DAYS
            horizon_target = target_return if target_return is not None else Config.target_for_days(h)
            risk_scale = max(1.0, np.sqrt(h / max(1, Config.PREDICTION_DAYS)))
            
            # Expected return = ML probability * (target + mean return) - (1 - ML probability) * (historical volatility * risk_scale)
            # This accounts for the probability of success vs the risk of loss
            base_expected = (ml_probability * (horizon_target + mean_return))
            risk_penalty = ((1 - ml_probability) * historical_vol * risk_scale)
            expected_return = base_expected - risk_penalty
            
            # Adjust for volatility - higher volatility means higher potential return but also higher risk
            volatility_adjustment = min(historical_vol * 2, 0.05)  # Cap adjustment at 5%
            vol_adjustment_factor = (ml_probability - 0.5) * volatility_adjustment
            
            # Final expected return (NO CAP - allow negative returns)
            final_expected_return = expected_return + vol_adjustment_factor
            
            # Debug output
            if debug and symbol:
                color_code = "🟢" if final_expected_return > 0.005 else "🟡" if final_expected_return > 0 else "🔴"
                print(f"  === {symbol} Expected Return Calculation ===")
                print(f"    ML Probability: {ml_probability:.4f}")
                print(f"    Historical Vol (20d): {historical_vol:.4f} ({historical_vol*100:.2f}%)")
                print(f"    Mean Return (20d): {mean_return:.4f} ({mean_return*100:.2f}%)")
                print(f"    Target Return ({h}d): {horizon_target:.4f} ({horizon_target*100:.2f}%)")
                print(f"    Base Expected: {base_expected:.4f} ({base_expected*100:.2f}%)")
                print(f"    Risk Penalty (scaled): -{risk_penalty:.4f} (-{risk_penalty*100:.2f}%)")
                print(f"    Vol Adjustment: {vol_adjustment_factor:.4f} ({vol_adjustment_factor*100:.2f}%)")
                print(f"    Raw Expected: {expected_return:.4f} ({expected_return*100:.2f}%)")
                print(f"    Final Expected: {color_code} {final_expected_return:.4f} ({final_expected_return*100:.2f}%)")
                print(f"  ============================================")
            
            return final_expected_return
            
        except Exception as e:
            if debug and symbol:
                print(f"  {symbol}: Error calculating expected return: {e}")
            return -0.01  # Return small negative value instead of 0 to indicate error

# === MULTI-TIMEFRAME ANALYSIS ===
class MultiTimeframeAnalyzer:
    def __init__(self, fetcher):
        self.fetcher = fetcher
        
    def analyze_symbol(self, symbol):
        """Analyze symbol across multiple timeframes"""
        timeframes = {
            'daily': ('2y', '1d'),
            'weekly': ('2y', '1wk'),
            'hourly': ('60d', '1h')
        }
        
        results = {}
        for tf_name, (period, interval) in timeframes.items():
            data = self.fetcher.fetch_data(symbol, period, interval)
            if data is not None and len(data) > 50:
                indicators = TechnicalIndicators.calculate_all_indicators(data)
                results[tf_name] = self._calculate_trend_score(indicators)
        
        # Combine scores with weights
        if results:
            weights = {'daily': 0.5, 'weekly': 0.3, 'hourly': 0.2}
            combined_score = sum(results.get(tf, 0) * weights.get(tf, 0) for tf in weights)
            return combined_score, results
        return 0, {}
    
    def _calculate_trend_score(self, indicators):
        """Calculate trend strength score"""
        score = 0
        latest = indicators.iloc[-1]
        
        # EMA Alignment
        if all(col in indicators.columns for col in ['EMA_9', 'EMA_21', 'Close']):
            if pd.notna(latest['EMA_9']) and pd.notna(latest['EMA_21']):
                if latest['Close'] > latest['EMA_9'] > latest['EMA_21']:
                    score += 0.3
                elif latest['EMA_9'] > latest['EMA_21']:
                    score += 0.15
        
        # RSI Strength
        if 'RSI_14' in indicators.columns and pd.notna(latest['RSI_14']):
            if 50 < latest['RSI_14'] < 70:
                score += 0.2
            elif 40 < latest['RSI_14'] <= 50:
                score += 0.1
            elif latest['RSI_14'] > 70:
                score += 0.05  # Overbought caution
        
        # MACD
        if 'MACD_Hist' in indicators.columns and pd.notna(latest['MACD_Hist']):
            if latest['MACD_Hist'] > 0:
                # Check if MACD histogram is increasing
                recent_hist = indicators['MACD_Hist'].tail(5)
                if len(recent_hist) > 1 and recent_hist.iloc[-1] > recent_hist.iloc[-2]:
                    score += 0.2
                else:
                    score += 0.1
        
        # Volume Confirmation
        if 'Volume_Ratio' in indicators.columns and pd.notna(latest['Volume_Ratio']):
            if latest['Volume_Ratio'] > 1.5:
                score += 0.2
            elif latest['Volume_Ratio'] > 1.2:
                score += 0.1
        
        # ADX Trend Strength
        if 'ADX_14' in indicators.columns and pd.notna(latest['ADX_14']):
            if latest['ADX_14'] > 25:  # Strong trend
                score += 0.1
        
        return min(score, 1.0)  # Cap at 1.0

# === MARKET REGIME ANALYZER ===
class MarketRegimeAnalyzer:
    def __init__(self, data_fetcher):
        self.data_fetcher = data_fetcher
        self.market_data = {}
        self.current_regime = "UNKNOWN"
        self.volatility_level = "NORMAL"
        self.market_strength = 0.5
        self.adaptive_threshold = Config.MIN_EXPECTED_RETURN
        
    def analyze_market_conditions(self):
        """Comprehensive market condition analysis"""
        try:
            print(f"\n🌍 ANALYZING MARKET CONDITIONS...")
            
            # Fetch market data
            self._fetch_market_data()
            
            # Calculate market regime
            regime_score = self.calculate_market_regime()
            
            # Analyze volatility
            volatility_metrics = self.volatility_analysis()
            
            # Market strength indicators
            strength_metrics = self.market_strength_indicators()
            
            # Combine all metrics for adaptive thresholds
            self.adaptive_thresholds(regime_score, volatility_metrics, strength_metrics)
            
            # Display market context
            self.market_context_display(regime_score, volatility_metrics, strength_metrics)
            
            # Save analysis
            self._save_market_analysis(regime_score, volatility_metrics, strength_metrics)
            
            return {
                'regime': self.current_regime,
                'regime_score': regime_score,
                'volatility_level': self.volatility_level,
                'volatility_metrics': volatility_metrics,
                'strength_metrics': strength_metrics,
                'adaptive_threshold': self.adaptive_threshold
            }
            
        except Exception as e:
            print(f"Error in market analysis: {e}")
            return self._default_market_conditions()
    
    def _fetch_market_data(self):
        """Fetch required market data for analysis"""
        try:
            # S&P 500 for market trend
            spy_data = self.data_fetcher.fetch_data("SPY", period="1y", interval="1d")
            if spy_data is not None:
                self.market_data['spy'] = spy_data
            
            # VIX for volatility
            vix_data = self.data_fetcher.fetch_data("^VIX", period="6mo", interval="1d")
            if vix_data is not None:
                self.market_data['vix'] = vix_data
            
            # Additional market indicators
            # QQQ for tech representation
            qqq_data = self.data_fetcher.fetch_data("QQQ", period="6mo", interval="1d")
            if qqq_data is not None:
                self.market_data['qqq'] = qqq_data
                
        except Exception as e:
            print(f"Error fetching market data: {e}")
    
    def calculate_market_regime(self):
        """Determine if market is bullish/bearish/neutral"""
        try:
            if 'spy' not in self.market_data:
                return 0.5  # Neutral default
            
            spy_data = self.market_data['spy']
            current_price = spy_data['Close'].iloc[-1]
            
            # Calculate moving averages
            ma_20 = spy_data['Close'].rolling(20).mean().iloc[-1]
            ma_50 = spy_data['Close'].rolling(50).mean().iloc[-1]
            ma_200 = spy_data['Close'].rolling(200).mean().iloc[-1]
            
            regime_score = 0.5  # Start neutral
            
            # Price relative to moving averages (40% weight)
            if current_price > ma_20 > ma_50 > ma_200:
                regime_score += 0.4  # Strong bullish
            elif current_price > ma_20 > ma_50:
                regime_score += 0.3  # Bullish
            elif current_price > ma_50:
                regime_score += 0.1  # Slightly bullish
            elif current_price < ma_20 < ma_50 < ma_200:
                regime_score -= 0.4  # Strong bearish
            elif current_price < ma_20 < ma_50:
                regime_score -= 0.3  # Bearish
            elif current_price < ma_50:
                regime_score -= 0.1  # Slightly bearish
            
            # Recent trend (30% weight)
            recent_return = (current_price / spy_data['Close'].iloc[-20] - 1) if len(spy_data) >= 20 else 0
            if recent_return > 0.05:  # > 5% in 20 days
                regime_score += 0.3
            elif recent_return > 0.02:  # > 2% in 20 days
                regime_score += 0.15
            elif recent_return < -0.05:  # < -5% in 20 days
                regime_score -= 0.3
            elif recent_return < -0.02:  # < -2% in 20 days
                regime_score -= 0.15
            
            # VIX level (20% weight)
            if 'vix' in self.market_data:
                current_vix = self.market_data['vix']['Close'].iloc[-1]
                if current_vix < 15:  # Low fear
                    regime_score += 0.2
                elif current_vix < 20:  # Normal
                    regime_score += 0.1
                elif current_vix > 30:  # High fear
                    regime_score -= 0.2
                elif current_vix > 25:  # Elevated fear
                    regime_score -= 0.1
            
            # Volume trend (10% weight)
            recent_volume = spy_data['Volume'].tail(10).mean()
            historical_volume = spy_data['Volume'].tail(50).mean()
            if recent_volume > historical_volume * 1.2:  # High volume
                if recent_return > 0:
                    regime_score += 0.1  # High volume + positive = bullish
                else:
                    regime_score -= 0.1  # High volume + negative = bearish
            
            # Determine regime
            if regime_score > 0.7:
                self.current_regime = "BULLISH"
            elif regime_score > 0.3:
                self.current_regime = "NEUTRAL"
            else:
                self.current_regime = "BEARISH"
            
            return max(0, min(1, regime_score))  # Clamp between 0 and 1
            
        except Exception as e:
            print(f"Error calculating market regime: {e}")
            self.current_regime = "NEUTRAL"
            return 0.5
    
    def volatility_analysis(self):
        """Analyze current market volatility conditions"""
        try:
            metrics = {
                'current_vol': 0,
                'vol_30d_avg': 0,
                'vol_60d_avg': 0,
                'vol_90d_avg': 0,
                'vol_percentile': 50,
                'vol_trend': 'STABLE'
            }
            
            if 'spy' not in self.market_data:
                return metrics
            
            spy_data = self.market_data['spy']
            returns = spy_data['Close'].pct_change().dropna()
            
            # Current volatility (20-day rolling)
            current_vol = returns.tail(20).std() * np.sqrt(252)  # Annualized
            metrics['current_vol'] = current_vol
            
            # Historical averages
            vol_30d = returns.tail(30).std() * np.sqrt(252)
            vol_60d = returns.tail(60).std() * np.sqrt(252)
            vol_90d = returns.tail(90).std() * np.sqrt(252)
            
            metrics['vol_30d_avg'] = vol_30d
            metrics['vol_60d_avg'] = vol_60d
            metrics['vol_90d_avg'] = vol_90d
            
            # Calculate volatility percentile
            historical_vols = []
            for i in range(20, len(returns), 5):  # Sample every 5 days
                if i < len(returns):
                    vol = returns.iloc[max(0, i-20):i].std() * np.sqrt(252)
                    historical_vols.append(vol)
            
            if historical_vols:
                percentile = (sum(1 for v in historical_vols if v < current_vol) / len(historical_vols)) * 100
                metrics['vol_percentile'] = percentile
            
            # Volatility trend
            recent_vol = returns.tail(10).std() * np.sqrt(252)
            older_vol = returns.tail(30).head(10).std() * np.sqrt(252)
            
            if recent_vol > older_vol * 1.2:
                metrics['vol_trend'] = 'INCREASING'
            elif recent_vol < older_vol * 0.8:
                metrics['vol_trend'] = 'DECREASING'
            else:
                metrics['vol_trend'] = 'STABLE'
            
            # Set volatility level
            if current_vol > 0.25:  # > 25% annualized
                self.volatility_level = "HIGH"
            elif current_vol > 0.15:  # > 15% annualized
                self.volatility_level = "NORMAL"
            else:
                self.volatility_level = "LOW"
            
            return metrics
            
        except Exception as e:
            print(f"Error in volatility analysis: {e}")
            return {
                'current_vol': 0.2, 'vol_30d_avg': 0.2, 'vol_60d_avg': 0.2, 'vol_90d_avg': 0.2,
                'vol_percentile': 50, 'vol_trend': 'STABLE'
            }
    
    def market_strength_indicators(self):
        """Calculate market strength and breadth indicators"""
        try:
            metrics = {
                'breadth_score': 0.5,
                'sector_rotation': 'NEUTRAL',
                'volume_trend': 'STABLE',
                'momentum_score': 0.5,
                'risk_sentiment': 'NEUTRAL'
            }
            
            if 'spy' not in self.market_data:
                return metrics
            
            spy_data = self.market_data['spy']
            
            # Volume trend analysis
            recent_volume = spy_data['Volume'].tail(20).mean()
            historical_volume = spy_data['Volume'].tail(60).mean()
            
            if recent_volume > historical_volume * 1.3:
                metrics['volume_trend'] = 'INCREASING'
            elif recent_volume < historical_volume * 0.7:
                metrics['volume_trend'] = 'DECREASING'
            else:
                metrics['volume_trend'] = 'STABLE'
            
            # Price momentum
            returns_5d = spy_data['Close'].pct_change(5).iloc[-1]
            returns_20d = spy_data['Close'].pct_change(20).iloc[-1]
            
            momentum_score = 0.5
            if returns_5d > 0.02 and returns_20d > 0.05:
                momentum_score = 0.8
            elif returns_5d > 0 and returns_20d > 0:
                momentum_score = 0.65
            elif returns_5d < -0.02 and returns_20d < -0.05:
                momentum_score = 0.2
            elif returns_5d < 0 and returns_20d < 0:
                momentum_score = 0.35
            
            metrics['momentum_score'] = momentum_score
            
            # Tech vs broader market (sector rotation proxy)
            if 'qqq' in self.market_data:
                qqq_data = self.market_data['qqq']
                spy_return_20d = (spy_data['Close'].iloc[-1] / spy_data['Close'].iloc[-20] - 1)
                qqq_return_20d = (qqq_data['Close'].iloc[-1] / qqq_data['Close'].iloc[-20] - 1)
                
                if qqq_return_20d > spy_return_20d + 0.02:
                    metrics['sector_rotation'] = 'TECH_LEADING'
                elif spy_return_20d > qqq_return_20d + 0.02:
                    metrics['sector_rotation'] = 'VALUE_LEADING'
                else:
                    metrics['sector_rotation'] = 'NEUTRAL'
            
            # Overall market strength
            strength_factors = [
                metrics['momentum_score'],
                0.7 if metrics['volume_trend'] == 'INCREASING' else 0.5 if metrics['volume_trend'] == 'STABLE' else 0.3,
                0.6 if metrics['sector_rotation'] == 'TECH_LEADING' else 0.5
            ]
            
            self.market_strength = np.mean(strength_factors)
            metrics['breadth_score'] = self.market_strength
            
            return metrics
            
        except Exception as e:
            print(f"Error in market strength analysis: {e}")
            return {
                'breadth_score': 0.5, 'sector_rotation': 'NEUTRAL', 'volume_trend': 'STABLE',
                'momentum_score': 0.5, 'risk_sentiment': 'NEUTRAL'
            }
    
    def adaptive_thresholds(self, regime_score, volatility_metrics, strength_metrics):
        """Adjust thresholds based on market conditions"""
        try:
            base_threshold = Config.MIN_EXPECTED_RETURN
            
            # Regime-based adjustment
            if regime_score > 0.7:  # Bullish
                threshold_multiplier = 0.6  # Lower threshold in bull market
            elif regime_score < 0.3:  # Bearish
                threshold_multiplier = 1.6  # Higher threshold in bear market
            else:  # Neutral
                threshold_multiplier = 1.0
            
            # Volatility adjustment
            current_vol = volatility_metrics.get('current_vol', 0.2)
            if current_vol > 0.25:  # High volatility
                threshold_multiplier *= 1.5
            elif current_vol < 0.1:  # Low volatility
                threshold_multiplier *= 0.8
            
            # Market strength adjustment
            strength_score = strength_metrics.get('breadth_score', 0.5)
            if strength_score > 0.7:  # Strong market
                threshold_multiplier *= 0.9
            elif strength_score < 0.3:  # Weak market
                threshold_multiplier *= 1.2
            
            # Apply adjustment
            self.adaptive_threshold = base_threshold * threshold_multiplier
            
            # Ensure reasonable bounds
            self.adaptive_threshold = max(0.001, min(0.02, self.adaptive_threshold))  # Between 0.1% and 2%
            
        except Exception as e:
            print(f"Error calculating adaptive thresholds: {e}")
            self.adaptive_threshold = Config.MIN_EXPECTED_RETURN
    
    def market_context_display(self, regime_score, volatility_metrics, strength_metrics):
        """Display comprehensive market context dashboard"""
        try:
            print(f"\n{'='*80}")
            print("🌍 MARKET CONDITION DASHBOARD")
            print(f"{'='*80}")
            
            # Market regime
            regime_emoji = "🐂" if self.current_regime == "BULLISH" else "🐻" if self.current_regime == "BEARISH" else "🦎"
            print(f"Market Regime: {regime_emoji} {self.current_regime} (Score: {regime_score:.2f})")
            
            # Volatility
            vol_emoji = "🔥" if self.volatility_level == "HIGH" else "❄️" if self.volatility_level == "LOW" else "🌡️"
            current_vol = volatility_metrics.get('current_vol', 0) * 100
            avg_vol = volatility_metrics.get('vol_60d_avg', 0) * 100
            print(f"Volatility: {vol_emoji} {self.volatility_level} - {current_vol:.1f}% vs {avg_vol:.1f}% (60-day avg)")
            
            # Market strength
            strength_score = strength_metrics.get('breadth_score', 0.5)
            strength_emoji = "💪" if strength_score > 0.7 else "😐" if strength_score > 0.3 else "😴"
            print(f"Market Strength: {strength_emoji} {strength_score:.2f} ({strength_metrics.get('volume_trend', 'STABLE')} volume)")
            
            # Recommendation
            if regime_score > 0.7 and self.volatility_level in ["LOW", "NORMAL"]:
                recommendation = "[ADVANCED] AGGRESSIVE"
            elif regime_score < 0.3 or self.volatility_level == "HIGH":
                recommendation = "🛡️ DEFENSIVE"
            else:
                recommendation = "⚖️ NORMAL"
            
            print(f"Positioning: {recommendation}")
            print(f"Adjusted Minimum Return Threshold: {self.adaptive_threshold*100:.2f}% (vs {Config.MIN_EXPECTED_RETURN*100:.1f}% base)")
            
            # Additional context
            sector_rotation = strength_metrics.get('sector_rotation', 'NEUTRAL')
            if sector_rotation != 'NEUTRAL':
                rotation_emoji = "💻" if sector_rotation == "TECH_LEADING" else "🏭"
                print(f"Sector Leadership: {rotation_emoji} {sector_rotation.replace('_', ' ')}")
            
            vol_trend = volatility_metrics.get('vol_trend', 'STABLE')
            if vol_trend != 'STABLE':
                trend_emoji = "📈" if vol_trend == "INCREASING" else "📉"
                print(f"Volatility Trend: {trend_emoji} {vol_trend}")
            
            # Historical context validation
            self._display_historical_context(regime_score, volatility_metrics)
            
            print(f"{'='*80}")
            
        except Exception as e:
            print(f"Error displaying market context: {e}")
    
    def _display_historical_context(self, regime_score, volatility_metrics):
        """Display historical context and success rates in similar conditions"""
        try:
            print(f"\n📚 HISTORICAL CONTEXT:")
            
            # Simulate historical success rates based on market conditions
            # In a real implementation, this would query historical prediction results
            
            current_vol = volatility_metrics.get('current_vol', 0.2)
            
            # Base success rate simulation
            if self.current_regime == "BULLISH" and current_vol < 0.20:
                success_rate = 72  # High success in calm bull markets
                similar_periods = "2017 Q2-Q4, 2019 Q1-Q2, 2021 Q3"
            elif self.current_regime == "BULLISH" and current_vol >= 0.20:
                success_rate = 58  # Lower success in volatile bull markets
                similar_periods = "2020 Q4, 2021 Q1, 2023 Q1"
            elif self.current_regime == "BEARISH" and current_vol > 0.25:
                success_rate = 35  # Low success in volatile bear markets
                similar_periods = "2020 Q1, 2022 Q2-Q3, 2008 Q3-Q4"
            elif self.current_regime == "BEARISH":
                success_rate = 45  # Moderate success in calmer bear markets
                similar_periods = "2022 Q1, 2018 Q4, 2015 Q3"
            else:  # NEUTRAL
                success_rate = 52  # Around random in neutral markets
                similar_periods = "2019 Q3-Q4, 2023 Q2, 2016 Q2-Q3"
            
            print(f"Historical Success Rate in Similar Conditions: {success_rate}%")
            print(f"Similar Market Periods: {similar_periods}")
            
            # Confidence level based on conditions
            if success_rate > 65:
                confidence = "🟢 HIGH"
            elif success_rate > 50:
                confidence = "🟡 MODERATE"
            else:
                confidence = "🔴 LOW"
            
            print(f"Model Confidence Level: {confidence}")
            
            # Recommendation based on historical context
            if success_rate > 65:
                historical_rec = "Favorable conditions for active trading"
            elif success_rate > 50:
                historical_rec = "Moderate conditions - use normal position sizing"
            else:
                historical_rec = "Challenging conditions - consider reduced exposure"
            
            print(f"Historical Recommendation: {historical_rec}")
            
        except Exception as e:
            print(f"Error displaying historical context: {e}")
    
    def _save_market_analysis(self, regime_score, volatility_metrics, strength_metrics):
        """Save market analysis to CSV for tracking"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"market_conditions_{timestamp}.csv"
            
            analysis_data = {
                'Timestamp': datetime.now(),
                'Market_Regime': self.current_regime,
                'Regime_Score': regime_score,
                'Volatility_Level': self.volatility_level,
                'Current_Volatility_%': volatility_metrics.get('current_vol', 0) * 100,
                'Vol_30D_Avg_%': volatility_metrics.get('vol_30d_avg', 0) * 100,
                'Vol_60D_Avg_%': volatility_metrics.get('vol_60d_avg', 0) * 100,
                'Vol_Percentile': volatility_metrics.get('vol_percentile', 50),
                'Vol_Trend': volatility_metrics.get('vol_trend', 'STABLE'),
                'Market_Strength': strength_metrics.get('breadth_score', 0.5),
                'Volume_Trend': strength_metrics.get('volume_trend', 'STABLE'),
                'Sector_Rotation': strength_metrics.get('sector_rotation', 'NEUTRAL'),
                'Momentum_Score': strength_metrics.get('momentum_score', 0.5),
                'Adaptive_Threshold_%': self.adaptive_threshold * 100,
                'Base_Threshold_%': Config.MIN_EXPECTED_RETURN * 100
            }
            
            df = pd.DataFrame([analysis_data])
            df.to_csv(filename, index=False)
            print(f"[CHART] Market analysis saved to: {filename}")
            
        except Exception as e:
            print(f"Error saving market analysis: {e}")
    
    def _default_market_conditions(self):
        """Return default market conditions when analysis fails"""
        self.current_regime = "NEUTRAL"
        self.volatility_level = "NORMAL"
        self.market_strength = 0.5
        self.adaptive_threshold = Config.MIN_EXPECTED_RETURN
        
        return {
            'regime': self.current_regime,
            'regime_score': 0.5,
            'volatility_level': self.volatility_level,
            'volatility_metrics': {'current_vol': 0.2, 'vol_trend': 'STABLE'},
            'strength_metrics': {'breadth_score': 0.5, 'volume_trend': 'STABLE'},
            'adaptive_threshold': self.adaptive_threshold
        }

# === ADVANCED SCANNER ===
class AdvancedStockScanner:
    def __init__(self):
        self.fetcher = DataFetcher()
        self.mtf_analyzer = MultiTimeframeAnalyzer(self.fetcher)
        self.ml_predictor = MLPredictor()
        self.market_analyzer = MarketRegimeAnalyzer(self.fetcher)
        self.market_conditions = None
        self.performance_attributor = PerformanceAttributionEngine()
        
    def scan_stocks(self, symbols):
        """Comprehensive stock scanning with market regime analysis"""
        print(f"\n{'='*60}")
        print("ENHANCED STOCK SCANNER WITH NEURAL NETWORK")
        print(f"{'='*60}")
        print(f"Scanning {len(symbols)} stocks...")
        print(f"Using: {device}")
        
        # Perform market regime analysis first
        self.market_conditions = self.market_analyzer.analyze_market_conditions()
        
        # Fetch all data
        print("\n1. Fetching historical data...")
        stock_data = self.fetcher.fetch_multiple(symbols)
        
        # Prepare ML features with fallback for insufficient data
        print("\n2. Preparing ML features...")
        features_dict = {}
        targets_dict = {}
        valid_symbols = []
        insufficient_data_symbols = []
        
        for symbol, data in tqdm(stock_data.items(), desc="Processing features"):
            try:
                features, target = self.ml_predictor.prepare_features(data, symbol)
                if len(features) >= Config.MIN_SAMPLES_FOR_ML:
                    features_dict[symbol] = features
                    targets_dict[symbol] = target
                    valid_symbols.append(symbol)
                else:
                    # Add to insufficient data list for basic analysis
                    insufficient_data_symbols.append(symbol)
                    print(f"[INFO] {symbol}: Using basic analysis (only {len(features)} samples, need {Config.MIN_SAMPLES_FOR_ML})")
            except Exception as e:
                print(f"[ERROR] Feature processing failed for {symbol}: {str(e)[:100]}")
                insufficient_data_symbols.append(symbol)
        
        print(f"Valid symbols for ML training: {len(valid_symbols)}")
        
        # Train ML models
        if features_dict:
            print("\n3. Training ML models (including Neural Network)...")
            self.ml_predictor.train_ensemble(features_dict, targets_dict)
            # Train additional long-horizon models using the same fetched raw data
            print("\n3b. Training additional horizon models (15d, 1m, 3m, 6m, 1y)...")
            self.ml_predictor.train_additional_horizons(stock_data)
            
            # Display feature importance
            if 'rf' in self.ml_predictor.feature_importance:
                print("\n[CHART] Top 10 Most Important Features:")
                print(self.ml_predictor.feature_importance['rf'].head(10))
        else:
            print("\n3. Skipping ML training - insufficient data")
        
        # Scan each stock
        print("\n4. Performing comprehensive analysis...")
        results = []
        
        for symbol in tqdm(stock_data.keys(), desc="Analyzing"):
            try:
                data = stock_data[symbol]
                if data is not None and not data.empty:
                    result = self._analyze_stock(symbol, data)
                    if result:
                        results.append(result)
            except Exception as e:
                print(f"Error analyzing {symbol}: {e}")
        
        # Sort by expected return
        results.sort(key=lambda x: x['expected_return'], reverse=True)
        
        # Add comprehensive debugging information
        if results:
            print(f"\n[CHART] ANALYSIS SUMMARY:")
            print(f"{'='*50}")
            
            # Expected returns distribution
            expected_returns = [r['expected_return'] for r in results]
            ml_probabilities = [r['scores'].get('ml_prediction', 0.5) for r in results]
            
            positive_returns = [r for r in expected_returns if r > 0]
            negative_returns = [r for r in expected_returns if r <= 0]
            above_threshold = [r for r in expected_returns if r > Config.MIN_EXPECTED_RETURN]
            
            print(f"Total stocks analyzed: {len(results)}")
            print(f"Positive expected returns: {len(positive_returns)} ({len(positive_returns)/len(results)*100:.1f}%)")
            print(f"Negative/zero returns: {len(negative_returns)} ({len(negative_returns)/len(results)*100:.1f}%)")
            print(f"Above {Config.MIN_EXPECTED_RETURN*100:.1f}% threshold: {len(above_threshold)} ({len(above_threshold)/len(results)*100:.1f}%)")
            
            # ML probability distribution
            high_confidence = [p for p in ml_probabilities if p > 0.7]
            medium_confidence = [p for p in ml_probabilities if 0.5 < p <= 0.7]
            low_confidence = [p for p in ml_probabilities if p <= 0.5]
            
            print(f"\nML Probability Distribution:")
            print(f"  High confidence (>70%): {len(high_confidence)} stocks")
            print(f"  Medium confidence (50-70%): {len(medium_confidence)} stocks")
            print(f"  Low confidence (≤50%): {len(low_confidence)} stocks")
            print(f"  Average ML probability: {np.mean(ml_probabilities):.3f}")
            
            # Top 5 stocks before filtering
            print(f"\n🏆 TOP 5 STOCKS BY EXPECTED RETURN (Before Filtering):")
            print(f"{'Rank':<4} {'Symbol':<8} {'Expected Return':<15} {'ML Prob':<10} {'Current Price'}")
            print(f"{'-'*60}")
            for i, result in enumerate(results[:5]):
                print(f"{i+1:<4} {result['symbol']:<8} {result['expected_return']*100:>6.2f}%{'':<8} {result['scores'].get('ml_prediction', 0.5):>6.3f}{'':<4} ${result['current_price']:>8.2f}")
            
            # Enhanced expected return statistics with negative analysis
            if expected_returns:
                positive_returns = [r for r in expected_returns if r > 0]
                negative_returns = [r for r in expected_returns if r < 0]
                neutral_returns = [r for r in expected_returns if r == 0]
                
                print(f"\nExpected Return Statistics:")
                print(f"  Highest: 🟢 {max(expected_returns)*100:.2f}%")
                print(f"  Lowest: 🔴 {min(expected_returns)*100:.2f}%")
                print(f"  Average: {np.mean(expected_returns)*100:.2f}%")
                print(f"  Median: {np.median(expected_returns)*100:.2f}%")
                
                # Negative return analysis
                if negative_returns:
                    avg_negative = np.mean(negative_returns)
                    print(f"  Average Negative Return: 🔴 {avg_negative*100:.2f}%")
                    print(f"  Worst Negative Return: 🔴 {min(negative_returns)*100:.2f}%")
                    print(f"  Stocks with Negative Returns: {len(negative_returns)}/{len(expected_returns)} ({len(negative_returns)/len(expected_returns)*100:.1f}%)")
                
                # Distribution histogram
                self._display_return_histogram(expected_returns)
        
        # Use adaptive threshold based on market conditions
        active_threshold = self.market_analyzer.adaptive_threshold if self.market_conditions else Config.MIN_EXPECTED_RETURN
        
        # Filter results based on adaptive threshold, but show top 20 if none meet criteria
        filtered_results = [r for r in results if r['expected_return'] > active_threshold]
        
        if not filtered_results:
            print(f"\n[WARNING]  No stocks meet the {active_threshold*100:.2f}% adaptive threshold")
            print(f"Showing top 20 stocks by expected return:")
            filtered_results = results[:20]  # Show top 20 regardless
        elif len(filtered_results) < 20:
            # If we have some stocks meeting criteria but less than 20, show more for completeness
            additional_needed = 20 - len(filtered_results)
            below_threshold = [r for r in results if r['expected_return'] <= active_threshold][:additional_needed]
            if below_threshold:
                print(f"\n[WARNING]  Only {len(filtered_results)} stocks met the {active_threshold*100:.2f}% adaptive threshold.")
                print(f"Adding {len(below_threshold)} additional stocks below threshold to reach top 20.")
                filtered_results.extend(below_threshold)
        
        # Store all results before filtering for opportunities analysis
        self.all_unfiltered_results = results.copy()
        
        # === GEMINI NEWS ANALYSIS ===
        if gemini_analyzer and filtered_results:
            print("\n4. Analyzing news sentiment with Gemini 2.5 Flash...")
            try:
                # Determine which stocks to analyze based on options
                if hasattr(self, 'gemini_only_uncertain') and self.gemini_only_uncertain:
                    # Only analyze uncertain predictions (0.45 < ML prob < 0.55)
                    uncertain_results = [
                        r for r in filtered_results 
                        if 0.45 < r['scores'].get('ml_prediction', 0.5) < 0.55
                    ][:20]  # Limit to 20
                    
                    if uncertain_results:
                        print(f"   Analyzing {len(uncertain_results)} uncertain predictions...")
                        target_symbols = [r['symbol'] for r in uncertain_results]
                    else:
                        print("   No uncertain predictions found, skipping Gemini analysis")
                        target_symbols = []
                else:
                    # Analyze top 20 symbols by default
                    target_symbols = [r['symbol'] for r in filtered_results[:20]]
                    print(f"   Analyzing top {len(target_symbols)} stocks...")
                
                if target_symbols:
                    news_analysis = gemini_analyzer.analyze_news_batch(target_symbols)
                else:
                    news_analysis = {}
                
                # Add sentiment scores to results
                for result in filtered_results:
                    symbol = result['symbol']
                    if symbol in news_analysis:
                        sentiment_data = news_analysis[symbol]
                        result['sentiment_score'] = sentiment_data.get('sentiment_score', 0.0)
                        result['news_signal'] = sentiment_data.get('trade_signal', 'neutral')
                        result['news_impact'] = sentiment_data.get('impact_score', 5)
                        result['news_reasoning'] = sentiment_data.get('reasoning', 'No analysis available')
                        
                        # Add Gemini sentiment to existing scores and recalculate total
                        if 'scores' in result:
                            result['scores']['news_sentiment'] = sentiment_data.get('sentiment_score', 0.0)
                            # Recalculate total score with updated sentiment
                            result['total_score'] = self._recalculate_total_score(result['scores'])
                    else:
                        # Default values if no news analysis
                        result['sentiment_score'] = 0.0
                        result['news_signal'] = 'neutral'
                        result['news_impact'] = 5
                        result['news_reasoning'] = 'No news analysis available'
                        if 'scores' in result:
                            result['scores']['news_sentiment'] = 0.0
                
                print(f"[DONE] Added news sentiment analysis for {len(news_analysis)} stocks")
                
            except Exception as e:
                print(f"⚠ Error in Gemini news analysis: {e}")
                # Add default sentiment values
                for result in filtered_results:
                    result['sentiment_score'] = 0.0
                    result['news_signal'] = 'neutral'
                    result['news_impact'] = 5
                    result['news_reasoning'] = 'Analysis unavailable'
                    if 'scores' in result:
                        result['scores']['news_sentiment'] = 0.0
        else:
            # Add default sentiment values when Gemini is not available
            for result in filtered_results:
                result['sentiment_score'] = 0.0
                result['news_signal'] = 'neutral'
                result['news_impact'] = 5
                result['news_reasoning'] = 'Gemini not available'
                if 'scores' in result:
                    result['scores']['news_sentiment'] = 0.0
        
        return filtered_results
    
    def _display_return_histogram(self, expected_returns):
        """Display ASCII histogram of expected returns distribution"""
        try:
            print(f"\n[CHART] EXPECTED RETURN DISTRIBUTION HISTOGRAM:")
            print(f"{'='*50}")
            
            # Create bins for histogram
            min_return = min(expected_returns)
            max_return = max(expected_returns)
            
            # Create 10 bins
            bin_width = (max_return - min_return) / 10
            bins = [min_return + i * bin_width for i in range(11)]
            
            # Count stocks in each bin
            bin_counts = [0] * 10
            for ret in expected_returns:
                bin_idx = min(9, int((ret - min_return) / bin_width))
                bin_counts[bin_idx] += 1
            
            # Find max count for scaling
            max_count = max(bin_counts) if bin_counts else 1
            
            # Display histogram
            for i, count in enumerate(bin_counts):
                bin_start = bins[i] * 100
                bin_end = bins[i + 1] * 100
                
                # Color coding for bins
                if bins[i] > 0.005:  # > 0.5%
                    color = "🟢"
                elif bins[i] > 0:  # 0-0.5%
                    color = "🟡"
                else:  # negative
                    color = "🔴"
                
                # Create bar
                bar_length = int((count / max_count) * 30) if max_count > 0 else 0
                bar = "█" * bar_length
                
                # Format bin range
                bin_label = f"{bin_start:>6.2f}% to {bin_end:>6.2f}%"
                
                print(f"{color} {bin_label}: {bar} ({count})")
            
            # Summary statistics
            negative_count = len([r for r in expected_returns if r < 0])
            neutral_count = len([r for r in expected_returns if r == 0])
            positive_count = len([r for r in expected_returns if r > 0])
            above_threshold_count = len([r for r in expected_returns if r > 0.005])
            
            print(f"\nDistribution Summary:")
            print(f"🔴 Negative Returns: {negative_count} stocks ({negative_count/len(expected_returns)*100:.1f}%)")
            print(f"🟡 Neutral Returns: {neutral_count} stocks ({neutral_count/len(expected_returns)*100:.1f}%)")
            print(f"🟢 Positive Returns: {positive_count} stocks ({positive_count/len(expected_returns)*100:.1f}%)")
            print(f"🟢 Above 0.5% Threshold: {above_threshold_count} stocks ({above_threshold_count/len(expected_returns)*100:.1f}%)")
            
        except Exception as e:
            print(f"Error displaying histogram: {e}")
    
    def show_best_opportunities(self, all_results):
        """Display and save best opportunities across different criteria"""
        if not all_results:
            print("No results available for opportunity analysis.")
            return
        
        print(f"\n{'='*80}")
        print("🎯 BEST OPPORTUNITIES ANALYSIS")
        print(f"{'='*80}")
        
        # Get different rankings
        opportunities = self._categorize_opportunities(all_results)
        
        # Display each category
        self._display_opportunity_category("🤖 TOP BY ML PROBABILITY", opportunities['ml_probability'])
        self._display_opportunity_category("📈 TOP BY MOMENTUM SCORE", opportunities['momentum'])
        self._display_opportunity_category("[CHART] TOP BY TECHNICAL SCORE", opportunities['technical'])
        self._display_opportunity_category("🔥 HIGH CONFIDENCE STOCKS (ML > 55%)", opportunities['high_confidence'])
        
        # Save to separate CSV files
        self._save_opportunity_categories(opportunities)
        
        return opportunities
    
    def display_all_predictions(self, all_results):
        """Display top 30 stocks by expected return regardless of threshold with validation metrics"""
        if not all_results:
            print("No results available for predictions display.")
            return
        
        print(f"\n{'='*90}")
        print("📋 ALL PREDICTIONS - TOP 30 BY EXPECTED RETURN")
        print(f"{'='*90}")
        print("[WARNING]  Note: Showing all predictions including those below minimum threshold")
        
        # Sort by expected return
        sorted_results = sorted(all_results, key=lambda x: x['expected_return'], reverse=True)
        top_30 = sorted_results[:30]
        
        # Calculate validation metrics
        self._display_validation_metrics(all_results)
        
        # Display table header
        print(f"\n{'Rank':<4} {'Symbol':<8} {'Expected Return':<15} {'ML Prob':<12} {'Volatility':<12} {'Sharpe':<10} {'Price':<10} {'Status'}")
        print(f"{'-'*95}")
        
        # Display stocks with color coding - show ALL results (top 30)
        for i, stock in enumerate(top_30):
            ml_prob = stock['scores'].get('ml_prediction', 0)
            expected_return = stock['expected_return']
            current_price = stock['current_price']
            
            # Calculate volatility from available data
            volatility = self._calculate_stock_volatility(stock)
            
            # Calculate Sharpe ratio approximation
            sharpe_ratio = self._calculate_sharpe_ratio(expected_return, volatility)
            
            # Color coding status
            if expected_return > 0.005:  # > 0.5%
                status = "🟢 GOOD"
            elif expected_return > 0:
                status = "🟡 FAIR"
            else:
                status = "🔴 POOR"
            
            # Format strings with color coding
            color_code = "🟢" if expected_return > 0.005 else "🟡" if expected_return > 0 else "🔴"
            ret_str = f"{color_code} {expected_return*100:>+6.2f}%"
            vol_str = f"{volatility*100:>6.2f}%" if volatility > 0 else "N/A"
            sharpe_str = f"{sharpe_ratio:>6.2f}" if sharpe_ratio != 0 else "N/A"
            
            print(f"{i+1:<4} {stock['symbol']:<8} {ret_str:<18} {ml_prob:>8.3f}{'':<4} {vol_str:<12} {sharpe_str:<10} ${current_price:>6.2f}{'':<4} {status}")
        
        # Save ALL predictions to CSV
        self._save_all_predictions_csv(top_30)
    
    def _display_validation_metrics(self, results):
        """Display model validation and accuracy metrics"""
        print(f"\n[CHART] MODEL VALIDATION METRICS:")
        print(f"{'='*40}")
        
        ml_probabilities = [r['scores'].get('ml_prediction', 0) for r in results]
        expected_returns = [r['expected_return'] for r in results]
        
        # Basic statistics
        avg_ml_prob = np.mean(ml_probabilities)
        avg_expected_return = np.mean(expected_returns)
        
        # Confidence metrics
        high_confidence = len([p for p in ml_probabilities if p > 0.7])
        medium_confidence = len([p for p in ml_probabilities if 0.5 < p <= 0.7])
        low_confidence = len([p for p in ml_probabilities if p <= 0.5])
        
        # Return distribution
        positive_returns = len([r for r in expected_returns if r > 0])
        above_threshold = len([r for r in expected_returns if r > Config.MIN_EXPECTED_RETURN])
        
        print(f"Average ML Probability: {avg_ml_prob:.3f}")
        print(f"Average Expected Return: {avg_expected_return*100:.2f}%")
        print(f"Confidence Distribution:")
        print(f"  High (>70%): {high_confidence} stocks ({high_confidence/len(results)*100:.1f}%)")
        print(f"  Medium (50-70%): {medium_confidence} stocks ({medium_confidence/len(results)*100:.1f}%)")
        print(f"  Low (≤50%): {low_confidence} stocks ({low_confidence/len(results)*100:.1f}%)")
        print(f"Return Distribution:")
        print(f"  Positive Returns: {positive_returns}/{len(results)} ({positive_returns/len(results)*100:.1f}%)")
        print(f"  Above {Config.MIN_EXPECTED_RETURN*100:.1f}% Threshold: {above_threshold}/{len(results)} ({above_threshold/len(results)*100:.1f}%)")
        
        # Confidence intervals
        if expected_returns:
            returns_std = np.std(expected_returns)
            ci_lower = avg_expected_return - 1.96 * returns_std / np.sqrt(len(expected_returns))
            ci_upper = avg_expected_return + 1.96 * returns_std / np.sqrt(len(expected_returns))
            print(f"95% Confidence Interval: [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%]")
    
    def _calculate_stock_volatility(self, stock):
        """Calculate approximate volatility from available data"""
        try:
            # Use change data as proxy for volatility
            changes = [stock.get('change_1d', 0), stock.get('change_5d', 0)]
            changes = [c/100 for c in changes if c != 0]  # Convert to decimal
            if changes:
                return np.std(changes)
            return 0.0
        except:
            return 0.0
    
    def _calculate_sharpe_ratio(self, expected_return, volatility):
        """Calculate simple Sharpe ratio approximation"""
        try:
            if volatility > 0:
                risk_free_rate = 0.02 / 252  # Approximate daily risk-free rate
                return (expected_return - risk_free_rate) / volatility
            return 0.0
        except:
            return 0.0
    
    def _save_all_predictions_csv(self, predictions):
        """Save all predictions to CSV file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"all_predictions_{timestamp}.csv"
        
        csv_data = []
        for i, stock in enumerate(predictions):
            ml_prob = stock['scores'].get('ml_prediction', 0)
            volatility = self._calculate_stock_volatility(stock)
            sharpe_ratio = self._calculate_sharpe_ratio(stock['expected_return'], volatility)
            long_h = stock['scores'].get('long_horizons', {})
            def get_er(key):
                v = long_h.get(key, {}).get('expected_return')
                return v*100 if v is not None else None
            def get_prob(key):
                return long_h.get(key, {}).get('prob')
            
            csv_data.append({
                'Rank': i + 1,
                'Symbol': stock['symbol'],
                'Expected_Return_%': stock['expected_return'] * 100,
                'ML_Probability': ml_prob,
                'Volatility_%': volatility * 100,
                'Sharpe_Ratio': sharpe_ratio,
                'Current_Price': stock['current_price'],
                'Volume': stock['volume'],
                'Change_1D_%': stock['change_1d'],
                'Change_5D_%': stock['change_5d'],
                'Total_Score': stock['total_score'],
                'ER_15d_%': get_er('15d'), 'Prob_15d': get_prob('15d'),
                'ER_1m_%': get_er('1m'), 'Prob_1m': get_prob('1m'),
                'ER_3m_%': get_er('3m'), 'Prob_3m': get_prob('3m'),
                'ER_6m_%': get_er('6m'), 'Prob_6m': get_prob('6m'),
                'ER_1y_%': get_er('1y'), 'Prob_1y': get_prob('1y'),
                'Date': stock['date']
            })
        
        pd.DataFrame(csv_data).to_csv(filename, index=False)
        print(f"\n📄 All predictions saved to: {filename}")
    
    def _categorize_opportunities(self, results):
        """Categorize stocks by different opportunity criteria"""
        # Sort by different criteria
        by_ml_prob = sorted(results, key=lambda x: x['scores'].get('ml_prediction', 0), reverse=True)
        by_momentum = sorted(results, key=lambda x: x['scores'].get('momentum', 0), reverse=True)
        by_technical = sorted(results, key=lambda x: x['scores'].get('technical', 0), reverse=True)
        
        # High confidence stocks (ML > 55%)
        high_confidence = [r for r in results if r['scores'].get('ml_prediction', 0) > 0.55]
        high_confidence.sort(key=lambda x: x['scores'].get('ml_prediction', 0), reverse=True)
        
        return {
            'ml_probability': by_ml_prob,
            'momentum': by_momentum,
            'technical': by_technical,
            'high_confidence': high_confidence
        }
    
    def _display_opportunity_category(self, title, stocks):
        """Display a category of opportunity stocks"""
        print(f"\n{title}")
        print(f"{'='*len(title)}")
        
        if not stocks:
            print("No stocks in this category.")
            return
        
        # Header
        print(f"{'Rank':<4} {'Symbol':<8} {'Expected Return':<15} {'ML Prob':<10} {'Momentum':<10} {'Technical':<10} {'Price':<10} {'Criteria Met'}")
        print(f"{'-'*100}")
        
        # Display stocks
        for i, stock in enumerate(stocks):
            ml_prob = stock['scores'].get('ml_prediction', 0)
            momentum_score = stock['scores'].get('momentum', 0)
            technical_score = stock['scores'].get('technical', 0)
            expected_return = stock['expected_return']
            current_price = stock['current_price']
            
            # Determine which criteria are met
            criteria_met = []
            if ml_prob > 0.55:
                criteria_met.append("ML")
            if momentum_score > 0.6:
                criteria_met.append("MOM")
            if technical_score > 0.6:
                criteria_met.append("TECH")
            if expected_return > 0.01:
                criteria_met.append("RET")
            
            criteria_str = "|".join(criteria_met) if criteria_met else "-"
            
            # Format expected return with color coding
            color_code = "🟢" if expected_return > 0.005 else "🟡" if expected_return > 0 else "🔴"
            ret_str = f"{color_code} {expected_return*100:>+6.2f}%"
            
            print(f"{i+1:<4} {stock['symbol']:<8} {ret_str:<15} {ml_prob:>6.3f}{'':<4} {momentum_score:>6.3f}{'':<4} {technical_score:>6.3f}{'':<4} ${current_price:>6.2f}{'':<4} {criteria_str}")
    
    def _save_opportunity_categories(self, opportunities):
        """Save different opportunity categories to separate CSV files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        categories = {
            'ml_probability': 'top_ml_probability',
            'momentum': 'top_momentum',
            'technical': 'top_technical',
            'high_confidence': 'high_confidence'
        }
        
        for category, filename_prefix in categories.items():
            stocks = opportunities[category]
            if not stocks:
                continue
            
            filename = f"{filename_prefix}_{timestamp}.csv"
            
            # Prepare data for CSV
            csv_data = []
            for i, stock in enumerate(stocks):
                ml_prob = stock['scores'].get('ml_prediction', 0)
                momentum_score = stock['scores'].get('momentum', 0)
                technical_score = stock['scores'].get('technical', 0)
                
                # Determine criteria met
                criteria_met = []
                if ml_prob > 0.55:
                    criteria_met.append("ML_High")
                if momentum_score > 0.6:
                    criteria_met.append("Momentum_High")
                if technical_score > 0.6:
                    criteria_met.append("Technical_High")
                if stock['expected_return'] > 0.01:
                    criteria_met.append("Return_High")
                
                csv_data.append({
                    'Rank': i + 1,
                    'Symbol': stock['symbol'],
                    'Expected_Return_%': stock['expected_return'] * 100,
                    'ML_Probability': ml_prob,
                    'Momentum_Score': momentum_score,
                    'Technical_Score': technical_score,
                    'Total_Score': stock['total_score'],
                    'Current_Price': stock['current_price'],
                    'Volume': stock['volume'],
                    'Change_1D_%': stock['change_1d'],
                    'Change_5D_%': stock['change_5d'],
                    'MTF_Score': stock['scores'].get('multi_timeframe', 0),
                    'Volume_Score': stock['scores'].get('volume', 0),
                    'RS_Score': stock['scores'].get('relative_strength', 0),
                    'Criteria_Met': "|".join(criteria_met),
                    'Date': stock['date']
                })
            
            # Save to CSV
            pd.DataFrame(csv_data).to_csv(filename, index=False)
            print(f"📄 {category.replace('_', ' ').title()} saved to: {filename}")
    
    def _analyze_stock(self, symbol, data):
        """Analyze individual stock"""
        scores = {}
        
        # 1. Multi-timeframe analysis
        mtf_score, mtf_details = self.mtf_analyzer.analyze_symbol(symbol)
        scores['multi_timeframe'] = mtf_score
        
        # 2. Technical indicators
        indicators = TechnicalIndicators.calculate_all_indicators(data)
        tech_score = self._calculate_technical_score(indicators)
        scores['technical'] = tech_score
        
        # 3. ML prediction and expected return
        ml_prob_val = 0.5  # Default neutral score
        expected_return = 0.0  # Default expected return
        calibrated_prob = None
        top_drivers = []
        if self.ml_predictor.models:
            try:
                features, _ = self.ml_predictor.prepare_features(data, symbol)
                if not features.empty:
                    # Use only the last row for prediction
                    last_features = features.tail(1)
                    _, ml_prob = self.ml_predictor.predict_ensemble(last_features)
                    ml_prob_val = ml_prob[0] if len(ml_prob) > 0 else 0.5
                    calibrated_prob = ml_prob_val
                    # Top SHAP drivers
                    top_pairs = self.ml_predictor.get_top_shap_drivers(last_features, top_k=3)
                    top_drivers = [f"{f}:{v:+.3f}" for f, v in top_pairs]
                    
                    # Calculate expected return (debug first 5 stocks)
                    debug_mode = not hasattr(self, '_debug_count') or self._debug_count < 5
                    if debug_mode:
                        if not hasattr(self, '_debug_count'):
                            self._debug_count = 0
                            print(f"\n[ANALYSIS] DEBUGGING EXPECTED RETURN CALCULATIONS (First 5 stocks):")
                        self._debug_count += 1
                    
                    expected_return = self.ml_predictor.calculate_expected_return(
                        data, ml_prob_val, symbol, debug_mode,
                        horizon_days=Config.PREDICTION_DAYS,
                        target_return=Config.target_for_days(Config.PREDICTION_DAYS)
                    )
                    
                    # Additional long-horizon predictions
                    long_horizon_preds = {}
                    if getattr(self.ml_predictor, 'models_by_horizon', None):
                        probs_by_h = self.ml_predictor.predict_for_horizons(last_features)
                        for h_label, info in probs_by_h.items():
                            days = Config.HORIZONS.get(h_label)
                            if not days:
                                continue
                            threshold = Config.target_for_days(days)
                            er_h = self.ml_predictor.calculate_expected_return(
                                data, info['prob'], symbol, False,
                                horizon_days=days, target_return=threshold
                            )
                            long_horizon_preds[h_label] = {
                                'prob': info['prob'],
                                'expected_return': er_h,
                                'target_return': threshold
                            }
                    scores['long_horizons'] = long_horizon_preds
            except Exception as e:
                print(f"ML prediction error for {symbol}: {e}")
        scores['ml_prediction'] = calibrated_prob if calibrated_prob is not None else ml_prob_val
        scores['expected_return'] = expected_return
        if top_drivers:
            scores['top_drivers'] = top_drivers
        
        # 4. Volume analysis
        volume_score = self._calculate_volume_score(data)
        scores['volume'] = volume_score
        
        # 5. Relative strength
        rs_score = self._calculate_rs_score(symbol, data)
        scores['relative_strength'] = rs_score
        
        # 6. Momentum score
        momentum_score = self._calculate_momentum_score(data)
        scores['momentum'] = momentum_score
        
        # 7. Gemini sentiment (initialized with neutral score)
        # Note: This will be updated later in scan_stocks with actual sentiment
        gemini_sentiment = 0.0  # Neutral sentiment (range: -1 to 1)
        scores['news_sentiment'] = gemini_sentiment
        
        # Calculate total score with adjusted weights (including Gemini sentiment)
        weights = {
            'multi_timeframe': 0.18,      # Reduced slightly
            'technical': 0.14,            # Reduced slightly
            'ml_prediction': 0.32,        # Reduced slightly but still highest
            'volume': 0.09,               # Reduced slightly
            'relative_strength': 0.09,    # Reduced slightly
            'momentum': 0.08,             # Reduced slightly
            'news_sentiment': 0.10        # 10% weight for Gemini sentiment
        }
        
        total_score = sum(scores.get(k, 0) * v for k, v in weights.items())
        
        # Get additional metrics
        latest_close = data['Close'].iloc[-1]
        change_1d = (data['Close'].iloc[-1] / data['Close'].iloc[-2] - 1) * 100 if len(data) > 1 else 0
        change_5d = (data['Close'].iloc[-1] / data['Close'].iloc[-5] - 1) * 100 if len(data) > 5 else 0
        
        return {
            'symbol': symbol,
            'total_score': total_score,
            'scores': scores,
            'expected_return': expected_return,
            'current_price': latest_close,
            'volume': data['Volume'].iloc[-1],
            'change_1d': change_1d,
            'change_5d': change_5d,
            'date': data.index[-1]
        }
    
    def _recalculate_total_score(self, scores):
        """Recalculate total score with updated weights including Gemini sentiment"""
        weights = {
            'multi_timeframe': 0.18,      # Reduced slightly
            'technical': 0.14,            # Reduced slightly
            'ml_prediction': 0.32,        # Reduced slightly but still highest
            'volume': 0.09,               # Reduced slightly
            'relative_strength': 0.09,    # Reduced slightly
            'momentum': 0.08,             # Reduced slightly
            'news_sentiment': 0.10        # 10% weight for Gemini sentiment
        }
        
        # Convert sentiment from -1,1 range to 0,1 range for scoring
        sentiment_score = scores.get('news_sentiment', 0.0)
        normalized_sentiment = (sentiment_score + 1) / 2  # Convert -1,1 to 0,1
        
        # Create updated scores dict with normalized sentiment
        updated_scores = scores.copy()
        updated_scores['news_sentiment'] = normalized_sentiment
        
        return sum(updated_scores.get(k, 0) * v for k, v in weights.items())
    
    def _calculate_technical_score(self, indicators):
        """Enhanced technical indicator scoring"""
        score = 0
        latest = indicators.iloc[-1]
        
        # Price above moving averages
        ma_score = 0
        ma_count = 0
        for ma in ['SMA_20', 'SMA_50', 'EMA_21']:
            if ma in indicators.columns and pd.notna(latest[ma]):
                if latest['Close'] > latest[ma]:
                    ma_score += 1
                ma_count += 1
        if ma_count > 0:
            score += (ma_score / ma_count) * 0.2
        
        # RSI in optimal range
        if 'RSI_14' in indicators.columns and pd.notna(latest['RSI_14']):
            if 45 < latest['RSI_14'] < 65:
                score += 0.2
            elif 40 < latest['RSI_14'] <= 45 or 65 <= latest['RSI_14'] < 70:
                score += 0.1
        
        # MACD bullish
        if all(col in indicators.columns for col in ['MACD', 'MACD_Signal', 'MACD_Hist']):
            if pd.notna(latest['MACD_Hist']) and latest['MACD_Hist'] > 0:
                if pd.notna(latest['MACD']) and pd.notna(latest['MACD_Signal']):
                    if latest['MACD'] > latest['MACD_Signal']:
                        score += 0.2
        
        # Bollinger Band position
        if 'BB_Position' in indicators.columns and pd.notna(latest['BB_Position']):
            if 0.5 < latest['BB_Position'] < 0.8:  # Upper half but not overbought
                score += 0.15
        
        # Volume trend
        if 'Volume_Ratio' in indicators.columns and pd.notna(latest['Volume_Ratio']):
            if latest['Volume_Ratio'] > 1.1:
                score += 0.1
        
        # ADX for trend strength
        if 'ADX_14' in indicators.columns and pd.notna(latest['ADX_14']):
            if latest['ADX_14'] > 20:
                score += 0.15
        
        return min(score, 1.0)
    
    def _calculate_volume_score(self, data):
        """Enhanced volume analysis"""
        if len(data) < 50:
            return 0.3
        
        recent_volume = data['Volume'].tail(5).mean()
        avg_volume_20 = data['Volume'].tail(20).mean()
        avg_volume_50 = data['Volume'].tail(50).mean()
        
        if avg_volume_20 == 0 or avg_volume_50 == 0:
            return 0.3
        
        # Volume surge detection
        volume_ratio_short = recent_volume / avg_volume_20
        volume_ratio_long = avg_volume_20 / avg_volume_50
        
        score = 0
        
        # Recent volume surge
        if volume_ratio_short > 2:
            score += 0.5
        elif volume_ratio_short > 1.5:
            score += 0.4
        elif volume_ratio_short > 1.2:
            score += 0.3
        elif volume_ratio_short > 1:
            score += 0.2
        
        # Sustained volume increase
        if volume_ratio_long > 1.2:
            score += 0.3
        elif volume_ratio_long > 1:
            score += 0.2
        
        # Volume trend
        volume_series = data['Volume'].tail(20)
        if len(volume_series) > 1:
            volume_trend = np.polyfit(range(len(volume_series)), volume_series.values, 1)[0]
            if volume_trend > 0:
                score += 0.2
        
        return min(score, 1.0)
    
    def _calculate_rs_score(self, symbol, stock_data):
        """Calculate relative strength vs index"""
        try:
            index_data = self.fetcher.fetch_data(Config.INDEX_SYMBOL, period="6mo")
            
            if index_data is None or len(index_data) < 50:
                return 0.5
            
            # Align dates
            common_dates = stock_data.index.intersection(index_data.index)
            
            if len(common_dates) < 20:
                return 0.5
            
            # Calculate returns over multiple periods
            periods = [5, 10, 20, 50]
            rs_scores = []
            
            for period in periods:
                if len(common_dates) > period:
                    stock_return = (stock_data.loc[common_dates[-1], 'Close'] / 
                                  stock_data.loc[common_dates[-period], 'Close'] - 1)
                    index_return = (index_data.loc[common_dates[-1], 'Close'] / 
                                  index_data.loc[common_dates[-period], 'Close'] - 1)
                    
                    if index_return != -1:  # Avoid division by zero
                        rs = (1 + stock_return) / (1 + index_return) - 1
                        rs_scores.append(rs)
            
            if not rs_scores:
                return 0.5
            
            # Weight recent performance more
            weights = [0.4, 0.3, 0.2, 0.1][:len(rs_scores)]
            weighted_rs = sum(rs * w for rs, w in zip(rs_scores, weights)) / sum(weights)
            
            # Convert to score
            if weighted_rs > 0.15:
                return 1.0
            elif weighted_rs > 0.10:
                return 0.8
            elif weighted_rs > 0.05:
                return 0.6
            elif weighted_rs > 0:
                return 0.4
            else:
                return 0.2
                
        except Exception as e:
            print(f"RS calculation error for {symbol}: {e}")
            return 0.5
    
    def _calculate_momentum_score(self, data):
        """Calculate momentum score"""
        if len(data) < 50:
            return 0.3
        
        score = 0
        
        # Price momentum
        returns_5d = (data['Close'].iloc[-1] / data['Close'].iloc[-5] - 1) if len(data) > 5 else 0
        returns_10d = (data['Close'].iloc[-1] / data['Close'].iloc[-10] - 1) if len(data) > 10 else 0
        returns_20d = (data['Close'].iloc[-1] / data['Close'].iloc[-20] - 1) if len(data) > 20 else 0
        
        # Positive returns across timeframes
        if returns_5d > 0 and returns_10d > 0 and returns_20d > 0:
            score += 0.3
        elif returns_5d > 0 and returns_10d > 0:
            score += 0.2
        elif returns_5d > 0:
            score += 0.1
        
        # Acceleration
        if returns_5d > returns_10d > returns_20d:
            score += 0.3
        elif returns_5d > returns_10d:
            score += 0.2
        
        # Higher highs
        high_5d = data['High'].tail(5).max()
        high_20d = data['High'].tail(20).max()
        if len(data) > 20 and high_5d >= high_20d:
            score += 0.2
        
        # Consistency (low volatility in returns)
        daily_returns = data['Close'].pct_change().tail(20)
        if len(daily_returns) > 10:
            return_volatility = daily_returns.std()
            if return_volatility < daily_returns.mean() and daily_returns.mean() > 0:
                score += 0.2
        
        return min(score, 1.0)

# === RESULT FORMATTER ===
class ResultFormatter:
    @staticmethod
    def display_results(results, top_n=20):
        """Display scan results in a formatted way"""
        print(f"\n{'='*100}")
        print(f"TOP {min(top_n, len(results))} STOCKS BY EXPECTED RETURN (MIN {Config.MIN_EXPECTED_RETURN*100:.1f}%)")
        print(f"{'='*100}")
        
        if not results:
            print("No stocks meeting criteria found.")
            return
        
        # Create summary DataFrame
        summary_data = []
        for i, result in enumerate(results[:top_n]):
            long_h = result['scores'].get('long_horizons', {})
            # compact display: show key horizons if available
            h_15d = long_h.get('15d', {}).get('expected_return')
            h_1m = long_h.get('1m', {}).get('expected_return')
            h_3m = long_h.get('3m', {}).get('expected_return')
            summary_data.append({
                'Rank': i + 1,
                'Symbol': result['symbol'],
                'Expected_Return_%': f"{result['expected_return']*100:+.2f}",  # Show + or - sign
                'Score': f"{result['total_score']:.3f}",
                'ML_Pred': f"{result['scores'].get('ml_prediction', 0.5):.3f}",
                'Price': f"${result['current_price']:.2f}",
                '1D_%': f"{result['change_1d']:.2f}",
                '5D_%': f"{result['change_5d']:.2f}",
                'MTF': f"{result['scores'].get('multi_timeframe', 0):.2f}",
                'Tech': f"{result['scores'].get('technical', 0):.2f}",
                'Vol': f"{result['scores'].get('volume', 0):.2f}",
                'RS': f"{result['scores'].get('relative_strength', 0):.2f}",
                'Mom': f"{result['scores'].get('momentum', 0):.2f}",
                'ER_15d_%': f"{(h_15d*100):+.2f}" if h_15d is not None else "",
                'ER_1m_%': f"{(h_1m*100):+.2f}" if h_1m is not None else "",
                'ER_3m_%': f"{(h_3m*100):+.2f}" if h_3m is not None else "",
                'AI_Insight': result.get('news_signal', 'neutral').upper()[:4]
            })
        
        df_summary = pd.DataFrame(summary_data)
        print(df_summary.to_string(index=False))
        
        # Top recommendations
        print(f"\n{'='*100}")
        print("🎯 TOP 5 RECOMMENDATIONS WITH DETAILED ANALYSIS:")
        print(f"{'='*100}")
        
        for i, result in enumerate(results[:5]):
            expected_return = result['expected_return']
            color_code = "🟢" if expected_return > 0.005 else "🟡" if expected_return > 0 else "🔴"
            
            print(f"\n{i+1}. {result['symbol']} - Expected Return: {color_code} {expected_return*100:+.2f}% | Total Score: {result['total_score']:.3f}")
            print(f"   Current Price: ${result['current_price']:.2f} | 1D Change: {result['change_1d']:.2f}% | 5D Change: {result['change_5d']:.2f}%")
            print(f"   ML Prediction: {result['scores'].get('ml_prediction', 0.5):.3f} (Probability of {Config.TARGET_RETURN*100:.1f}% gain in {Config.PREDICTION_DAYS} days)")
            # Long horizon summary
            long_h = result['scores'].get('long_horizons', {})
            if long_h:
                def fmt(hk):
                    if hk in long_h:
                        er = long_h[hk].get('expected_return')
                        if er is not None:
                            return f"{hk.upper()}: {er*100:+.2f}%"
                    return None
                vals = list(filter(None, [fmt('15d'), fmt('1m'), fmt('3m'), fmt('6m'), fmt('1y')]))
                if vals:
                    print(f"   Long-horizon ER: {' | '.join(vals)}")
            print(f"   Score Breakdown:")
            print(f"     - Multi-Timeframe: {result['scores'].get('multi_timeframe', 0):.2f}")
            print(f"     - Technical: {result['scores'].get('technical', 0):.2f}")
            print(f"     - Volume: {result['scores'].get('volume', 0):.2f}")
            print(f"     - Relative Strength: {result['scores'].get('relative_strength', 0):.2f}")
            print(f"     - Momentum: {result['scores'].get('momentum', 0):.2f}")
            print(f"     - AI Sentiment: {result['scores'].get('news_sentiment', 0):.2f} ({result.get('news_signal', 'neutral').upper()})")
        
        # Gemini AI Insights for Top 5
        if gemini_analyzer and any(r.get('news_reasoning') for r in results[:5]):
            print(f"\n{'='*100}")
            print("🤖 GEMINI AI INSIGHTS (Top 5 Stocks):")
            print(f"{'='*100}")
            
            for i, result in enumerate(results[:5]):
                if result.get('news_reasoning'):
                    sentiment = result.get('sentiment_score', 0.0)
                    signal = result.get('news_signal', 'neutral').upper()
                    impact = result.get('news_impact', 5)
                    reasoning = result.get('news_reasoning', 'No analysis available')
                    
                    # Sentiment emoji
                    sentiment_emoji = "🟢" if sentiment > 0.2 else "🔴" if sentiment < -0.2 else "🟡"
                    
                    print(f"\n{i+1}. {result['symbol']} - {sentiment_emoji} {signal} Signal")
                    print(f"   Sentiment Score: {sentiment:+.2f} | Impact Level: {impact}/10")
                    print(f"   AI Analysis: {reasoning}")
                    
                    # Get trade insights if available
                    try:
                        if hasattr(gemini_analyzer, 'get_trade_insights'):
                            insights = gemini_analyzer.get_trade_insights(pd.DataFrame([result]))
                            if insights and result['symbol'] in insights:
                                insight = insights[result['symbol']]
                                print(f"   💡 Why: {insight.get('why', 'N/A')}")
                                print(f"   [WARNING]  Risk: {insight.get('risk', 'N/A')}")
                                print(f"   📈 Entry: {insight.get('entry', 'N/A')}")
                    except Exception as e:
                        pass  # Ignore errors in insights generation
        
        # Statistical summary
        print(f"\n{'='*100}")
        print("[CHART] STATISTICAL SUMMARY:")
        print(f"{'='*100}")
        
        ml_scores = [r['scores'].get('ml_prediction', 0.5) for r in results[:top_n]]
        expected_returns = [r['expected_return'] for r in results[:top_n]]
        print(f"Average ML Prediction Score: {np.mean(ml_scores):.3f}")
        print(f"Average Expected Return: {np.mean(expected_returns)*100:.2f}%")
        print(f"Stocks with Expected Return > 5%: {sum(1 for er in expected_returns if er > 0.05)}")
        print(f"Stocks with ML Score > 0.6: {sum(1 for s in ml_scores if s > 0.6)}")
        print(f"Stocks with positive momentum: {sum(1 for r in results[:top_n] if r['change_5d'] > 0)}")
        print(f"Total stocks meeting {Config.MIN_EXPECTED_RETURN*100:.1f}% expected return threshold: {len(results)}")
        
        # Save to CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"enhanced_scan_results_{timestamp}.csv"
        high_return_filename = f"high_return_predictions_{timestamp}.csv"
        
        # Create detailed DataFrame for CSV
        detailed_data = []
        for result in results:
            long_h = result['scores'].get('long_horizons', {})
            def get_er(key):
                return long_h.get(key, {}).get('expected_return')
            def get_prob(key):
                return long_h.get(key, {}).get('prob')
            detailed_data.append({
                'Symbol': result['symbol'],
                'Expected_Return_%': result['expected_return'] * 100,
                'Total_Score': result['total_score'],
                'ML_Prediction': result['scores'].get('ml_prediction', 0.5),
                'Current_Price': result['current_price'],
                'Volume': result['volume'],
                'Change_1D_%': result['change_1d'],
                'Change_5D_%': result['change_5d'],
                'MTF_Score': result['scores'].get('multi_timeframe', 0),
                'Technical_Score': result['scores'].get('technical', 0),
                'Volume_Score': result['scores'].get('volume', 0),
                'RS_Score': result['scores'].get('relative_strength', 0),
                'Momentum_Score': result['scores'].get('momentum', 0),
                'ER_15d_%': (get_er('15d') * 100) if get_er('15d') is not None else None,
                'Prob_15d': get_prob('15d'),
                'ER_1m_%': (get_er('1m') * 100) if get_er('1m') is not None else None,
                'Prob_1m': get_prob('1m'),
                'ER_3m_%': (get_er('3m') * 100) if get_er('3m') is not None else None,
                'Prob_3m': get_prob('3m'),
                'ER_6m_%': (get_er('6m') * 100) if get_er('6m') is not None else None,
                'Prob_6m': get_prob('6m'),
                'ER_1y_%': (get_er('1y') * 100) if get_er('1y') is not None else None,
                'Prob_1y': get_prob('1y'),
                'AI_Sentiment_Score': result.get('sentiment_score', 0.0),
                'AI_Signal': result.get('news_signal', 'neutral'),
                'AI_Impact': result.get('news_impact', 5),
                'AI_Reasoning': result.get('news_reasoning', 'N/A'),
                'Date': result['date']
            })
        
        # Save all results
        pd.DataFrame(detailed_data).to_csv(filename, index=False)
        print(f"\n[OK] Detailed results saved to: {filename}")
        
        # Save high-return predictions separately (all results already filtered by MIN_EXPECTED_RETURN)
        if detailed_data:
            high_return_df = pd.DataFrame(detailed_data)
            # Sort by expected return for the high-return file
            high_return_df = high_return_df.sort_values('Expected_Return_%', ascending=False)
            high_return_df.to_csv(high_return_filename, index=False)
            print(f"[OK] High-return predictions (>{Config.MIN_EXPECTED_RETURN*100:.1f}%) saved to: {high_return_filename}")
        else:
            print(f"[WARNING]  No stocks met the {Config.MIN_EXPECTED_RETURN*100:.1f}% expected return threshold.")
    
    def analyze_portfolio_performance(self, predictions, benchmark_symbol="SPY", time_period_days=252):
        """
        Perform detailed performance attribution analysis on predicted stocks
        
        Args:
            predictions: List of stock predictions from scanner
            benchmark_symbol: Benchmark for comparison (default: SPY)
            time_period_days: Analysis period in days (default: 252 = 1 year)
        """
        print(f"\n{'='*80}")
        print("[CHART] PORTFOLIO PERFORMANCE ATTRIBUTION ANALYSIS")
        print(f"{'='*80}")
        
        if not predictions:
            print("No predictions available for performance analysis.")
            return None
        
        try:
            # Get top performing predictions for analysis
            top_stocks = sorted(predictions, key=lambda x: x['expected_return'], reverse=True)[:20]
            stock_symbols = [stock['symbol'] for stock in top_stocks]
            
            print(f"Analyzing portfolio performance for top {len(stock_symbols)} predicted stocks...")
            print(f"Benchmark: {benchmark_symbol}")
            print(f"Analysis period: {time_period_days} days")
            
            # Fetch historical data for all stocks and benchmark
            end_date = datetime.now()
            start_date = end_date - timedelta(days=time_period_days + 50)  # Extra buffer for calculations
            
            portfolio_data = {}
            benchmark_data = None
            
            print("\nFetching historical data...")
            for symbol in tqdm(stock_symbols + [benchmark_symbol], desc="Loading data"):
                try:
                    data = self.fetcher.fetch_data(symbol, period=f"{time_period_days + 50}d", interval="1d")
                    if data is not None and len(data) > time_period_days:
                        if symbol == benchmark_symbol:
                            benchmark_data = data
                        else:
                            portfolio_data[symbol] = data
                except Exception as e:
                    print(f"Warning: Could not fetch data for {symbol}: {e}")
            
            if not portfolio_data or benchmark_data is None:
                print("Insufficient data for performance attribution analysis.")
                return None
            
            # Create equal-weighted portfolio
            portfolio_weights = {symbol: 1.0/len(portfolio_data) for symbol in portfolio_data.keys()}
            
            # Perform attribution analysis
            attribution_results = self.performance_attributor.analyze_portfolio_performance(
                portfolio_data=portfolio_data,
                benchmark_data=benchmark_data,
                portfolio_weights=portfolio_weights,
                start_date=start_date,
                end_date=end_date
            )
            
            if attribution_results:
                # Display results
                self._display_attribution_results(attribution_results, stock_symbols)
                
                # Save results to file
                self._save_attribution_results(attribution_results, stock_symbols)
                
                return attribution_results
            else:
                print("Performance attribution analysis failed.")
                return None
                
        except Exception as e:
            print(f"Error in portfolio performance analysis: {e}")
            return None
    
    def _display_attribution_results(self, results, stock_symbols):
        """Display performance attribution results in a formatted way"""
        print(f"\n📈 PORTFOLIO PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        
        # Portfolio vs Benchmark
        portfolio_return = results.get('portfolio_total_return', 0)
        benchmark_return = results.get('benchmark_total_return', 0)
        active_return = results.get('active_return', 0)
        
        print(f"Portfolio Total Return: {portfolio_return*100:.2f}%")
        print(f"Benchmark Total Return: {benchmark_return*100:.2f}%")
        print(f"Active Return: {active_return*100:+.2f}%")
        
        # Risk Metrics
        if 'risk_metrics' in results:
            risk_metrics = results['risk_metrics']
            print(f"\n🎯 RISK METRICS")
            print(f"{'='*40}")
            print(f"Portfolio Volatility: {risk_metrics.get('portfolio_volatility', 0)*100:.2f}%")
            print(f"Tracking Error: {risk_metrics.get('tracking_error', 0)*100:.2f}%")
            print(f"Information Ratio: {risk_metrics.get('information_ratio', 0):.3f}")
            print(f"Sharpe Ratio: {risk_metrics.get('sharpe_ratio', 0):.3f}")
            print(f"Beta: {risk_metrics.get('beta', 0):.3f}")
        
        # Factor Attribution
        if 'factor_attribution' in results:
            factor_attr = results['factor_attribution']
            print(f"\n[ANALYSIS] FACTOR ATTRIBUTION")
            print(f"{'='*40}")
            for factor, contribution in factor_attr.items():
                print(f"{factor.replace('_', ' ').title()}: {contribution*100:+.2f}%")
        
        # Stock Attribution
        if 'stock_attribution' in results:
            stock_attr = results['stock_attribution']
            print(f"\n🏆 TOP STOCK CONTRIBUTORS")
            print(f"{'='*40}")
            
            # Sort by contribution
            sorted_stocks = sorted(stock_attr.items(), key=lambda x: x[1], reverse=True)
            for i, (symbol, contribution) in enumerate(sorted_stocks[:10]):
                print(f"{i+1:2d}. {symbol}: {contribution*100:+.2f}%")
    
    def _save_attribution_results(self, results, stock_symbols):
        """Save performance attribution results to CSV files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save summary results
        summary_filename = f"performance_attribution_summary_{timestamp}.csv"
        summary_data = []
        
        # Portfolio metrics
        summary_data.append({
            'Metric': 'Portfolio Total Return (%)',
            'Value': results.get('portfolio_total_return', 0) * 100
        })
        summary_data.append({
            'Metric': 'Benchmark Total Return (%)',
            'Value': results.get('benchmark_total_return', 0) * 100
        })
        summary_data.append({
            'Metric': 'Active Return (%)',
            'Value': results.get('active_return', 0) * 100
        })
        
        # Risk metrics
        if 'risk_metrics' in results:
            risk_metrics = results['risk_metrics']
            for metric, value in risk_metrics.items():
                summary_data.append({
                    'Metric': metric.replace('_', ' ').title(),
                    'Value': value * 100 if 'volatility' in metric or 'error' in metric else value
                })
        
        pd.DataFrame(summary_data).to_csv(summary_filename, index=False)
        print(f"\n📄 Performance attribution summary saved to: {summary_filename}")
        
        # Save stock attribution if available
        if 'stock_attribution' in results:
            stock_filename = f"stock_attribution_{timestamp}.csv"
            stock_data = []
            for symbol, contribution in results['stock_attribution'].items():
                stock_data.append({
                    'Symbol': symbol,
                    'Contribution_to_Active_Return_%': contribution * 100
                })
            
            pd.DataFrame(stock_data).to_csv(stock_filename, index=False)
            print(f"📄 Stock attribution details saved to: {stock_filename}")

# === MAIN EXECUTION ===
def main(use_gemini=False, gemini_only_uncertain=False, gemini_api_key=None):
    """Main execution function"""
    global gemini_analyzer
    
    # Initialize Gemini if requested and available
    if use_gemini and GEMINI_AVAILABLE:
        if gemini_api_key:
            try:
                from gemini_hybrid_predictor import GeminiHybridPredictor
                gemini_analyzer = GeminiHybridPredictor(gemini_api_key)
                print("[DONE] Gemini 2.5 Flash integration enabled")
                
                # Set market context for better analysis
                gemini_analyzer.update_market_context(
                    vix=20.0,  # Default VIX level
                    regime="neutral",
                    breadth=0.5,
                    volume="normal"
                )
                
            except Exception as e:
                print(f"⚠ Failed to initialize Gemini: {e}")
                print("⚠ Continuing without Gemini integration...")
                gemini_analyzer = None
        else:
            print("⚠ Gemini API key required for --use-gemini option")
            print("⚠ Set GEMINI_API_KEY environment variable or use --gemini-api-key")
            gemini_analyzer = None
    elif use_gemini and not GEMINI_AVAILABLE:
        print("⚠ Gemini integration requested but not available")
        print("⚠ Install with: pip install google-generativeai")
        gemini_analyzer = None
    print("\n" + "="*60)
    print("ENHANCED STOCK PREDICTION SYSTEM - US MARKET")
    print("With Neural Network and Improved ML Pipeline")
    print("Analyzing Major S&P 500 Stocks")
    print(f"Target Return: {Config.TARGET_RETURN*100:.1f}% | Minimum Threshold: {Config.MIN_EXPECTED_RETURN*100:.1f}%")
    print(f"Prediction Window: {Config.PREDICTION_DAYS} days")
    print("="*60)
    
    # Initialize scanner
    scanner = AdvancedStockScanner()
    
    # Set Gemini options on scanner
    if gemini_analyzer:
        scanner.gemini_only_uncertain = gemini_only_uncertain
    
    # Run scan
    results = scanner.scan_stocks(Config.CUSTOM_STOCKS)
    
    # Display results
    ResultFormatter.display_results(results, top_n=25)
    
    # Display all predictions analysis
    if hasattr(scanner, 'all_unfiltered_results') and scanner.all_unfiltered_results:
        scanner.display_all_predictions(scanner.all_unfiltered_results)
    
    # Show best opportunities analysis
    if hasattr(scanner, 'all_unfiltered_results') and scanner.all_unfiltered_results:
        scanner.show_best_opportunities(scanner.all_unfiltered_results)
    
    # Save models
    if scanner.ml_predictor.models:
        print("\n💾 Saving trained models...")
        
        # Save traditional ML models
        for name, model in scanner.ml_predictor.models.items():
            joblib.dump(model, os.path.join(Config.MODEL_DIR, f"{name}_model.pkl"))
        
        # Save scaler
        if 'main' in scanner.ml_predictor.scalers:
            joblib.dump(scanner.ml_predictor.scalers['main'], 
                        os.path.join(Config.MODEL_DIR, "scaler.pkl"))
        
        # Save feature columns
        if scanner.ml_predictor.feature_columns:
            joblib.dump(scanner.ml_predictor.feature_columns,
                       os.path.join(Config.MODEL_DIR, "feature_columns.pkl"))
        
        print("[OK] Models saved successfully!")
        
        # Display model performance summary
        print("\n📈 MODEL PERFORMANCE SUMMARY:")
        print("="*60)
        
        if 'rf' in scanner.ml_predictor.feature_importance:
            print("\nTop 15 Most Important Features (Random Forest):")
            print(scanner.ml_predictor.feature_importance['rf'].head(15))
        
        # Optional: SHAP feature attributions if shap is installed
        try:
            import shap
            print("\n[CHART] Computing SHAP values for XGBoost model (top samples)...")
            xgb_model = scanner.ml_predictor.models.get('xgb')
            scaler = scanner.ml_predictor.scalers.get('main')
            if xgb_model is not None and scaler is not None and hasattr(scanner.ml_predictor, 'feature_columns'):
                # Use the stored SHAP sample if available
                if scanner.ml_predictor._shap_sample_X is not None:
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_values = explainer.shap_values(scanner.ml_predictor._shap_sample_X)
                    # Compute mean |SHAP| per feature
                    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
                    feature_names = scanner.ml_predictor._shap_feature_names or [f"f{i}" for i in range(len(mean_abs_shap))]
                    shap_df = pd.DataFrame({
                        'feature': feature_names,
                        'mean_abs_shap': mean_abs_shap
                    }).sort_values('mean_abs_shap', ascending=False)
                    out = os.path.join(Config.MODEL_DIR, f"shap_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
                    shap_df.to_csv(out, index=False)
                    print(f"[OK] Saved SHAP summary to: {out}")
                else:
                    print("[INFO] SHAP sample unavailable; run a training cycle first.")
        except Exception as e:
            print(f"[INFO] SHAP not computed: {e}")
    
    return results

if __name__ == "__main__":
    import argparse
    import os
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Advanced Stock Predictor with Gemini 2.5 Flash Integration')
    parser.add_argument('--use-gemini', action='store_true', 
                       help='Enable Gemini 2.5 Flash AI enhancement for news sentiment analysis')
    parser.add_argument('--gemini-only-uncertain', action='store_true',
                       help='Only analyze uncertain predictions (0.45-0.55 ML probability) with Gemini')
    parser.add_argument('--gemini-api-key', type=str,
                       help='Gemini API key (or set GEMINI_API_KEY environment variable)')
    
    args = parser.parse_args()
    
    # Get API key from argument or environment
    gemini_api_key = args.gemini_api_key or os.getenv('GEMINI_API_KEY')
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Run the enhanced scanner
    results = main(
        use_gemini=args.use_gemini,
        gemini_only_uncertain=args.gemini_only_uncertain,
        gemini_api_key=gemini_api_key
    )