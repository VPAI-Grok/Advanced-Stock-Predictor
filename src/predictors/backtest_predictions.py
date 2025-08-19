"""
Stock Prediction Backtesting System
Evaluates the accuracy and profitability of saved stock predictions
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# === IMPORTS ===
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import concurrent.futures
from typing import Dict, List, Tuple, Optional
import joblib

# === CONFIGURATION ===
class BacktestConfig:
    # Target return threshold (should match the original prediction model)
    TARGET_RETURN = 0.02  # 2%
    
    # Backtesting periods
    BACKTEST_PERIODS = [3, 5, 10]  # Days to check returns
    
    # Trading simulation parameters
    COMMISSION_BPS = 5.0      # 5 bps per round-trip commission
    SLIPPAGE_BPS = 5.0        # 5 bps estimated slippage per round-trip
    TRANSACTION_COST = 0.001  # Legacy: 0.1% (kept for backward compatibility)
    INITIAL_CAPITAL = 100000  # $100,000 initial capital for US market
    POSITION_SIZE = 0.1  # 10% of capital per position
    
    # Data fetching
    MAX_WORKERS = 8
    CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "backtest_cache")
    
    # Risk-free rate for Sharpe ratio (US 10-year Treasury yield)
    RISK_FREE_RATE = 0.045  # 4.5% annual (approximate current US rate)

# Create directories
os.makedirs(BacktestConfig.CACHE_DIR, exist_ok=True)

# === DATA FETCHER FOR BACKTESTING ===
class BacktestDataFetcher:
    def __init__(self):
        self.cache_dir = BacktestConfig.CACHE_DIR
        
    def fetch_price_data(self, symbol: str, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """Fetch price data for backtesting period"""
        try:
            # Add some buffer days to ensure we get enough data
            fetch_start = start_date - timedelta(days=5)
            fetch_end = end_date + timedelta(days=5)
            
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=fetch_start, end=fetch_end, interval='1d')
            
            if data.empty:
                print(f"No data available for {symbol} from {start_date} to {end_date}")
                return None
                
            return data
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def get_price_on_date(self, data: pd.DataFrame, target_date: datetime) -> Optional[float]:
        """Get closing price on or after target date"""
        try:
            # Convert target_date to timezone-naive if it has timezone info
            if hasattr(target_date, 'tz') and target_date.tz is not None:
                target_date = target_date.tz_localize(None)
            elif hasattr(target_date, 'tzinfo') and target_date.tzinfo is not None:
                target_date = target_date.replace(tzinfo=None)
            
            # Ensure data index is timezone-naive
            if hasattr(data.index, 'tz') and data.index.tz is not None:
                data_index = data.index.tz_localize(None)
            else:
                data_index = data.index
            
            # Find the first available trading day on or after target_date
            available_dates = data_index[data_index >= target_date]
            if len(available_dates) == 0:
                return None
            
            closest_date = available_dates[0]
            # Use original index to get the price
            original_closest = data.index[data_index == closest_date][0]
            return data.loc[original_closest, 'Close']
            
        except Exception as e:
            print(f"Error getting price on date {target_date}: {e}")
            return None

# === PREDICTION LOADER ===
class PredictionLoader:
    def __init__(self):
        pass
    
    def load_prediction_files(self) -> List[pd.DataFrame]:
        """Load all prediction CSV files from current directory"""
        # Look for prediction files (both enhanced_scan_results and high_return_predictions)
        prediction_patterns = [
            "enhanced_scan_results_*.csv",
            "high_return_predictions_*.csv"
        ]
        
        prediction_files = []
        for pattern in prediction_patterns:
            prediction_files.extend(glob.glob(pattern))
        
        if not prediction_files:
            print("No prediction files found in current directory.")
            print("Looking for files matching: enhanced_scan_results_*.csv or high_return_predictions_*.csv")
            return []
        
        print(f"Found {len(prediction_files)} prediction files:")
        for file in prediction_files:
            print(f"  - {file}")
        
        loaded_predictions = []
        for file in prediction_files:
            try:
                df = pd.read_csv(file)
                df['prediction_file'] = file
                
                # Extract timestamp from filename
                if '_' in file:
                    timestamp_str = file.split('_')[-1].replace('.csv', '')
                    try:
                        prediction_date = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                        # Convert to timezone-naive
                        if hasattr(prediction_date, 'tz') and prediction_date.tz is not None:
                            prediction_date = prediction_date.tz_localize(None)
                        
                        # Check if prediction date is in the future or too recent for backtesting
                        current_date = datetime.now()
                        min_backtest_date = current_date - timedelta(days=max(BacktestConfig.BACKTEST_PERIODS) + 10)
                        
                        if prediction_date > min_backtest_date:
                            print(f"Warning: Prediction date {prediction_date} is too recent for backtesting. Using earlier date.")
                            # Use a date that allows for backtesting with sufficient future data
                            prediction_date = min_backtest_date
                        
                        # Ensure we have a reasonable minimum past date
                        earliest_allowed = datetime(2023, 1, 1)  # Don't go before 2023
                        if prediction_date < earliest_allowed:
                            prediction_date = earliest_allowed
                        
                        df['prediction_date'] = prediction_date
                    except:
                        # Use a safe past date for testing if parsing fails
                        current_date = datetime.now()
                        safe_backtest_date = current_date - timedelta(days=max(BacktestConfig.BACKTEST_PERIODS) + 30)
                        df['prediction_date'] = max(safe_backtest_date, datetime(2023, 1, 1))
                
                loaded_predictions.append(df)
                print(f"Loaded {len(df)} predictions from {file}")
                
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        return loaded_predictions
    
    def combine_predictions(self, prediction_dfs: List[pd.DataFrame]) -> pd.DataFrame:
        """Combine all prediction DataFrames"""
        if not prediction_dfs:
            return pd.DataFrame()
        
        combined = pd.concat(prediction_dfs, ignore_index=True)
        
        # Standardize column names
        column_mapping = {
            'Expected_Return_%': 'Expected_Return_Pct',
            'ML_Prediction': 'ML_Probability',
            'Current_Price': 'Prediction_Price',
            'Change_1D_%': 'Change_1D_Pct',
            'Change_5D_%': 'Change_5D_Pct'
        }
        
        combined = combined.rename(columns=column_mapping)
        
        # Ensure required columns exist
        required_columns = ['Symbol', 'ML_Probability', 'Prediction_Price', 'prediction_date']
        missing_columns = [col for col in required_columns if col not in combined.columns]
        
        if missing_columns:
            print(f"Warning: Missing required columns: {missing_columns}")
            return pd.DataFrame()
        
        return combined

# === BACKTEST ENGINE ===
class BacktestEngine:
    def __init__(self):
        self.data_fetcher = BacktestDataFetcher()
        self.results = []
        
    def backtest_predictions(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Main backtesting function"""
        print(f"\n{'='*60}")
        print("BACKTESTING STOCK PREDICTIONS")
        print(f"{'='*60}")
        print(f"Total predictions to test: {len(predictions_df)}")
        
        # Ensure prediction_date is properly formatted as datetime
        if 'prediction_date' in predictions_df.columns:
            predictions_df['prediction_date'] = pd.to_datetime(predictions_df['prediction_date'])
        else:
            print("Warning: No prediction_date column found. Adding safe backtest date.")
            # Use a date that allows for proper backtesting
            current_date = datetime.now()
            safe_backtest_date = current_date - timedelta(days=max(BacktestConfig.BACKTEST_PERIODS) + 30)
            predictions_df['prediction_date'] = pd.to_datetime(max(safe_backtest_date, datetime(2023, 1, 1)).date())
        
        results = []
        
        # Group by symbol to minimize API calls
        symbol_groups = predictions_df.groupby('Symbol')
        
        for symbol, group in tqdm(symbol_groups, desc="Backtesting symbols"):
            symbol_results = self._backtest_symbol(symbol, group)
            results.extend(symbol_results)
        
        if not results:
            print("No backtest results generated.")
            return pd.DataFrame()
        
        results_df = pd.DataFrame(results)
        self.results = results_df
        
        return results_df
    
    def _backtest_symbol(self, symbol: str, predictions: pd.DataFrame) -> List[Dict]:
        """Backtest all predictions for a specific symbol"""
        results = []
        
        # Get the date range needed for this symbol
        # Ensure dates are datetime objects
        predictions['prediction_date'] = pd.to_datetime(predictions['prediction_date'])
        min_date = predictions['prediction_date'].min()
        max_date = predictions['prediction_date'].max()
        
        # Add buffer for backtesting periods
        end_date = max_date + timedelta(days=max(BacktestConfig.BACKTEST_PERIODS) + 5)
        
        # Fetch price data
        price_data = self.data_fetcher.fetch_price_data(symbol, min_date, end_date)
        
        if price_data is None or price_data.empty:
            print(f"Skipping {symbol} - no price data available for period {min_date} to {end_date}")
            return results
        
        print(f"Processing {symbol}: {len(predictions)} predictions, data from {price_data.index.min()} to {price_data.index.max()}")
        
        # Process each prediction
        for _, prediction in predictions.iterrows():
            result = self._backtest_single_prediction(symbol, prediction, price_data)
            if result:
                results.append(result)
        
        return results
    
    def _backtest_single_prediction(self, symbol: str, prediction: pd.Series, price_data: pd.DataFrame) -> Optional[Dict]:
        """Backtest a single prediction"""
        try:
            # Ensure prediction_date is a datetime object
            prediction_date = pd.to_datetime(prediction['prediction_date'])
            predicted_price = prediction['Prediction_Price']
            ml_probability = prediction['ML_Probability']
            
            # Get actual price on prediction date (or next trading day)
            actual_prediction_price = self.data_fetcher.get_price_on_date(price_data, prediction_date)
            
            if actual_prediction_price is None:
                print(f"No price data available for {symbol} on {prediction_date}")
                # Try to find the nearest available trading day within a reasonable window
                for days_offset in range(1, 8):  # Try up to 7 days before/after
                    # Try days after first (future direction)
                    future_date = prediction_date + timedelta(days=days_offset)
                    future_price = self.data_fetcher.get_price_on_date(price_data, future_date)
                    if future_price is not None:
                        print(f"Using price from {future_date} ({days_offset} days after prediction)")
                        actual_prediction_price = future_price
                        prediction_date = future_date  # Update prediction date
                        break
                    
                    # Try days before if future didn't work
                    past_date = prediction_date - timedelta(days=days_offset)
                    past_price = self.data_fetcher.get_price_on_date(price_data, past_date)
                    if past_price is not None:
                        print(f"Using price from {past_date} ({days_offset} days before prediction)")
                        actual_prediction_price = past_price
                        prediction_date = past_date  # Update prediction date
                        break
                else:
                    print(f"No price data found within 7 days of {prediction_date} for {symbol}")
                    return None
            
            result = {
                'symbol': symbol,
                'prediction_date': prediction_date,
                'predicted_price': predicted_price,
                'actual_prediction_price': actual_prediction_price,
                'ml_probability': ml_probability,
                'expected_return_pct': prediction.get('Expected_Return_Pct', 0),
                'prediction_file': prediction.get('prediction_file', 'unknown')
            }
            
            # Calculate actual returns for different periods
            for days in BacktestConfig.BACKTEST_PERIODS:
                future_date = prediction_date + timedelta(days=days)
                future_price = self.data_fetcher.get_price_on_date(price_data, future_date)
                
                if future_price is not None:
                    actual_return = (future_price / actual_prediction_price) - 1
                    result[f'actual_return_{days}d'] = actual_return
                    result[f'future_price_{days}d'] = future_price
                    
                    # Check if prediction was correct (price increased by target %)
                    prediction_correct = actual_return >= BacktestConfig.TARGET_RETURN
                    result[f'prediction_correct_{days}d'] = prediction_correct
                    
                    # Calculate profit/loss for trading simulation
                    if ml_probability > 0.5:  # Only "trade" if model is confident
                        gross_return = actual_return
                        # Cost model: commission + slippage in decimal
                        round_trip_cost = (BacktestConfig.COMMISSION_BPS + BacktestConfig.SLIPPAGE_BPS) / 10000.0
                        net_return = gross_return - round_trip_cost
                        result[f'trade_return_{days}d'] = net_return
                        result[f'trade_profit_{days}d'] = BacktestConfig.INITIAL_CAPITAL * BacktestConfig.POSITION_SIZE * net_return
                    else:
                        result[f'trade_return_{days}d'] = 0
                        result[f'trade_profit_{days}d'] = 0
                else:
                    result[f'actual_return_{days}d'] = np.nan
                    result[f'future_price_{days}d'] = np.nan
                    result[f'prediction_correct_{days}d'] = False
                    result[f'trade_return_{days}d'] = 0
                    result[f'trade_profit_{days}d'] = 0
            
            return result
            
        except Exception as e:
            print(f"Error backtesting prediction for {symbol}: {e}")
            return None

# === PERFORMANCE ANALYZER ===
class PerformanceAnalyzer:
    def __init__(self, backtest_results: pd.DataFrame):
        self.results = backtest_results
        
    def calculate_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics"""
        if self.results.empty:
            return {}
        
        metrics = {}
        
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_metrics = self._calculate_period_metrics(days)
            metrics[f'{days}d'] = period_metrics
        
        # Overall metrics
        metrics['overall'] = self._calculate_overall_metrics()
        
        return metrics
    
    def _calculate_period_metrics(self, days: int) -> Dict:
        """Calculate metrics for a specific time period"""
        correct_col = f'prediction_correct_{days}d'
        return_col = f'actual_return_{days}d'
        trade_return_col = f'trade_return_{days}d'
        trade_profit_col = f'trade_profit_{days}d'
        
        # Filter out NaN values
        valid_data = self.results.dropna(subset=[correct_col, return_col])
        
        if valid_data.empty:
            return {}
        
        # Basic accuracy metrics
        predictions = valid_data['ml_probability'] > 0.5
        actual_outcomes = valid_data[correct_col]
        
        accuracy = accuracy_score(actual_outcomes, predictions) if len(predictions) > 0 else 0
        precision = precision_score(actual_outcomes, predictions, zero_division=0) if len(predictions) > 0 else 0
        recall = recall_score(actual_outcomes, predictions, zero_division=0) if len(predictions) > 0 else 0
        
        # Return statistics
        returns = valid_data[return_col]
        mean_return = returns.mean()
        std_return = returns.std()
        
        # Trading simulation metrics
        trade_returns = valid_data[trade_return_col]
        total_trades = (trade_returns != 0).sum()
        profitable_trades = (trade_returns > 0).sum()
        win_rate = profitable_trades / total_trades if total_trades > 0 else 0
        
        total_profit = valid_data[trade_profit_col].sum()
        avg_profit_per_trade = total_profit / total_trades if total_trades > 0 else 0
        
        # Risk metrics
        sharpe_ratio = self._calculate_sharpe_ratio(trade_returns, days)
        max_drawdown = self._calculate_max_drawdown(trade_returns)
        
        return {
            'total_predictions': len(valid_data),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'mean_return': mean_return,
            'std_return': std_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'profitable_trades': profitable_trades,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'avg_profit_per_trade': avg_profit_per_trade,
            'best_return': returns.max(),
            'worst_return': returns.min()
        }
    
    def _calculate_overall_metrics(self) -> Dict:
        """Calculate overall portfolio metrics"""
        # Use 5-day returns as the primary metric
        primary_period = 5
        return_col = f'actual_return_{primary_period}d'
        trade_profit_col = f'trade_profit_{primary_period}d'
        
        valid_data = self.results.dropna(subset=[return_col])
        
        if valid_data.empty:
            return {}
        
        # Portfolio performance if all recommendations were followed
        total_portfolio_return = valid_data[return_col].mean()
        portfolio_volatility = valid_data[return_col].std()
        
        # Trading simulation portfolio
        total_trading_profit = valid_data[trade_profit_col].sum()
        portfolio_return_pct = total_trading_profit / BacktestConfig.INITIAL_CAPITAL
        
        return {
            'portfolio_return': total_portfolio_return,
            'portfolio_volatility': portfolio_volatility,
            'total_trading_profit': total_trading_profit,
            'portfolio_return_pct': portfolio_return_pct,
            'num_symbols': self.results['symbol'].nunique(),
            'prediction_period_days': (self.results['prediction_date'].max() - self.results['prediction_date'].min()).days
        }
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, days: int) -> float:
        """Calculate annualized Sharpe ratio"""
        if returns.empty or returns.std() == 0:
            return 0
        
        # Annualize the returns and risk-free rate
        trading_days_per_year = 252
        annualization_factor = trading_days_per_year / days
        
        annualized_return = returns.mean() * annualization_factor
        annualized_std = returns.std() * np.sqrt(annualization_factor)
        
        if annualized_std == 0:
            return 0
        
        sharpe_ratio = (annualized_return - BacktestConfig.RISK_FREE_RATE) / annualized_std
        return sharpe_ratio
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown"""
        if returns.empty:
            return 0
        
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        
        return drawdown.min()
    
    def get_best_worst_predictions(self, n: int = 5) -> Dict:
        """Get best and worst predictions"""
        if self.results.empty:
            return {'best': pd.DataFrame(), 'worst': pd.DataFrame()}
        
        # Use 5-day returns for ranking
        return_col = 'actual_return_5d'
        
        if return_col not in self.results.columns:
            return {'best': pd.DataFrame(), 'worst': pd.DataFrame()}
        
        valid_results = self.results.dropna(subset=[return_col])
        
        if valid_results.empty:
            return {'best': pd.DataFrame(), 'worst': pd.DataFrame()}
        
        best = valid_results.nlargest(n, return_col)
        worst = valid_results.nsmallest(n, return_col)
        
        return {'best': best, 'worst': worst}

# === REPORT GENERATOR ===
class ReportGenerator:
    def __init__(self, backtest_results: pd.DataFrame, performance_metrics: Dict):
        self.results = backtest_results
        self.metrics = performance_metrics
        self.analyzer = PerformanceAnalyzer(backtest_results)
        
    def generate_comprehensive_report(self):
        """Generate and display comprehensive backtest report"""
        print(f"\n{'='*80}")
        print("COMPREHENSIVE BACKTEST REPORT")
        print(f"{'='*80}")
        
        if self.results.empty:
            print("No backtest results to report.")
            return
        
        self._print_overview()
        self._print_accuracy_metrics()
        self._print_return_analysis()
        self._print_trading_simulation()
        self._print_risk_metrics()
        self._print_best_worst_predictions()
        
    def _print_overview(self):
        """Print overview section"""
        print(f"\n[CHART] OVERVIEW:")
        print(f"{'='*40}")
        
        if 'overall' in self.metrics:
            overall = self.metrics['overall']
            print(f"Total Predictions Analyzed: {len(self.results)}")
            print(f"Unique Symbols: {overall.get('num_symbols', 0)}")
            print(f"Prediction Period: {overall.get('prediction_period_days', 0)} days")
            print(f"Date Range: {self.results['prediction_date'].min().strftime('%Y-%m-%d')} to {self.results['prediction_date'].max().strftime('%Y-%m-%d')}")
    
    def _print_accuracy_metrics(self):
        """Print accuracy metrics for all periods"""
        print(f"\n🎯 PREDICTION ACCURACY:")
        print(f"{'='*40}")
        
        accuracy_data = []
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_key = f'{days}d'
            if period_key in self.metrics:
                metrics = self.metrics[period_key]
                accuracy_data.append({
                    'Period': f'{days} days',
                    'Accuracy': f"{metrics.get('accuracy', 0):.3f}",
                    'Precision': f"{metrics.get('precision', 0):.3f}",
                    'Recall': f"{metrics.get('recall', 0):.3f}",
                    'Predictions': metrics.get('total_predictions', 0)
                })
        
        if accuracy_data:
            df_accuracy = pd.DataFrame(accuracy_data)
            print(df_accuracy.to_string(index=False))
    
    def _print_return_analysis(self):
        """Print return analysis"""
        print(f"\n📈 RETURN ANALYSIS:")
        print(f"{'='*40}")
        
        return_data = []
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_key = f'{days}d'
            if period_key in self.metrics:
                metrics = self.metrics[period_key]
                return_data.append({
                    'Period': f'{days} days',
                    'Mean Return %': f"{metrics.get('mean_return', 0)*100:.2f}",
                    'Std Dev %': f"{metrics.get('std_return', 0)*100:.2f}",
                    'Best Return %': f"{metrics.get('best_return', 0)*100:.2f}",
                    'Worst Return %': f"{metrics.get('worst_return', 0)*100:.2f}"
                })
        
        if return_data:
            df_returns = pd.DataFrame(return_data)
            print(df_returns.to_string(index=False))
    
    def _print_trading_simulation(self):
        """Print trading simulation results"""
        print(f"\n💰 TRADING SIMULATION:")
        print(f"{'='*40}")
        print(f"Initial Capital: ${BacktestConfig.INITIAL_CAPITAL:,.0f}")
        print(f"Position Size: {BacktestConfig.POSITION_SIZE*100:.1f}% per trade")
        print(f"Transaction Cost: {BacktestConfig.TRANSACTION_COST*100:.1f}%")
        
        trading_data = []
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_key = f'{days}d'
            if period_key in self.metrics:
                metrics = self.metrics[period_key]
                trading_data.append({
                    'Period': f'{days} days',
                    'Total Trades': metrics.get('total_trades', 0),
                    'Win Rate %': f"{metrics.get('win_rate', 0)*100:.1f}",
                    'Total Profit $': f"{metrics.get('total_profit', 0):,.0f}",
                    'Avg Profit/Trade $': f"{metrics.get('avg_profit_per_trade', 0):,.0f}"
                })
        
        if trading_data:
            df_trading = pd.DataFrame(trading_data)
            print(df_trading.to_string(index=False))
        
        # Overall portfolio performance
        if 'overall' in self.metrics:
            overall = self.metrics['overall']
            print(f"\nPortfolio Performance:")
            print(f"Total Trading Profit: ${overall.get('total_trading_profit', 0):,.0f}")
            print(f"Portfolio Return: {overall.get('portfolio_return_pct', 0)*100:.2f}%")
    
    def _print_risk_metrics(self):
        """Print risk-adjusted metrics"""
        print(f"\n⚖️ RISK-ADJUSTED METRICS:")
        print(f"{'='*40}")
        
        risk_data = []
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_key = f'{days}d'
            if period_key in self.metrics:
                metrics = self.metrics[period_key]
                risk_data.append({
                    'Period': f'{days} days',
                    'Sharpe Ratio': f"{metrics.get('sharpe_ratio', 0):.3f}",
                    'Max Drawdown %': f"{metrics.get('max_drawdown', 0)*100:.2f}"
                })
        
        if risk_data:
            df_risk = pd.DataFrame(risk_data)
            print(df_risk.to_string(index=False))
    
    def _print_best_worst_predictions(self):
        """Print best and worst predictions"""
        best_worst = self.analyzer.get_best_worst_predictions(5)
        
        if not best_worst['best'].empty:
            print(f"\n🏆 TOP 5 BEST PREDICTIONS:")
            print(f"{'='*40}")
            for i, (_, pred) in enumerate(best_worst['best'].iterrows()):
                return_5d = pred.get('actual_return_5d', 0) * 100
                print(f"{i+1}. {pred['symbol']} - {return_5d:.2f}% return (Predicted: {pred['ml_probability']:.3f})")
        
        if not best_worst['worst'].empty:
            print(f"\n💔 TOP 5 WORST PREDICTIONS:")
            print(f"{'='*40}")
            for i, (_, pred) in enumerate(best_worst['worst'].iterrows()):
                return_5d = pred.get('actual_return_5d', 0) * 100
                print(f"{i+1}. {pred['symbol']} - {return_5d:.2f}% return (Predicted: {pred['ml_probability']:.3f})")
    
    def save_results(self, filename: str = None):
        """Save backtest results to CSV"""
        if self.results.empty:
            print("No results to save.")
            return
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backtest_results_{timestamp}.csv"
        
        # Prepare detailed results for CSV
        results_for_csv = self.results.copy()
        
        # Add summary metrics to each row
        for days in BacktestConfig.BACKTEST_PERIODS:
            period_key = f'{days}d'
            if period_key in self.metrics:
                metrics = self.metrics[period_key]
                results_for_csv[f'overall_accuracy_{days}d'] = metrics.get('accuracy', 0)
                results_for_csv[f'overall_sharpe_{days}d'] = metrics.get('sharpe_ratio', 0)
        
        results_for_csv.to_csv(filename, index=False)
        print(f"\n[OK] Backtest results saved to: {filename}")
        
        # Also save a summary metrics file
        summary_filename = filename.replace('backtest_results_', 'backtest_summary_')
        
        summary_data = []
        for period, metrics in self.metrics.items():
            if period != 'overall':
                summary_data.append({
                    'Period': period,
                    **metrics
                })
        
        if summary_data:
            pd.DataFrame(summary_data).to_csv(summary_filename, index=False)
            print(f"[OK] Summary metrics saved to: {summary_filename}")

# === MAIN EXECUTION ===
def main():
    """Main backtesting function"""
    print("\n" + "="*60)
    print("STOCK PREDICTION BACKTESTING SYSTEM")
    print("="*60)
    
    # Load predictions
    print("\n1. Loading prediction files...")
    loader = PredictionLoader()
    prediction_dfs = loader.load_prediction_files()
    
    if not prediction_dfs:
        print("No prediction files found. Exiting.")
        return
    
    # Combine all predictions
    print("\n2. Combining predictions...")
    all_predictions = loader.combine_predictions(prediction_dfs)
    
    if all_predictions.empty:
        print("No valid predictions found. Exiting.")
        return
    
    print(f"Total predictions loaded: {len(all_predictions)}")
    print(f"Unique symbols: {all_predictions['Symbol'].nunique()}")
    print(f"Date range: {all_predictions['prediction_date'].min()} to {all_predictions['prediction_date'].max()}")
    print(f"Sample columns: {list(all_predictions.columns)}")
    print(f"Sample prediction data:")
    print(all_predictions[['Symbol', 'ML_Probability', 'Prediction_Price', 'prediction_date']].head())
    
    # Run backtest
    print("\n3. Running backtest...")
    engine = BacktestEngine()
    backtest_results = engine.backtest_predictions(all_predictions)
    
    if backtest_results.empty:
        print("No backtest results generated. Exiting.")
        return None, None
    
    # Calculate performance metrics
    print("\n4. Calculating performance metrics...")
    analyzer = PerformanceAnalyzer(backtest_results)
    metrics = analyzer.calculate_metrics()
    
    # Generate report
    print("\n5. Generating comprehensive report...")
    reporter = ReportGenerator(backtest_results, metrics)
    reporter.generate_comprehensive_report()
    
    # Save results
    print("\n6. Saving results...")
    reporter.save_results()
    
    print(f"\n{'='*60}")
    print("BACKTESTING COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    
    return backtest_results, metrics

if __name__ == "__main__":
    # Run the backtesting system
    try:
        result = main()
        if result is not None:
            results, performance_metrics = result
            print("Backtesting completed successfully!")
        else:
            print("Backtesting failed - no results generated.")
    except Exception as e:
        print(f"Backtesting failed with error: {e}")
        import traceback
        traceback.print_exc()