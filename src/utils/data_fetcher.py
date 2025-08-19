#!/usr/bin/env python3
"""
Data Fetcher Module

This module provides functionality to fetch stock data from various sources,
including Yahoo Finance and other financial data APIs.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import logging

class DataFetcher:
    """
    A class to fetch and process stock market data from various sources.
    """
    
    def __init__(self):
        """Initialize the DataFetcher with default settings."""
        self.logger = logging.getLogger(__name__)
        
    def get_stock_data(self, symbol, period="1y", interval="1d"):
        """
        Fetch stock data for a given symbol.
        
        Args:
            symbol (str): Stock symbol (e.g., 'AAPL', 'MSFT')
            period (str): Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval (str): Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
            
        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        try:
            # Suppress yfinance warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                # Create ticker object
                ticker = yf.Ticker(symbol)
                
                # Fetch historical data
                data = ticker.history(period=period, interval=interval)
                
                if data.empty:
                    self.logger.warning(f"No data found for symbol: {symbol}")
                    return None
                
                # Clean column names
                data.columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
                
                # Remove unnecessary columns if they exist
                if 'Dividends' in data.columns:
                    data = data.drop('Dividends', axis=1)
                if 'Stock Splits' in data.columns:
                    data = data.drop('Stock Splits', axis=1)
                
                return data
                
        except Exception as e:
            self.logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def get_multiple_stocks(self, symbols, period="1y", interval="1d"):
        """
        Fetch data for multiple stock symbols.
        
        Args:
            symbols (list): List of stock symbols
            period (str): Time period
            interval (str): Data interval
            
        Returns:
            dict: Dictionary with symbol as key and DataFrame as value
        """
        data_dict = {}
        
        for symbol in symbols:
            data = self.get_stock_data(symbol, period, interval)
            if data is not None:
                data_dict[symbol] = data
            else:
                self.logger.warning(f"Failed to fetch data for {symbol}")
        
        return data_dict
    
    def get_company_info(self, symbol):
        """
        Get company information for a stock symbol.
        
        Args:
            symbol (str): Stock symbol
            
        Returns:
            dict: Company information
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return info
        except Exception as e:
            self.logger.error(f"Error fetching company info for {symbol}: {e}")
            return {}
    
    def calculate_returns(self, data, period=1):
        """
        Calculate returns for given stock data.
        
        Args:
            data (pd.DataFrame): Stock data with Close prices
            period (int): Period for return calculation
            
        Returns:
            pd.Series: Returns
        """
        if 'Close' not in data.columns:
            raise ValueError("Data must contain 'Close' column")
        
        returns = data['Close'].pct_change(period).dropna()
        return returns
    
    def calculate_technical_indicators(self, data):
        """
        Calculate basic technical indicators.
        
        Args:
            data (pd.DataFrame): Stock data with OHLCV
            
        Returns:
            pd.DataFrame: Data with additional technical indicators
        """
        df = data.copy()
        
        # Simple Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # Exponential Moving Averages
        df['EMA_10'] = df['Close'].ewm(span=10).mean()
        df['EMA_20'] = df['Close'].ewm(span=20).mean()
        
        # RSI (Relative Strength Index)
        df['RSI'] = self._calculate_rsi(df['Close'])
        
        # MACD
        df['MACD'], df['MACD_Signal'] = self._calculate_macd(df['Close'])
        
        # Bollinger Bands
        df['BB_Upper'], df['BB_Lower'] = self._calculate_bollinger_bands(df['Close'])
        
        return df
    
    def _calculate_rsi(self, prices, window=14):
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """Calculate MACD indicator."""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal).mean()
        return macd, macd_signal
    
    def _calculate_bollinger_bands(self, prices, window=20, num_std=2):
        """Calculate Bollinger Bands."""
        sma = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        return upper_band, lower_band
    
    def get_market_data(self, symbols=None):
        """
        Get market overview data.
        
        Args:
            symbols (list): List of market index symbols
            
        Returns:
            dict: Market data
        """
        if symbols is None:
            symbols = ['^GSPC', '^DJI', '^IXIC']  # S&P 500, Dow Jones, NASDAQ
        
        market_data = {}
        for symbol in symbols:
            data = self.get_stock_data(symbol, period="5d", interval="1d")
            if data is not None:
                current_price = data['Close'].iloc[-1]
                prev_price = data['Close'].iloc[-2] if len(data) > 1 else current_price
                change = current_price - prev_price
                change_pct = (change / prev_price) * 100
                
                market_data[symbol] = {
                    'current_price': current_price,
                    'change': change,
                    'change_percent': change_pct
                }
        
        return market_data
    
    def validate_symbol(self, symbol):
        """
        Validate if a stock symbol exists and has data.
        
        Args:
            symbol (str): Stock symbol to validate
            
        Returns:
            bool: True if symbol is valid
        """
        try:
            data = self.get_stock_data(symbol, period="5d")
            return data is not None and not data.empty
        except:
            return False