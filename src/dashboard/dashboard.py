"""
🚀 Advanced Stock Prediction Dashboard
Beautiful, Interactive Streamlit Dashboard for Stock Market Intelligence

Features:
- Multi-tab interface with modern financial aesthetics
- Real-time prediction data visualization
- Interactive Plotly charts with technical analysis
- AI-powered insights integration
- Comprehensive backtesting and portfolio analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import os
import glob
import json
import warnings
import sys
from pathlib import Path
warnings.filterwarnings('ignore')

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src" / "predictors"))

# Page configuration
st.set_page_config(
    page_title="Advanced Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
def load_custom_css():
    st.markdown("""
    <style>
    /* Import modern fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .main {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #0c1427 0%, #12213a 100%);
    }
    
    /* Header styles */
    .main-header {
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 50%, #06b6d4 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.9;
        margin: 0;
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.7;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Status badges */
    .status-bullish {
        background: linear-gradient(45deg, #10b981, #34d399);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    
    .status-bearish {
        background: linear-gradient(45deg, #ef4444, #f87171);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    
    .status-neutral {
        background: linear-gradient(45deg, #6b7280, #9ca3af);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    
    /* Tables */
    .dataframe {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
    }
    
    /* Tabs */
    .stTabs > div > div > div > div {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px 10px 0 0;
    }
    
    /* Success/Error messages */
    .stAlert > div {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 10px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}
    
    </style>
    """, unsafe_allow_html=True)

# Data loading functions
@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_latest_predictions():
    """Load the most recent prediction data"""
    try:
        predictions_dir = "./outputs/predictions"
        if not os.path.exists(predictions_dir):
            return None
            
        # Find the most recent predictions file
        prediction_files = glob.glob(os.path.join(predictions_dir, "all_predictions_*.csv"))
        if not prediction_files:
            return None
            
        latest_file = max(prediction_files, key=os.path.getctime)
        df = pd.read_csv(latest_file)
        return df
    except Exception as e:
        st.error(f"Error loading predictions: {e}")
        return None

@st.cache_data(ttl=300)
def load_market_conditions():
    """Load the most recent market conditions data"""
    try:
        market_dir = "./outputs/market_conditions"
        if not os.path.exists(market_dir):
            return None
            
        market_files = glob.glob(os.path.join(market_dir, "market_conditions_*.csv"))
        if not market_files:
            return None
            
        latest_file = max(market_files, key=os.path.getctime)
        df = pd.read_csv(latest_file)
        return df
    except Exception as e:
        st.error(f"Error loading market conditions: {e}")
        return None

@st.cache_data(ttl=300)
def load_backtest_results():
    """Load the most recent backtest results"""
    try:
        backtest_dir = "./outputs/backtests"
        if not os.path.exists(backtest_dir):
            return None, None
            
        results_files = glob.glob(os.path.join(backtest_dir, "backtest_results_*.csv"))
        summary_files = glob.glob(os.path.join(backtest_dir, "backtest_summary_*.csv"))
        
        if not results_files or not summary_files:
            return None, None
            
        latest_results = max(results_files, key=os.path.getctime)
        latest_summary = max(summary_files, key=os.path.getctime)
        
        results_df = pd.read_csv(latest_results)
        summary_df = pd.read_csv(latest_summary)
        
        return results_df, summary_df
    except Exception as e:
        st.error(f"Error loading backtest data: {e}")
        return None, None

@st.cache_data(ttl=60)  # Cache for 1 minute for real-time data
def get_stock_data(symbol, period="1y"):
    """Get stock data from Yahoo Finance"""
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period=period)
        info = stock.info
        return hist, info
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {e}")
        return None, None

# Visualization functions
def create_candlestick_chart(data, symbol):
    """Create an interactive candlestick chart with technical indicators"""
    if data is None or data.empty:
        return None
        
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f'{symbol} Price Action', 'Volume', 'RSI')
    )
    
    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price',
            increasing_line_color='#00ff88',
            decreasing_line_color='#ff4444'
        ),
        row=1, col=1
    )
    
    # Moving averages
    if len(data) >= 20:
        data['MA20'] = data['Close'].rolling(window=20).mean()
        data['MA50'] = data['Close'].rolling(window=50).mean()
        
        fig.add_trace(
            go.Scatter(x=data.index, y=data['MA20'], name='MA20', 
                      line=dict(color='orange', width=2)),
            row=1, col=1
        )
        
        if len(data) >= 50:
            fig.add_trace(
                go.Scatter(x=data.index, y=data['MA50'], name='MA50', 
                          line=dict(color='purple', width=2)),
                row=1, col=1
            )
    
    # Volume
    colors = ['red' if close < open else 'green' for close, open in zip(data['Close'], data['Open'])]
    fig.add_trace(
        go.Bar(x=data.index, y=data['Volume'], name='Volume', 
               marker_color=colors, opacity=0.7),
        row=2, col=1
    )
    
    # RSI calculation and plot
    if len(data) >= 14:
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        fig.add_trace(
            go.Scatter(x=data.index, y=rsi, name='RSI', 
                      line=dict(color='yellow', width=2)),
            row=3, col=1
        )
        
        # RSI levels
        fig.add_hline(y=70, line_dash="dash", line_color="red", 
                     annotation_text="Overbought", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", 
                     annotation_text="Oversold", row=3, col=1)
    
    # Update layout
    fig.update_layout(
        title=f'{symbol} Technical Analysis',
        template='plotly_dark',
        height=800,
        showlegend=True,
        xaxis_rangeslider_visible=False
    )
    
    return fig

def create_correlation_heatmap(predictions_df):
    """Create correlation heatmap for predictions"""
    if predictions_df is None or predictions_df.empty:
        return None
        
    # Select numeric columns for correlation
    numeric_cols = ['Expected_Return_%', 'ML_Probability', 'Volatility_%', 
                   'Sharpe_Ratio', 'Total_Score', 'Change_1D_%', 'Change_5D_%']
    
    available_cols = [col for col in numeric_cols if col in predictions_df.columns]
    
    if len(available_cols) < 2:
        return None
        
    corr_data = predictions_df[available_cols].corr()
    
    fig = px.imshow(
        corr_data,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Prediction Metrics Correlation Matrix"
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=600
    )
    
    return fig

def create_performance_gauge(value, title, min_val=-1, max_val=1):
    """Create a performance gauge chart"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        title = {'text': title},
        domain = {'x': [0, 1], 'y': [0, 1]},
        gauge = {
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "lightgreen" if value > 0 else "red"},
            'steps': [
                {'range': [min_val, 0], 'color': "lightgray"},
                {'range': [0, max_val], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 0
            }
        }
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=300,
        font={'color': "white", 'family': "Arial"}
    )
    
    return fig

# Main application
def main():
    # Load custom CSS
    load_custom_css()
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🚀 Advanced Stock Prediction Dashboard</h1>
        <p>AI-Powered Financial Intelligence & Technical Analysis Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Dashboard Controls")
        
        # Theme selector
        theme = st.selectbox("🎨 Theme", ["Dark", "Light"], index=0)
        
        # Refresh data button
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        # Data status
        st.header("📊 Data Status")
        predictions = load_latest_predictions()
        market_conditions = load_market_conditions()
        
        if predictions is not None:
            st.success(f"✅ Predictions: {len(predictions)} stocks")
            st.info(f"🕐 Last updated: {datetime.now().strftime('%H:%M')}")
        else:
            st.error("❌ No prediction data available")
            
        if market_conditions is not None:
            st.success("✅ Market conditions loaded")
        else:
            st.warning("⚠️ No market conditions data")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📊 Overview", "🔍 Stock Analysis", "📈 Technical Indicators", 
        "🧠 Gemini Insights", "⏮️ Backtesting", "💼 Portfolio", "⚙️ Settings"
    ])
    
    with tab1:
        st.header("📊 Market Overview")
        render_overview_tab(predictions, market_conditions)
    
    with tab2:
        st.header("🔍 Individual Stock Analysis")
        render_stock_analysis_tab(predictions)
    
    with tab3:
        st.header("📈 Technical Indicators")
        render_technical_indicators_tab(predictions)
    
    with tab4:
        st.header("🧠 Gemini AI Insights")
        render_gemini_insights_tab(predictions)
    
    with tab5:
        st.header("⏮️ Backtesting Results")
        render_backtesting_tab()
    
    with tab6:
        st.header("💼 Portfolio Analysis")
        render_portfolio_tab(predictions)
    
    with tab7:
        st.header("⚙️ Settings & Configuration")
        render_settings_tab()

def render_overview_tab(predictions, market_conditions):
    """Render the overview tab with market summary"""
    if predictions is None:
        st.warning("⚠️ No prediction data available. Please run the prediction system first.")
        return
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_stocks = len(predictions)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #3b82f6;">{total_stocks}</div>
            <div class="metric-label">Total Stocks Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        bullish_stocks = len(predictions[predictions['Expected_Return_%'] > 0])
        bullish_pct = (bullish_stocks / total_stocks) * 100 if total_stocks > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #10b981;">{bullish_stocks}</div>
            <div class="metric-label">Bullish Predictions ({bullish_pct:.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_return = predictions['Expected_Return_%'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {'#10b981' if avg_return > 0 else '#ef4444'};">{avg_return:.2f}%</div>
            <div class="metric-label">Average Expected Return</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        high_confidence = len(predictions[predictions['ML_Probability'] > 0.7])
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #f59e0b;">{high_confidence}</div>
            <div class="metric-label">High Confidence Picks</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Top predictions
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Top Bullish Predictions")
        top_bullish = predictions[predictions['Expected_Return_%'] > 0].nlargest(10, 'Expected_Return_%')
        
        if not top_bullish.empty:
            for idx, row in top_bullish.iterrows():
                status_class = "status-bullish"
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; 
                           padding: 0.8rem; margin: 0.3rem 0; background: rgba(16, 185, 129, 0.1); 
                           border-radius: 8px; border-left: 4px solid #10b981;">
                    <div>
                        <strong>{row['Symbol']}</strong>
                        <span class="{status_class}">+{row['Expected_Return_%']:.2f}%</span>
                    </div>
                    <div style="text-align: right;">
                        <small>ML: {row['ML_Probability']:.2f}</small><br>
                        <small>${row['Current_Price']:.2f}</small>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No bullish predictions available")
    
    with col2:
        st.subheader("⚠️ Risk Warnings")
        high_volatility = predictions[predictions['Volatility_%'] > 5].nlargest(10, 'Volatility_%')
        
        if not high_volatility.empty:
            for idx, row in high_volatility.iterrows():
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; 
                           padding: 0.8rem; margin: 0.3rem 0; background: rgba(239, 68, 68, 0.1); 
                           border-radius: 8px; border-left: 4px solid #ef4444;">
                    <div>
                        <strong>{row['Symbol']}</strong>
                        <span class="status-bearish">Vol: {row['Volatility_%']:.1f}%</span>
                    </div>
                    <div style="text-align: right;">
                        <small>Return: {row['Expected_Return_%']:.2f}%</small><br>
                        <small>${row['Current_Price']:.2f}</small>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No high volatility stocks identified")

def render_stock_analysis_tab(predictions):
    """Render individual stock analysis tab"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    # Stock selector
    symbols = sorted(predictions['Symbol'].unique())
    selected_symbol = st.selectbox("🔍 Select Stock for Analysis", symbols)
    
    if selected_symbol:
        # Get stock data
        hist_data, info = get_stock_data(selected_symbol, period="1y")
        stock_prediction = predictions[predictions['Symbol'] == selected_symbol].iloc[0]
        
        # Stock info header
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown(f"""
            ### {selected_symbol}
            **Current Price:** ${stock_prediction['Current_Price']:.2f}  
            **Expected Return:** {stock_prediction['Expected_Return_%']:.2f}%  
            **ML Probability:** {stock_prediction['ML_Probability']:.2f}
            """)
        
        with col2:
            # Performance gauge
            gauge_fig = create_performance_gauge(
                stock_prediction['Expected_Return_%'] / 100,
                "Expected Return"
            )
            st.plotly_chart(gauge_fig, use_container_width=True)
        
        with col3:
            # ML Confidence gauge
            ml_gauge_fig = create_performance_gauge(
                stock_prediction['ML_Probability'],
                "ML Confidence",
                min_val=0, max_val=1
            )
            st.plotly_chart(ml_gauge_fig, use_container_width=True)
        
        # Candlestick chart
        if hist_data is not None:
            chart_fig = create_candlestick_chart(hist_data, selected_symbol)
            if chart_fig:
                st.plotly_chart(chart_fig, use_container_width=True)
        else:
            st.error("Unable to load historical data for chart")
        
        # Detailed metrics
        st.subheader("📊 Detailed Metrics")
        
        metrics_col1, metrics_col2 = st.columns(2)
        
        with metrics_col1:
            st.markdown(f"""
            **📈 Performance Metrics:**
            - Expected Return: {stock_prediction['Expected_Return_%']:.2f}%
            - 1-Day Change: {stock_prediction['Change_1D_%']:.2f}%
            - 5-Day Change: {stock_prediction['Change_5D_%']:.2f}%
            - Total Score: {stock_prediction['Total_Score']:.3f}
            """)
        
        with metrics_col2:
            st.markdown(f"""
            **⚖️ Risk Metrics:**
            - Volatility: {stock_prediction['Volatility_%']:.2f}%
            - Sharpe Ratio: {stock_prediction['Sharpe_Ratio']:.3f}
            - Volume: {stock_prediction['Volume']:,.0f}
            - ML Probability: {stock_prediction['ML_Probability']:.3f}
            """)

def render_technical_indicators_tab(predictions):
    """Render technical indicators analysis tab"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.subheader("🔗 Correlation Analysis")
    
    # Correlation heatmap
    corr_fig = create_correlation_heatmap(predictions)
    if corr_fig:
        st.plotly_chart(corr_fig, use_container_width=True)
    
    # Distribution analysis
    st.subheader("📊 Distribution Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Expected return distribution
        fig_return = px.histogram(
            predictions, 
            x='Expected_Return_%', 
            nbins=30,
            title="Expected Return Distribution",
            template='plotly_dark',
            color_discrete_sequence=['#3b82f6']
        )
        st.plotly_chart(fig_return, use_container_width=True)
    
    with col2:
        # ML Probability distribution
        fig_ml = px.histogram(
            predictions, 
            x='ML_Probability', 
            nbins=30,
            title="ML Probability Distribution",
            template='plotly_dark',
            color_discrete_sequence=['#10b981']
        )
        st.plotly_chart(fig_ml, use_container_width=True)
    
    # Scatter plots
    st.subheader("🎯 Performance Relationships")
    
    # Risk-Return scatter
    fig_scatter = px.scatter(
        predictions,
        x='Volatility_%',
        y='Expected_Return_%',
        size='ML_Probability',
        color='Total_Score',
        hover_data=['Symbol'],
        title="Risk vs Return Analysis",
        template='plotly_dark',
        color_continuous_scale='Viridis'
    )
    
    fig_scatter.update_layout(height=600)
    st.plotly_chart(fig_scatter, use_container_width=True)

def render_gemini_insights_tab(predictions):
    """Render Gemini AI insights tab"""
    st.info("🧠 AI Pattern Recognition & Market Context Analysis")
    
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    # Placeholder for Gemini insights
    st.markdown("""
    ### 🔮 AI-Powered Market Insights
    
    This section will display insights from the Gemini AI pattern recognition system:
    
    - **Pattern Recognition**: Complex technical patterns identified by AI
    - **Market Context**: Macro-economic sentiment analysis  
    - **Risk Factors**: AI-identified risk considerations
    - **Trading Signals**: Contextual trading recommendations
    
    *Note: Gemini insights are generated during the prediction process and stored in the analysis results.*
    """)
    
    # Top AI-scored predictions
    st.subheader("🎯 AI-Recommended Stocks")
    
    # Sort by ML probability as a proxy for AI confidence
    top_ai_picks = predictions.nlargest(10, 'ML_Probability')
    
    for idx, row in top_ai_picks.iterrows():
        confidence_color = "#10b981" if row['ML_Probability'] > 0.7 else "#f59e0b" if row['ML_Probability'] > 0.5 else "#ef4444"
        
        st.markdown(f"""
        <div style="padding: 1rem; margin: 0.5rem 0; background: rgba(255,255,255,0.05); 
                   border-radius: 10px; border-left: 4px solid {confidence_color};">
            <div style="display: flex; justify-content: space-between;">
                <div>
                    <h4 style="margin: 0; color: {confidence_color};">{row['Symbol']}</h4>
                    <p style="margin: 0.2rem 0;">Expected Return: <strong>{row['Expected_Return_%']:.2f}%</strong></p>
                    <p style="margin: 0.2rem 0;">AI Confidence: <strong>{row['ML_Probability']:.2f}</strong></p>
                </div>
                <div style="text-align: right;">
                    <p style="margin: 0.2rem 0;">Price: <strong>${row['Current_Price']:.2f}</strong></p>
                    <p style="margin: 0.2rem 0;">Volatility: <strong>{row['Volatility_%']:.1f}%</strong></p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def render_backtesting_tab():
    """Render backtesting results tab"""
    results_df, summary_df = load_backtest_results()
    
    if results_df is None or summary_df is None:
        st.warning("⚠️ No backtesting data available. Please run the backtesting system first.")
        return
    
    st.subheader("📈 Backtesting Performance Summary")
    
    # Performance metrics
    if not summary_df.empty:
        col1, col2, col3, col4 = st.columns(4)
        
        # Calculate key metrics from summary
        avg_return = summary_df['Total_Return'].mean() if 'Total_Return' in summary_df.columns else 0
        win_rate = (summary_df['Total_Return'] > 0).mean() * 100 if 'Total_Return' in summary_df.columns else 0
        max_return = summary_df['Total_Return'].max() if 'Total_Return' in summary_df.columns else 0
        min_return = summary_df['Total_Return'].min() if 'Total_Return' in summary_df.columns else 0
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: {'#10b981' if avg_return > 0 else '#ef4444'};">{avg_return:.2f}%</div>
                <div class="metric-label">Average Return</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #3b82f6;">{win_rate:.1f}%</div>
                <div class="metric-label">Win Rate</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #10b981;">{max_return:.2f}%</div>
                <div class="metric-label">Best Return</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #ef4444;">{min_return:.2f}%</div>
                <div class="metric-label">Worst Return</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Backtest results table
    st.subheader("📊 Detailed Backtest Results")
    if not results_df.empty:
        st.dataframe(results_df.head(20), use_container_width=True)
    
    # Performance visualization
    if 'Total_Return' in summary_df.columns:
        st.subheader("📈 Return Distribution")
        
        fig_backtest = px.histogram(
            summary_df,
            x='Total_Return',
            nbins=30,
            title="Backtest Return Distribution",
            template='plotly_dark',
            color_discrete_sequence=['#3b82f6']
        )
        
        fig_backtest.add_vline(x=0, line_dash="dash", line_color="white", 
                              annotation_text="Break-even")
        
        st.plotly_chart(fig_backtest, use_container_width=True)

def render_portfolio_tab(predictions):
    """Render portfolio analysis tab"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.subheader("💼 Portfolio Construction")
    
    # Portfolio parameters
    col1, col2 = st.columns(2)
    
    with col1:
        portfolio_size = st.slider("Portfolio Size", min_value=5, max_value=50, value=10)
        max_risk = st.slider("Maximum Risk (Volatility %)", min_value=1.0, max_value=20.0, value=10.0)
    
    with col2:
        min_return = st.slider("Minimum Expected Return %", min_value=-5.0, max_value=15.0, value=0.0)
        min_confidence = st.slider("Minimum ML Confidence", min_value=0.0, max_value=1.0, value=0.5)
    
    # Filter stocks based on criteria
    filtered_stocks = predictions[
        (predictions['Expected_Return_%'] >= min_return) &
        (predictions['Volatility_%'] <= max_risk) &
        (predictions['ML_Probability'] >= min_confidence)
    ]
    
    if len(filtered_stocks) == 0:
        st.warning("No stocks meet the selected criteria. Please adjust the filters.")
        return
    
    # Select top stocks for portfolio
    portfolio_stocks = filtered_stocks.nlargest(portfolio_size, 'Total_Score')
    
    st.subheader("🎯 Recommended Portfolio")
    
    # Portfolio summary
    total_expected_return = portfolio_stocks['Expected_Return_%'].mean()
    total_risk = np.sqrt((portfolio_stocks['Volatility_%'] ** 2).mean())  # Portfolio risk approximation
    avg_confidence = portfolio_stocks['ML_Probability'].mean()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {'#10b981' if total_expected_return > 0 else '#ef4444'};">{total_expected_return:.2f}%</div>
            <div class="metric-label">Portfolio Expected Return</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #f59e0b;">{total_risk:.2f}%</div>
            <div class="metric-label">Portfolio Risk</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #3b82f6;">{avg_confidence:.2f}</div>
            <div class="metric-label">Average Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Portfolio composition
    st.subheader("📊 Portfolio Composition")
    
    # Equal weight assumption for simplicity
    portfolio_weight = 100 / len(portfolio_stocks)
    
    for idx, row in portfolio_stocks.iterrows():
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        
        with col1:
            st.write(f"**{row['Symbol']}**")
        with col2:
            st.write(f"Weight: {portfolio_weight:.1f}%")
        with col3:
            st.write(f"Return: {row['Expected_Return_%']:.2f}%")
        with col4:
            st.write(f"Risk: {row['Volatility_%']:.1f}%")
    
    # Portfolio visualization
    fig_portfolio = px.pie(
        values=[portfolio_weight] * len(portfolio_stocks),
        names=portfolio_stocks['Symbol'],
        title="Portfolio Allocation",
        template='plotly_dark'
    )
    
    st.plotly_chart(fig_portfolio, use_container_width=True)

def render_settings_tab():
    """Render settings and configuration tab"""
    st.subheader("⚙️ Dashboard Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔧 System Settings
        
        **Data Refresh:** 
        - Predictions: Every 5 minutes
        - Market data: Every 1 minute
        - Backtest results: On demand
        
        **Display Options:**
        - Theme: Dark/Light mode
        - Currency: USD
        - Time zone: Local
        """)
    
    with col2:
        st.markdown("""
        ### 📁 Data Sources
        
        **Prediction Engine:**
        - ML Models: Random Forest, XGBoost, Neural Networks
        - Technical Indicators: 35+ indicators
        - AI Analysis: Gemini 2.5 Flash
        
        **Market Data:**
        - Price data: Yahoo Finance
        - Volume data: Real-time
        - News sentiment: Integrated AI analysis
        """)
    
    st.markdown("---")
    
    # System status
    st.subheader("🔍 System Status")
    
    # Check file availability
    predictions_available = load_latest_predictions() is not None
    market_available = load_market_conditions() is not None
    backtest_available = load_backtest_results()[0] is not None
    
    status_col1, status_col2, status_col3 = st.columns(3)
    
    with status_col1:
        status_icon = "✅" if predictions_available else "❌"
        st.markdown(f"{status_icon} **Predictions Data:** {'Available' if predictions_available else 'Missing'}")
    
    with status_col2:
        status_icon = "✅" if market_available else "❌"
        st.markdown(f"{status_icon} **Market Conditions:** {'Available' if market_available else 'Missing'}")
    
    with status_col3:
        status_icon = "✅" if backtest_available else "❌"
        st.markdown(f"{status_icon} **Backtest Results:** {'Available' if backtest_available else 'Missing'}")
    
    # Export functionality
    st.markdown("---")
    st.subheader("📤 Export Data")
    
    if st.button("📊 Export Current Dashboard Data", use_container_width=True):
        # This would implement data export functionality
        st.success("Export functionality would be implemented here")

if __name__ == "__main__":
    main()