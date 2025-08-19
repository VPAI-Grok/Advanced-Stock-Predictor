"""
Professional Stock Analysis Dashboard
Institutional-grade interface showing real quantitative analysis data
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
import scipy.stats as stats
warnings.filterwarnings('ignore')

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Page configuration
st.set_page_config(
    page_title="Professional Stock Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
def load_professional_css():
    st.markdown("""
    <style>
    /* Professional institutional theme */
    .main {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background: #0e1117;
    }
    
    /* Professional header */
    .dashboard-header {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
        border: 1px solid #374151;
    }
    
    .dashboard-header h1 {
        font-size: 2rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: #f8fafc;
    }
    
    .dashboard-header p {
        font-size: 1rem;
        opacity: 0.9;
        margin: 0;
        color: #cbd5e1;
    }
    
    /* Professional metric cards */
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        text-align: center;
        transition: border-color 0.2s ease;
    }
    
    .metric-card:hover {
        border-color: #6366f1;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
        color: #f8fafc;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
    }
    
    /* Stock cards */
    .stock-card {
        background: #1a1f2e;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.2s ease;
    }
    
    .stock-card:hover {
        border-color: #6366f1;
        transform: translateY(-1px);
    }
    
    .stock-symbol {
        font-size: 1.1rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.3rem;
    }
    
    .stock-return {
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    
    .stock-meta {
        font-size: 0.8rem;
        color: #94a3b8;
    }
    
    /* Professional buttons */
    .stButton > button {
        background: #6366f1;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background 0.2s ease;
    }
    
    .stButton > button:hover {
        background: #4f46e5;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: #111827;
        border-right: 1px solid #374151;
    }
    
    /* Tables */
    .dataframe {
        background: #1a1f2e;
        border: 1px solid #374151;
        border-radius: 6px;
    }
    
    /* Remove Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Professional tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: #1a1f2e;
        border: 1px solid #374151;
        border-radius: 6px 6px 0 0;
        color: #94a3b8;
    }
    
    .stTabs [aria-selected="true"] {
        background: #6366f1;
        color: white;
    }
    
    </style>
    """, unsafe_allow_html=True)

# Data loading functions with real data validation
@st.cache_data(ttl=300)
def load_latest_predictions():
    """Load the most recent prediction data"""
    try:
        predictions_dir = "./outputs/predictions"
        if not os.path.exists(predictions_dir):
            return None
            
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
        market_files = glob.glob("./market_conditions_*.csv")
        if not market_files:
            return None
            
        latest_file = max(market_files, key=os.path.getctime)
        df = pd.read_csv(latest_file)
        return df
    except Exception as e:
        return None

@st.cache_data(ttl=300)
def load_kelly_data():
    """Load Kelly Criterion position sizing data"""
    try:
        kelly_dir = "./outputs/kelly"
        if not os.path.exists(kelly_dir):
            return None
            
        kelly_files = glob.glob(os.path.join(kelly_dir, "kelly_positions_*.csv"))
        if not kelly_files:
            return None
            
        latest_file = max(kelly_files, key=os.path.getctime)
        df = pd.read_csv(latest_file)
        return df
    except Exception as e:
        return None

@st.cache_data(ttl=300)
def load_validation_results():
    """Load model validation results"""
    try:
        validation_dir = "./outputs/validation"
        if not os.path.exists(validation_dir):
            return None
            
        validation_files = glob.glob(os.path.join(validation_dir, "validation_results_*.csv"))
        if not validation_files:
            return None
            
        latest_file = max(validation_files, key=os.path.getctime)
        df = pd.read_csv(latest_file)
        return df
    except Exception as e:
        return None

@st.cache_data(ttl=300)
def load_integrated_analysis():
    """Load integrated analysis JSON with AI insights"""
    try:
        results_dir = "./outputs/results"
        if not os.path.exists(results_dir):
            return None
            
        json_files = glob.glob(os.path.join(results_dir, "integrated_analysis_*.json"))
        if not json_files:
            return None
            
        latest_file = max(json_files, key=os.path.getctime)
        with open(latest_file, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return None

@st.cache_data(ttl=60)
def get_stock_data(symbol, period="1y"):
    """Get stock data from Yahoo Finance with real-time price"""
    try:
        stock = yf.Ticker(symbol)
        
        # Get current real-time data
        current_data = stock.history(period="1d", interval="1m")
        if not current_data.empty:
            current_price = current_data['Close'].iloc[-1]
        else:
            # Fallback to daily data
            current_data = stock.history(period="2d")
            current_price = current_data['Close'].iloc[-1] if not current_data.empty else None
        
        # Get historical data
        hist = stock.history(period=period)
        info = stock.info
        
        # Update info with current price
        if current_price is not None:
            info['currentPrice'] = current_price
            info['regularMarketPrice'] = current_price
        
        return hist, info, current_price
    except Exception as e:
        # Fallback method
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=period)
            current_price = hist['Close'].iloc[-1] if not hist.empty else None
            info = stock.info
            return hist, info, current_price
        except:
            return None, None, None

def create_professional_candlestick(data, symbol):
    """Create professional candlestick chart"""
    if data is None or data.empty:
        return None
        
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{symbol} Price Action', 'Volume')
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price',
            increasing_line_color='#22c55e',
            decreasing_line_color='#ef4444'
        ),
        row=1, col=1
    )
    
    # Moving averages
    if len(data) >= 20:
        data['MA20'] = data['Close'].rolling(window=20).mean()
        fig.add_trace(
            go.Scatter(x=data.index, y=data['MA20'], name='MA20', 
                      line=dict(color='#f59e0b', width=1.5)),
            row=1, col=1
        )
        
        if len(data) >= 50:
            data['MA50'] = data['Close'].rolling(window=50).mean()
            fig.add_trace(
                go.Scatter(x=data.index, y=data['MA50'], name='MA50', 
                          line=dict(color='#8b5cf6', width=1.5)),
                row=1, col=1
            )
    
    # Volume
    colors = ['#ef4444' if close < open else '#22c55e' for close, open in zip(data['Close'], data['Open'])]
    fig.add_trace(
        go.Bar(x=data.index, y=data['Volume'], name='Volume', 
               marker_color=colors, opacity=0.6),
        row=2, col=1
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=600,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        paper_bgcolor='#0e1117',
        plot_bgcolor='#1a1f2e'
    )
    
    return fig

def create_correlation_heatmap(predictions_df):
    """Create professional correlation heatmap"""
    if predictions_df is None or predictions_df.empty:
        return None
        
    numeric_cols = ['Expected_Return_%', 'ML_Probability', 'Volatility_%', 
                   'Sharpe_Ratio', 'Total_Score']
    
    available_cols = [col for col in numeric_cols if col in predictions_df.columns]
    
    if len(available_cols) < 2:
        return None
        
    corr_data = predictions_df[available_cols].corr()
    
    fig = px.imshow(
        corr_data,
        text_auto='.2f',
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Prediction Metrics Correlation Matrix"
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=500,
        paper_bgcolor='#0e1117',
        plot_bgcolor='#1a1f2e'
    )
    
    return fig

def generate_ai_explanation(stock_data, integrated_data=None):
    """Generate comprehensive AI explanation using real data"""
    symbol = stock_data['Symbol']
    expected_return = stock_data['Expected_Return_%']
    ml_prob = stock_data['ML_Probability']
    volatility = stock_data['Volatility_%']
    current_price = stock_data['Current_Price']
    
    # Check for AI insights from integrated analysis
    ai_insight = ""
    if integrated_data and 'stocks' in integrated_data:
        for stock_info in integrated_data['stocks']:
            if stock_info.get('symbol') == symbol:
                ai_insight = stock_info.get('ai_analysis', '')
                break
    
    if ai_insight:
        return f"""
        **{symbol} - AI-Powered Analysis**
        
        **Current Analysis:** {ai_insight}
        
        **Quantitative Metrics:**
        - Expected Return: {expected_return:+.2f}%
        - ML Confidence: {ml_prob:.1%}
        - Volatility: {volatility:.1f}%
        - Current Price: ${current_price:.2f}
        
        **Risk Assessment:** {'High' if volatility > 10 else 'Medium' if volatility > 5 else 'Low'} volatility stock with {'strong' if ml_prob > 0.7 else 'moderate' if ml_prob > 0.5 else 'weak'} prediction confidence.
        """
    else:
        # Fallback analysis based on quantitative data
        sentiment = "bullish" if expected_return > 0 else "bearish"
        confidence = "high" if ml_prob > 0.7 else "moderate" if ml_prob > 0.5 else "low"
        
        return f"""
        **{symbol} - Quantitative Analysis**
        
        Our ML ensemble shows a **{sentiment}** outlook with **{confidence} confidence** ({ml_prob:.1%}).
        
        **Key Metrics:**
        - Expected Return: {expected_return:+.2f}%
        - Volatility: {volatility:.1f}%
        - Current Price: ${current_price:.2f}
        
        **Technical Assessment:** The model projects {expected_return:+.1f}% movement based on 35+ technical indicators, fundamental analysis, and pattern recognition. Risk level is {'high' if volatility > 10 else 'moderate' if volatility > 5 else 'low'} based on historical volatility.
        
        **Investment Consideration:** {'Consider position' if expected_return > 2 else 'Monitor closely' if expected_return > -2 else 'Exercise caution'} given the current risk-return profile and model confidence level.
        """

def main():
    # Load professional CSS
    load_professional_css()
    
    # Professional header
    st.markdown("""
    <div class="dashboard-header">
        <h1>Professional Stock Analysis Dashboard</h1>
        <p>Institutional-Grade Quantitative Analysis & AI-Powered Insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with data status
    with st.sidebar:
        st.header("📊 System Status")
        
        # Load data and show status
        predictions = load_latest_predictions()
        market_conditions = load_market_conditions()
        kelly_data = load_kelly_data()
        validation_data = load_validation_results()
        integrated_data = load_integrated_analysis()
        
        if predictions is not None:
            st.success(f"✅ Analysis: {len(predictions)} stocks")
        else:
            st.error("❌ No prediction data")
            
        if market_conditions is not None:
            st.success("✅ Market conditions loaded")
        else:
            st.info("ℹ️ Market conditions unavailable")
            
        if kelly_data is not None:
            st.success("✅ Position sizing available")
        else:
            st.info("ℹ️ Position sizing unavailable")
            
        if validation_data is not None:
            st.success("✅ Model validation loaded")
        else:
            st.info("ℹ️ Validation data unavailable")
        
        # Refresh button
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    
    # Main content - 7 professional tabs with real data only
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📊 Market Overview", "💼 Portfolio Builder", "🔍 Stock Analysis", "📏 Position Sizing", 
        "📈 Technical Analysis", "🤖 AI Insights", "✅ Model Performance"
    ])
    
    with tab1:
        render_market_overview(predictions, market_conditions)
    
    with tab2:
        render_portfolio_builder(predictions)
    
    with tab3:
        render_stock_analysis(predictions)
    
    with tab4:
        render_position_sizing(predictions, kelly_data)
    
    with tab5:
        render_technical_analysis(predictions)
    
    with tab6:
        render_ai_insights(predictions, integrated_data)
    
    with tab7:
        render_model_performance(validation_data)

def render_market_overview(predictions, market_conditions):
    """Render market overview with real data"""
    if predictions is None:
        st.warning("⚠️ No prediction data available. Please run the analysis first.")
        return
    
    st.header("Market Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_stocks = len(predictions)
    bullish_stocks = len(predictions[predictions['Expected_Return_%'] > 0])
    avg_return = predictions['Expected_Return_%'].mean()
    high_confidence = len(predictions[predictions['ML_Probability'] > 0.7])
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_stocks}</div>
            <div class="metric-label">Stocks Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #22c55e;">{bullish_stocks}</div>
            <div class="metric-label">Bullish Signals</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        color = "#22c55e" if avg_return > 0 else "#ef4444"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {color};">{avg_return:.2f}%</div>
            <div class="metric-label">Avg Expected Return</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #f59e0b;">{high_confidence}</div>
            <div class="metric-label">High Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Top performers
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Top Bullish Picks")
        top_bullish = predictions[predictions['Expected_Return_%'] > 0].nlargest(20, 'Expected_Return_%')
        
        # Show all bullish stocks with pagination
        show_all_bullish = st.checkbox("Show All Bullish Stocks", key="bullish_all")
        display_bullish = top_bullish if not show_all_bullish else predictions[predictions['Expected_Return_%'] > 0].sort_values('Expected_Return_%', ascending=False)
        
        for _, row in display_bullish.iterrows():
            st.markdown(f"""
            <div class="stock-card">
                <div class="stock-symbol">{row['Symbol']}</div>
                <div class="stock-return" style="color: #22c55e;">+{row['Expected_Return_%']:.2f}%</div>
                <div class="stock-meta">Confidence: {row['ML_Probability']:.2f} | Price: ${row['Current_Price']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("⚠️ High Volatility Stocks")
        high_vol = predictions.nlargest(20, 'Volatility_%')
        
        # Show all high volatility stocks with pagination
        show_all_vol = st.checkbox("Show All High Vol Stocks", key="vol_all")
        display_vol = high_vol if not show_all_vol else predictions.sort_values('Volatility_%', ascending=False)
        
        for _, row in display_vol.iterrows():
            st.markdown(f"""
            <div class="stock-card">
                <div class="stock-symbol">{row['Symbol']}</div>
                <div class="stock-return" style="color: #f59e0b;">Vol: {row['Volatility_%']:.1f}%</div>
                <div class="stock-meta">Return: {row['Expected_Return_%']:.2f}% | Price: ${row['Current_Price']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

def render_stock_analysis(predictions):
    """Render individual stock analysis"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.header("Individual Stock Analysis")
    
    # Stock selector
    symbols = sorted(predictions['Symbol'].unique())
    selected_symbol = st.selectbox("Select Stock for Analysis", symbols)
    
    if selected_symbol:
        stock_data = predictions[predictions['Symbol'] == selected_symbol].iloc[0]
        hist_data, info, current_price = get_stock_data(selected_symbol, period="1y")
        
        # Use real-time price if available, otherwise use prediction data
        display_price = current_price if current_price is not None else stock_data['Current_Price']
        
        # Stock metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            **{selected_symbol}**  
            Current Price: ${display_price:.2f} {'🔴 LIVE' if current_price is not None else '⚪ CACHED'}  
            Expected Return: {stock_data['Expected_Return_%']:.2f}%  
            ML Probability: {stock_data['ML_Probability']:.2f}
            """)
        
        with col2:
            st.markdown(f"""
            **Risk Metrics**  
            Volatility: {stock_data['Volatility_%']:.2f}%  
            Sharpe Ratio: {stock_data['Sharpe_Ratio']:.3f}  
            Volume: {stock_data['Volume']:,.0f}
            """)
        
        with col3:
            st.markdown(f"""
            **Performance**  
            1-Day Change: {stock_data['Change_1D_%']:.2f}%  
            5-Day Change: {stock_data['Change_5D_%']:.2f}%  
            Total Score: {stock_data['Total_Score']:.3f}
            """)
        
        # Professional candlestick chart
        if hist_data is not None:
            chart_fig = create_professional_candlestick(hist_data, selected_symbol)
            if chart_fig:
                st.plotly_chart(chart_fig, use_container_width=True)

def render_position_sizing(predictions, kelly_data):
    """Render Kelly Criterion position sizing"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.header("Kelly Criterion Position Sizing")
    
    if kelly_data is None:
        st.info("ℹ️ Kelly Criterion data not available. Showing calculated recommendations.")
        # Calculate Kelly positions from predictions
        kelly_data = predictions.copy()
        kelly_data['Kelly_Fraction'] = np.where(
            kelly_data['Expected_Return_%'] > 0,
            (kelly_data['ML_Probability'] * kelly_data['Expected_Return_%'] / 100) / 
            (kelly_data['Volatility_%'] / 100) ** 2,
            0
        )
        kelly_data['Recommended_Position'] = np.minimum(kelly_data['Kelly_Fraction'] * 0.5, 0.15)
    
    # Configuration
    col1, col2, col3 = st.columns(3)
    
    with col1:
        kelly_fraction = st.slider("Kelly Fraction", 0.1, 1.0, 0.5, 0.1)
    with col2:
        max_position = st.slider("Max Position (%)", 5, 25, 15, 1)
    with col3:
        min_confidence = st.slider("Min Confidence", 0.0, 1.0, 0.6, 0.05)
    
    # Filter and display positions
    if 'ML_Probability' in kelly_data.columns:
        filtered_data = kelly_data[kelly_data['ML_Probability'] >= min_confidence]
    else:
        filtered_data = kelly_data
    
    if not filtered_data.empty:
        if 'Kelly_Fraction' in filtered_data.columns:
            position_col = 'Kelly_Fraction'
        elif 'Recommended_Position' in filtered_data.columns:
            position_col = 'Recommended_Position'
        else:
            st.error("No position sizing data available")
            return
            
        # Show ALL positions that meet criteria
        valid_positions = filtered_data[filtered_data[position_col] > 0].copy()
        valid_positions['Adjusted_Position'] = np.minimum(valid_positions[position_col] * kelly_fraction, max_position / 100)
        valid_positions = valid_positions[valid_positions['Adjusted_Position'] > 0.005]  # Show positions > 0.5%
        
        # Sort by position size
        top_positions = valid_positions.nlargest(50, 'Adjusted_Position')
        
        st.subheader(f"🎯 All Recommended Positions ({len(top_positions)} stocks)")
        
        # Option to show all or top positions
        show_all_positions = st.checkbox("Show All Valid Positions", key="show_all_pos")
        display_positions = top_positions if not show_all_positions else valid_positions.sort_values('Adjusted_Position', ascending=False)
        
        for i, (_, row) in enumerate(display_positions.iterrows(), 1):
            position_size = row['Adjusted_Position']
            expected_return = row.get('Expected_Return_%', 0)
            ml_prob = row.get('ML_Probability', 0)
            
            st.markdown(f"""
            <div class="stock-card">
                <div class="stock-symbol">{i}. {row['Symbol']}</div>
                <div class="stock-return" style="color: #6366f1;">Position: {position_size:.1%}</div>
                <div class="stock-meta">Return: {expected_return:+.1f}% | Confidence: {ml_prob:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

def render_technical_analysis(predictions):
    """Render technical analysis with real data"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.header("Technical Analysis")
    
    # Correlation heatmap
    corr_fig = create_correlation_heatmap(predictions)
    if corr_fig:
        st.plotly_chart(corr_fig, use_container_width=True)
    
    # Distribution analysis
    col1, col2 = st.columns(2)
    
    with col1:
        fig_return = px.histogram(
            predictions, 
            x='Expected_Return_%', 
            nbins=30,
            title="Expected Return Distribution",
            template='plotly_dark'
        )
        fig_return.update_layout(paper_bgcolor='#0e1117', plot_bgcolor='#1a1f2e')
        st.plotly_chart(fig_return, use_container_width=True)
    
    with col2:
        fig_prob = px.histogram(
            predictions, 
            x='ML_Probability', 
            nbins=30,
            title="ML Confidence Distribution",
            template='plotly_dark'
        )
        fig_prob.update_layout(paper_bgcolor='#0e1117', plot_bgcolor='#1a1f2e')
        st.plotly_chart(fig_prob, use_container_width=True)
    
    # Risk-return scatter
    fig_scatter = px.scatter(
        predictions,
        x='Volatility_%',
        y='Expected_Return_%',
        size='ML_Probability',
        color='Total_Score',
        hover_data=['Symbol'],
        title="Risk vs Return Analysis",
        template='plotly_dark'
    )
    fig_scatter.update_layout(paper_bgcolor='#0e1117', plot_bgcolor='#1a1f2e')
    st.plotly_chart(fig_scatter, use_container_width=True)

def render_ai_insights(predictions, integrated_data):
    """Render AI insights using real analysis data"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.header("AI-Powered Stock Insights")
    
    # Stock selector
    symbols = sorted(predictions['Symbol'].unique())
    selected_symbol = st.selectbox("Select Stock for AI Analysis", symbols, key="ai_selector")
    
    if selected_symbol:
        stock_data = predictions[predictions['Symbol'] == selected_symbol].iloc[0]
        
        # Generate AI explanation using real data
        explanation = generate_ai_explanation(stock_data, integrated_data)
        
        st.markdown(f"""
        <div style="background: #1a1f2e; padding: 1.5rem; border-radius: 8px; 
                   border: 1px solid #374151; margin: 1rem 0;">
            {explanation}
        </div>
        """, unsafe_allow_html=True)
        
        # Show comparison with top stocks
        st.subheader("Performance Comparison")
        top_stocks = predictions.nlargest(len(predictions), 'Total_Score')
        stock_rank = predictions[predictions['Total_Score'] >= stock_data['Total_Score']].shape[0]
        
        st.info(f"**{selected_symbol}** ranks #{stock_rank} out of {len(predictions)} analyzed stocks")

def render_portfolio_builder(predictions):
    """Render portfolio builder with highest return stocks"""
    if predictions is None:
        st.warning("⚠️ No prediction data available.")
        return
    
    st.header("Portfolio Builder - Highest Return Stocks")
    
    # Portfolio configuration
    col1, col2, col3 = st.columns(3)
    
    with col1:
        portfolio_size = st.slider("Portfolio Size", min_value=5, max_value=50, value=20, key="portfolio_size")
    with col2:
        min_confidence = st.slider("Min ML Confidence", 0.0, 1.0, 0.5, 0.05, key="portfolio_confidence")
    with col3:
        min_return = st.slider("Min Expected Return (%)", -10.0, 20.0, 0.0, 0.5, key="portfolio_return")
    
    # Filter stocks based on criteria
    filtered_stocks = predictions[
        (predictions['Expected_Return_%'] >= min_return) &
        (predictions['ML_Probability'] >= min_confidence)
    ].copy()
    
    if len(filtered_stocks) == 0:
        st.error("❌ No stocks meet the selected criteria. Please adjust the filters.")
        return
    
    # Sort by highest expected return
    portfolio_stocks = filtered_stocks.nlargest(portfolio_size, 'Expected_Return_%')
    
    # Portfolio metrics
    total_expected_return = portfolio_stocks['Expected_Return_%'].mean()
    total_stocks_available = len(filtered_stocks)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(portfolio_stocks)}</div>
            <div class="metric-label">Stocks Selected</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {'#22c55e' if total_expected_return > 0 else '#ef4444'};">{total_expected_return:.2f}%</div>
            <div class="metric-label">Avg Expected Return</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_confidence = portfolio_stocks['ML_Probability'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #6366f1;">{avg_confidence:.2f}</div>
            <div class="metric-label">Avg ML Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_stocks_available}</div>
            <div class="metric-label">Total Available</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Display all portfolio stocks
    st.subheader(f"🎯 Top {len(portfolio_stocks)} Highest Return Stocks")
    
    # Show all stocks in the portfolio
    for i, (_, row) in enumerate(portfolio_stocks.iterrows(), 1):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"""
            <div class="stock-card">
                <div class="stock-symbol">{i}. {row['Symbol']}</div>
                <div class="stock-return" style="color: {'#22c55e' if row['Expected_Return_%'] > 0 else '#ef4444'};">{row['Expected_Return_%']:+.2f}%</div>
                <div class="stock-meta">
                    Confidence: {row['ML_Probability']:.2f} | Vol: {row['Volatility_%']:.1f}% | 
                    Price: ${row['Current_Price']:.2f} | Score: {row['Total_Score']:.3f}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Equal weight for simplicity
            weight = 100 / len(portfolio_stocks)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="font-size: 1.2rem;">{weight:.1f}%</div>
                <div class="metric-label">Weight</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Portfolio summary table
    st.subheader("📊 Complete Portfolio Summary")
    
    # Create summary dataframe
    portfolio_summary = portfolio_stocks[['Symbol', 'Expected_Return_%', 'ML_Probability', 'Volatility_%', 'Current_Price', 'Total_Score']].copy()
    portfolio_summary['Weight_%'] = 100 / len(portfolio_stocks)
    portfolio_summary = portfolio_summary.round(3)
    
    # Display the complete table
    st.dataframe(
        portfolio_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Symbol": "Stock",
            "Expected_Return_%": st.column_config.NumberColumn("Expected Return (%)", format="%.2f"),
            "ML_Probability": st.column_config.NumberColumn("ML Confidence", format="%.3f"),
            "Volatility_%": st.column_config.NumberColumn("Volatility (%)", format="%.2f"),
            "Current_Price": st.column_config.NumberColumn("Price ($)", format="%.2f"),
            "Total_Score": st.column_config.NumberColumn("Score", format="%.3f"),
            "Weight_%": st.column_config.NumberColumn("Weight (%)", format="%.1f")
        }
    )
    
    # Download button for portfolio
    if st.button("📥 Download Portfolio CSV", use_container_width=True):
        csv = portfolio_summary.to_csv(index=False)
        st.download_button(
            label="💾 Download Portfolio Data",
            data=csv,
            file_name=f"highest_return_portfolio_{len(portfolio_stocks)}_stocks.csv",
            mime="text/csv"
        )

def render_model_performance(validation_data):
    """Render model validation results"""
    st.header("Model Performance & Validation")
    
    if validation_data is None:
        st.warning("⚠️ No validation data available.")
        # Show placeholder for when real validation data is available
        st.info("Model validation results will appear here when available.")
        return
    
    # Display validation metrics
    st.subheader("Cross-Validation Results")
    st.dataframe(validation_data.head(20), use_container_width=True)
    
    # Performance metrics if available
    if 'Accuracy' in validation_data.columns:
        col1, col2, col3 = st.columns(3)
        
        avg_accuracy = validation_data['Accuracy'].mean()
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_accuracy:.3f}</div>
                <div class="metric-label">Average Accuracy</div>
            </div>
            """, unsafe_allow_html=True)
        
        if 'Precision' in validation_data.columns:
            avg_precision = validation_data['Precision'].mean()
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_precision:.3f}</div>
                    <div class="metric-label">Average Precision</div>
                </div>
                """, unsafe_allow_html=True)
        
        if 'F1_Score' in validation_data.columns:
            avg_f1 = validation_data['F1_Score'].mean()
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_f1:.3f}</div>
                    <div class="metric-label">Average F1-Score</div>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()