# CAPM_Return.py (percentage formatted version)
import streamlit as st
import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
import datetime
import capm_functions

st.set_page_config(
    page_title="CAPM",
    page_icon="📈",
    layout="wide"
)

st.title("📊 Capital Asset Pricing Model (CAPM) Dashboard")

# -------------------- USER INPUT SECTION --------------------
col1, col2 = st.columns([1, 1])
with col1:
    stocks_list = st.multiselect(
        "Choose up to 4 Stocks",
        ('TSLA', 'AAPL', 'NFLX', 'MSFT', 'MGM', 'AMZN', 'NVDA', 'GOOGL'),
        ['TSLA', 'AAPL', 'AMZN', 'GOOGL']
    )
with col2:
    year = st.number_input("Select Number of Years", 1, 10, value=1)

# Risk-free rate (decimal form, internally used)
rf_annual = st.number_input("Risk-free rate (annual, as decimal)", min_value=0.0, max_value=1.0, value=0.05, step=0.01)

try:
    end = datetime.date.today()
    start = datetime.date(end.year - year, end.month, end.day)
    SP500 = web.DataReader(['sp500'], 'fred', start, end)

    stocks_df = pd.DataFrame()
    for stock in stocks_list:
        data = yf.download(stock, period=f'{year}y')
        stocks_df[f'{stock}'] = data['Close']

    stocks_df.reset_index(inplace=True)
    SP500.reset_index(inplace=True)
    SP500.columns = ['Date', 'sp500']

    stocks_df['Date'] = pd.to_datetime(stocks_df['Date'])
    stocks_df = pd.merge(stocks_df, SP500, on='Date', how='inner')

    # -------------------- DATA DISPLAY --------------------
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### 🧾 Dataframe Head")
        st.dataframe(stocks_df.head(), use_container_width=True)
    with col2:
        st.markdown("### 📉 Dataframe Tail")
        st.dataframe(stocks_df.tail(), use_container_width=True)

    # -------------------- VISUALIZATION SECTION --------------------
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### 📈 Price of All the Stocks")
        st.plotly_chart(capm_functions.interactive_plot(stocks_df), use_container_width=True)
    with col2:
        st.markdown("### ⚖️ Normalized Stock Prices")
        st.plotly_chart(capm_functions.interactive_plot(capm_functions.normalize(stocks_df)), use_container_width=True)

    # -------------------- DAILY RETURN CALCULATION --------------------
    stocks_daily_return = capm_functions.daily_return_decimal(stocks_df)

    # compute betas & alphas
    beta, alpha, r2_map = {}, {}, {}
    for stock in stocks_list:
        if stock in stocks_daily_return.columns:
            b, a, r2 = capm_functions.calculate_beta_excess(stocks_daily_return, stock, rf_annual)
            beta[stock], alpha[stock], r2_map[stock] = b, a, r2

    beta_df = pd.DataFrame({
        'Stock': list(beta.keys()),
        'Beta Value': [round(i, 2) for i in beta.values()],
        'Alpha (%)': [round(alpha[s] * 100, 2) for s in beta.keys()],  # converted to %
        'R_squared': [round(r2_map[s], 3) for s in beta.keys()]
    })

    rm_annual = stocks_daily_return['sp500'].mean() * 252

    return_df = pd.DataFrame()
    return_df['Stock'] = list(beta.keys())
    return_df['Expected Return (CAPM, annual %)'] = [
        round((rf_annual + beta[s] * (rm_annual - rf_annual)) * 100, 2) for s in beta.keys()
    ]

    # -------------------- TABLE DISPLAY --------------------
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown('### ⚙️ Calculated Beta Value (Full Sample)')
        st.dataframe(beta_df.style.format({
            'Alpha (%)': '{:.2f}%',
            'Beta Value': '{:.2f}',
            'R_squared': '{:.3f}'
        }), use_container_width=True)

    with col2:
        st.markdown('### 💹 Expected Return using CAPM (annual)')
        st.dataframe(return_df.style.format({
            'Expected Return (CAPM, annual %)': '{:.2f}%'
        }), use_container_width=True)

    # -------------------- ADDITIONAL RESEARCH VISUALS --------------------
    st.markdown("## 📊 Advanced CAPM Analysis Charts")

    st.markdown("#### 1️⃣ Regression of Excess Returns (Slope = Beta)")
    for stock in stocks_list:
        if stock in stocks_daily_return.columns:
            st.plotly_chart(capm_functions.beta_regression_chart_simple(stocks_daily_return, stock, rf_annual), use_container_width=True)

    st.markdown("#### 2️⃣ Security Market Line (SML)")
    st.plotly_chart(capm_functions.security_market_line_plot(beta_df, return_df, rf_annual, rm_annual), use_container_width=True)

    st.markdown("#### 3️⃣ Risk vs Expected Return")
    st.plotly_chart(capm_functions.risk_return_scatter(stocks_daily_return, return_df), use_container_width=True)

    st.markdown("#### 4️⃣ Cumulative Returns")
    st.plotly_chart(capm_functions.cumulative_return_plot(stocks_df), use_container_width=True)

    st.markdown("#### 5️⃣ Rolling Volatility (30-day window, annualized)")
    st.plotly_chart(capm_functions.rolling_volatility_plot(stocks_daily_return, window=30), use_container_width=True)

    st.markdown("#### 6️⃣ Rolling Beta (30-day rolling regression)")
    for stock in stocks_list:
        if stock in stocks_daily_return.columns:
            st.plotly_chart(capm_functions.rolling_beta_plot(stocks_daily_return, stock, window=30, rf_annual=rf_annual), use_container_width=True)

    st.markdown("#### 7️⃣ Correlation Heatmap of Daily Returns")
    st.plotly_chart(capm_functions.correlation_heatmap(stocks_daily_return), use_container_width=True)

    st.markdown("#### 8️⃣ Performance Metrics (Annualized)")
    perf_df = capm_functions.performance_metrics_table(stocks_daily_return, rf_annual)
    st.dataframe(perf_df.style.format({
        'Annualized Return (%)': '{:.2f}%',
        'Annualized Volatility': '{:.4f}',
        'Sharpe Ratio': '{:.2f}'
    }), use_container_width=True)

    # -------------------- INSIGHTS SECTION --------------------
    st.markdown("## 🧠 Insights and Interpretation")
    st.write("""
    - **Beta**: sensitivity of stock returns to market movements. Beta > 1 means higher market risk.
    - **Alpha (%)**: extra return (in %) unexplained by market risk; positive alpha = outperformance.
    - **R²**: how well stock return movements align with the market.
    - **Expected Return (CAPM)**: theoretical return predicted by CAPM.
    - **Sharpe Ratio**: risk-adjusted performance measure.
    - **Rolling metrics**: show how stock risk and performance evolve over time.
    """)

except Exception as e:
    st.error(f"⚠️ Error: {e}")
