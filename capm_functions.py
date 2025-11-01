# capm_functions.py (percentage formatted)
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def interactive_plot(df):
    fig = px.line()
    for i in df.columns[1:]:
        fig.add_scatter(x=df['Date'], y=df[i], name=i)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20),
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
    return fig

def normalize(df_2):
    df = df_2.copy()
    for i in df.columns[1:]:
        df[i] = df[i] / df[i].iloc[0]
    return df

def daily_return_decimal(df):
    df_ret = df.copy()
    for col in df.columns:
        if col != 'Date':
            df_ret[col] = df[col].pct_change()
    df_ret.fillna(0, inplace=True)
    return df_ret

def calculate_beta_excess(stocks_daily_return, stock, rf_annual=0.05):
    rf_daily = rf_annual / 252.0
    x = stocks_daily_return['sp500'] - rf_daily
    y = stocks_daily_return[stock] - rf_daily
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_clean, y_clean = x[mask], y[mask]
    if len(x_clean) < 2:
        return np.nan, np.nan, np.nan
    b, a = np.polyfit(x_clean, y_clean, 1)
    y_pred = b * x_clean + a
    ss_res, ss_tot = np.sum((y_clean - y_pred)**2), np.sum((y_clean - np.mean(y_clean))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    return b, a, r2

def beta_regression_chart_simple(stocks_daily_return, stock, rf_annual=0.05):
    rf_daily = rf_annual / 252.0
    x = (stocks_daily_return['sp500'] - rf_daily) * 100
    y = (stocks_daily_return[stock] - rf_daily) * 100
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_c, y_c = x[mask], y[mask]
    if len(x_c) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Not enough data for regression", showarrow=False)
        return fig
    b, a = np.polyfit(x_c, y_c, 1)
    y_hat = b * x_c + a
    ss_res, ss_tot = np.sum((y_c - y_hat)**2), np.sum((y_c - np.mean(y_c))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_c, y=y_c, mode='markers', name='Daily Excess Returns', marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=np.linspace(x_c.min(), x_c.max(), 100),
                             y=b*np.linspace(x_c.min(), x_c.max(), 100)+a,
                             mode='lines', name=f'Fit: β={b:.2f}', line=dict(width=2)))
    fig.update_layout(
        title=f"{stock}: Excess Return vs Market Excess Return (in %)",
        xaxis_title="Market Excess Return (%)",
        yaxis_title=f"{stock} Excess Return (%)",
        height=450
    )
    return fig

def security_market_line_plot(beta_df, return_df, rf_annual, rm_annual):
    fig = go.Figure()
    x = beta_df['Beta Value']
    y = (rf_annual + x * (rm_annual - rf_annual)) * 100
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='SML (theoretical)', line=dict(width=2)))
    fig.add_trace(go.Scatter(x=beta_df['Beta Value'], y=return_df['Expected Return (CAPM, annual %)'],
                             mode='markers+text', text=return_df['Stock'],
                             textposition="top center", name='Stocks'))
    fig.update_layout(title="Security Market Line (CAPM)", xaxis_title="Beta", yaxis_title="Expected Return (%)", height=450)
    return fig

def risk_return_scatter(stocks_daily_return, return_df):
    numeric = stocks_daily_return.select_dtypes(include=[np.number]).copy()
    if 'sp500' in numeric.columns:
        numeric = numeric.drop(columns=['sp500'])
    ann_mean = numeric.mean() * 252
    ann_std = numeric.std() * np.sqrt(252)
    to_consider = list(numeric.columns)
    df_r = pd.DataFrame({
        'Stock': to_consider,
        'Annualized Return (%)': [ann_mean[c]*100 for c in to_consider],
        'Annualized Volatility (%)': [ann_std[c]*100 for c in to_consider]
    })
    mapping = dict(zip(return_df['Stock'], return_df['Expected Return (CAPM, annual %)']))
    df_r['Expected Return (CAPM, %)'] = df_r['Stock'].map(mapping)
    fig = px.scatter(df_r, x='Annualized Volatility (%)', y='Annualized Return (%)', text='Stock',
                     size='Annualized Volatility (%)', title='Risk vs Return (in %)')
    fig.update_traces(textposition='top center')
    return fig

def cumulative_return_plot(df_prices):
    df = df_prices.copy()
    cum = (df.set_index('Date').pct_change().fillna(0) + 1).cumprod()
    fig = px.line(cum.reset_index(), x='Date', y=cum.columns, title='Cumulative Returns (Growth of ₹1)')
    return fig

def rolling_volatility_plot(stocks_daily_return, window=30):
    rolling = stocks_daily_return.set_index('Date').rolling(window=window).std() * np.sqrt(252) * 100
    fig = px.line(rolling.reset_index(), x='Date',
                  y=[c for c in rolling.columns if c != 'sp500'],
                  title=f'Rolling Volatility (%) (window={window})')
    return fig

def rolling_beta_plot(stocks_daily_return, stock, window=30, rf_annual=0.05):
    rf_daily = rf_annual / 252.0
    df = stocks_daily_return.set_index('Date')[[stock, 'sp500']].copy()
    betas, dates = [], []
    for i in range(window, len(df)):
        sub = df.iloc[i-window:i]
        x, y = sub['sp500'] - rf_daily, sub[stock] - rf_daily
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() < 2:
            betas.append(np.nan)
        else:
            b, _ = np.polyfit(x[mask], y[mask], 1)
            betas.append(b)
        dates.append(df.index[i])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=betas, mode='lines', name=f'Rolling Beta ({window})'))
    fig.update_layout(title=f'Rolling Beta for {stock}', xaxis_title='Date', yaxis_title='Beta', height=400)
    return fig

def correlation_heatmap(stocks_daily_return):
    corr = stocks_daily_return.drop(columns=['Date']) if 'Date' in stocks_daily_return.columns else stocks_daily_return.copy()
    corr = corr.corr()
    fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap")
    return fig

def performance_metrics_table(stocks_daily_return, rf_annual=0.05):
    df = stocks_daily_return.copy()
    cols = [c for c in df.columns if c not in ['Date', 'sp500']]
    ann_mean = df[cols].mean() * 252
    ann_std = df[cols].std() * np.sqrt(252)
    sharpe = (ann_mean - rf_annual) / ann_std.replace(0, np.nan)
    perf = pd.DataFrame({
        'Stock': cols,
        'Annualized Return (%)': (ann_mean * 100).round(2),
        'Annualized Volatility (%)': (ann_std * 100).round(2),
        'Sharpe Ratio': sharpe.round(2)
    })
    return perf
