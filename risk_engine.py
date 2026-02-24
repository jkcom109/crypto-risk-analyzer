import numpy as np
import pandas as pd
import yfinance as yf


def fetch_prices(tickers, period="1y"):
    """Fetch daily close prices via yfinance for the given tickers plus benchmarks."""
    all_tickers = list(set(tickers + ["^GSPC", "BTC-USD"]))
    data = yf.download(all_tickers, period=period, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError("No price data returned. Check your tickers.")
    prices = data["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=all_tickers[0])
    return prices


def compute_log_returns(prices):
    """Compute daily log returns from a price DataFrame."""
    return np.log(prices / prices.shift(1)).dropna()


def portfolio_returns(returns_df, weights):
    """Compute weighted portfolio return series.

    Args:
        returns_df: DataFrame of asset log returns (columns = tickers).
        weights: dict mapping ticker -> weight (should sum to 1).
    """
    aligned = returns_df[[t for t in weights if t in returns_df.columns]]
    w = np.array([weights[t] for t in aligned.columns])
    return aligned.values @ w


def calculate_beta(port_rets, bench_rets):
    """Beta = Cov(portfolio, benchmark) / Var(benchmark).

    Aligns the two series by index before computing.
    """
    df = pd.DataFrame({"port": port_rets, "bench": bench_rets}).dropna()
    if len(df) < 30:
        return None
    cov = np.cov(df["port"], df["bench"])
    var_bench = cov[1, 1]
    if var_bench == 0:
        return None
    return float(cov[0, 1] / var_bench)


def calculate_var(returns, confidence):
    """Historical VaR using the percentile method.

    Returns a positive number representing the loss at the given confidence level.
    """
    alpha = 1 - confidence
    return float(-np.percentile(returns, alpha * 100))


def calculate_es(returns, confidence):
    """Expected Shortfall: mean of losses beyond the VaR threshold."""
    alpha = 1 - confidence
    threshold = np.percentile(returns, alpha * 100)
    tail = returns[returns <= threshold]
    if len(tail) == 0:
        return float(-threshold)
    return float(-np.mean(tail))


def analyze_portfolio(holdings):
    """Main orchestrator. Takes [{ticker, quantity}], returns all risk metrics.

    Args:
        holdings: list of dicts with 'ticker' and 'quantity' keys.

    Returns:
        dict with portfolio composition, beta metrics, VaR, and ES.
    """
    tickers = [h["ticker"] for h in holdings]
    quantities = {h["ticker"]: float(h["quantity"]) for h in holdings}

    # Fetch prices
    prices = fetch_prices(tickers)

    # Current prices (last available close)
    current_prices = {}
    for t in tickers:
        if t not in prices.columns:
            raise ValueError(f"Ticker '{t}' not found. Try the Yahoo Finance format (e.g. BTC-USD, ETH-USD).")
        last = prices[t].dropna()
        if last.empty:
            raise ValueError(f"No price data for ticker '{t}'.")
        current_prices[t] = float(last.iloc[-1])

    # Portfolio composition
    values = {t: quantities[t] * current_prices[t] for t in tickers}
    total_value = sum(values.values())
    if total_value == 0:
        raise ValueError("Portfolio has zero value.")
    weights = {t: values[t] / total_value for t in tickers}

    composition = []
    for t in tickers:
        composition.append({
            "ticker": t,
            "quantity": quantities[t],
            "price": round(current_prices[t], 2),
            "value": round(values[t], 2),
            "weight": round(weights[t] * 100, 2),
        })

    # Log returns
    returns_df = compute_log_returns(prices)

    # Portfolio return series (aligned to crypto-available dates)
    crypto_returns = returns_df[[t for t in tickers if t in returns_df.columns]].dropna()
    port_ret_values = portfolio_returns(returns_df, weights)

    # Build a Series with the proper index for alignment
    common_idx = returns_df[[t for t in tickers if t in returns_df.columns]].dropna().index
    port_ret_series = pd.Series(port_ret_values[: len(common_idx)], index=common_idx)

    # Beta vs S&P 500
    sp500_rets = returns_df["^GSPC"] if "^GSPC" in returns_df.columns else None
    beta_sp500 = None
    if sp500_rets is not None:
        beta_sp500 = calculate_beta(port_ret_series, sp500_rets)

    # Beta vs BTC
    btc_rets = returns_df["BTC-USD"] if "BTC-USD" in returns_df.columns else None
    beta_btc = None
    if btc_rets is not None:
        beta_btc = calculate_beta(port_ret_series, btc_rets)

    # VaR and ES at multiple confidence levels
    confidences = [0.95, 0.99, 0.995]
    var_results = {}
    es_results = {}
    for c in confidences:
        label = f"{c * 100:.1f}%".replace(".0%", "%")
        var_results[label] = round(calculate_var(port_ret_series.values, c) * 100, 4)
        es_results[label] = round(calculate_es(port_ret_series.values, c) * 100, 4)

    return {
        "total_value": round(total_value, 2),
        "composition": composition,
        "beta": {
            "vs_sp500": round(beta_sp500, 4) if beta_sp500 is not None else None,
            "vs_btc": round(beta_btc, 4) if beta_btc is not None else None,
        },
        "var": var_results,
        "es": es_results,
        "num_days": len(port_ret_series),
    }
