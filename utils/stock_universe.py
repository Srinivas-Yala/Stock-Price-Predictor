"""
utils/stock_universe.py
"""

UNIVERSE = {
    "NSE": {
        "label": "🇮🇳 NSE India",
        "stocks": [
            {"symbol": "RELIANCE.NS",   "name": "Reliance Industries"},
            {"symbol": "TCS.NS",        "name": "Tata Consultancy Services"},
            {"symbol": "HDFCBANK.NS",   "name": "HDFC Bank"},
            {"symbol": "INFY.NS",       "name": "Infosys"},
            {"symbol": "ICICIBANK.NS",  "name": "ICICI Bank"},
            {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever"},
            {"symbol": "SBIN.NS",       "name": "State Bank of India"},
            {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel"},
            {"symbol": "ITC.NS",        "name": "ITC Limited"},
            {"symbol": "KOTAKBANK.NS",  "name": "Kotak Mahindra Bank"},
            {"symbol": "LT.NS",         "name": "Larsen & Toubro"},
            {"symbol": "AXISBANK.NS",   "name": "Axis Bank"},
            {"symbol": "ASIANPAINT.NS", "name": "Asian Paints"},
            {"symbol": "MARUTI.NS",     "name": "Maruti Suzuki"},
            {"symbol": "WIPRO.NS",      "name": "Wipro"},
            {"symbol": "ULTRACEMCO.NS", "name": "UltraTech Cement"},
            {"symbol": "TITAN.NS",      "name": "Titan Company"},
            {"symbol": "NESTLEIND.NS",  "name": "Nestle India"},
            {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance"},
            {"symbol": "HCLTECH.NS",    "name": "HCL Technologies"},
        ],
    },
    "BSE": {
        "label": "🏦 BSE India",
        "stocks": [
            {"symbol": "POWERGRID.NS",  "name": "Power Grid Corp"},
            {"symbol": "NTPC.NS",       "name": "NTPC Limited"},
            {"symbol": "ONGC.NS",       "name": "ONGC"},
            {"symbol": "SUNPHARMA.NS",  "name": "Sun Pharmaceutical"},
            {"symbol": "DRREDDY.NS",    "name": "Dr. Reddy's Labs"},
            {"symbol": "CIPLA.NS",      "name": "Cipla"},
            {"symbol": "TECHM.NS",      "name": "Tech Mahindra"},
            {"symbol": "DIVISLAB.NS",   "name": "Divi's Laboratories"},
            {"symbol": "BPCL.NS",       "name": "BPCL"},
            {"symbol": "TATAMOTORS.NS", "name": "Tata Motors"},
            {"symbol": "TATASTEEL.NS",  "name": "Tata Steel"},
            {"symbol": "JSWSTEEL.NS",   "name": "JSW Steel"},
            {"symbol": "HINDALCO.NS",   "name": "Hindalco Industries"},
            {"symbol": "GRASIM.NS",     "name": "Grasim Industries"},
            {"symbol": "ADANIENT.NS",   "name": "Adani Enterprises"},
            {"symbol": "ADANIPORTS.NS", "name": "Adani Ports"},
            {"symbol": "COALINDIA.NS",  "name": "Coal India"},
            {"symbol": "M&M.NS",        "name": "Mahindra & Mahindra"},
            {"symbol": "EICHERMOT.NS",  "name": "Eicher Motors"},
            {"symbol": "HEROMOTOCO.NS", "name": "Hero MotoCorp"},
        ],
    },
    "US": {
        "label": "🇺🇸 US Stocks",
        "stocks": [
            {"symbol": "AAPL",  "name": "Apple"},
            {"symbol": "MSFT",  "name": "Microsoft"},
            {"symbol": "GOOGL", "name": "Alphabet"},
            {"symbol": "AMZN",  "name": "Amazon"},
            {"symbol": "NVDA",  "name": "NVIDIA"},
            {"symbol": "META",  "name": "Meta Platforms"},
            {"symbol": "TSLA",  "name": "Tesla"},
            {"symbol": "BRK-B", "name": "Berkshire Hathaway"},
            {"symbol": "JPM",   "name": "JPMorgan Chase"},
            {"symbol": "V",     "name": "Visa"},
            {"symbol": "JNJ",   "name": "Johnson & Johnson"},
            {"symbol": "WMT",   "name": "Walmart"},
            {"symbol": "UNH",   "name": "UnitedHealth"},
            {"symbol": "MA",    "name": "Mastercard"},
            {"symbol": "XOM",   "name": "Exxon Mobil"},
            {"symbol": "PG",    "name": "Procter & Gamble"},
            {"symbol": "HD",    "name": "Home Depot"},
            {"symbol": "CVX",   "name": "Chevron"},
            {"symbol": "ABBV",  "name": "AbbVie"},
            {"symbol": "BAC",   "name": "Bank of America"},
        ],
    },
    "FOREX": {
        "label": "💱 Forex",
        "stocks": [
            {"symbol": "EURUSD=X", "name": "EUR / USD"},
            {"symbol": "GBPUSD=X", "name": "GBP / USD"},
            {"symbol": "USDJPY=X", "name": "USD / JPY"},
            {"symbol": "AUDUSD=X", "name": "AUD / USD"},
            {"symbol": "USDCAD=X", "name": "USD / CAD"},
            {"symbol": "USDCHF=X", "name": "USD / CHF"},
            {"symbol": "NZDUSD=X", "name": "NZD / USD"},
            {"symbol": "USDINR=X", "name": "USD / INR"},
            {"symbol": "USDCNY=X", "name": "USD / CNY"},
            {"symbol": "USDSGD=X", "name": "USD / SGD"},
            {"symbol": "EURGBP=X", "name": "EUR / GBP"},
            {"symbol": "EURJPY=X", "name": "EUR / JPY"},
            {"symbol": "GBPJPY=X", "name": "GBP / JPY"},
            {"symbol": "USDMXN=X", "name": "USD / MXN"},
            {"symbol": "USDBRL=X", "name": "USD / BRL"},
            {"symbol": "USDZAR=X", "name": "USD / ZAR"},
            {"symbol": "USDTRY=X", "name": "USD / TRY"},
            {"symbol": "USDHKD=X", "name": "USD / HKD"},
            {"symbol": "USDKRW=X", "name": "USD / KRW"},
            {"symbol": "USDSEK=X", "name": "USD / SEK"},
        ],
    },
    "CRYPTO": {
        "label": "₿ Crypto",
        "stocks": [
            {"symbol": "BTC-USD",   "name": "Bitcoin"},
            {"symbol": "ETH-USD",   "name": "Ethereum"},
            {"symbol": "BNB-USD",   "name": "BNB"},
            {"symbol": "SOL-USD",   "name": "Solana"},
            {"symbol": "XRP-USD",   "name": "XRP"},
            {"symbol": "ADA-USD",   "name": "Cardano"},
            {"symbol": "AVAX-USD",  "name": "Avalanche"},
            {"symbol": "DOGE-USD",  "name": "Dogecoin"},
            {"symbol": "DOT-USD",   "name": "Polkadot"},
            {"symbol": "MATIC-USD", "name": "Polygon"},
            {"symbol": "LTC-USD",   "name": "Litecoin"},
            {"symbol": "LINK-USD",  "name": "Chainlink"},
            {"symbol": "UNI-USD",   "name": "Uniswap"},
            {"symbol": "ATOM-USD",  "name": "Cosmos"},
            {"symbol": "XLM-USD",   "name": "Stellar"},
            {"symbol": "BCH-USD",   "name": "Bitcoin Cash"},
            {"symbol": "ALGO-USD",  "name": "Algorand"},
            {"symbol": "VET-USD",   "name": "VeChain"},
            {"symbol": "ICP-USD",   "name": "Internet Computer"},
            {"symbol": "SHIB-USD",  "name": "Shiba Inu"},
        ],
    },
}

CATEGORIES = list(UNIVERSE.keys())


def get_display_name(symbol: str) -> str:
    for cat in UNIVERSE.values():
        for s in cat["stocks"]:
            if s["symbol"].upper() == symbol.upper():
                return s["name"]
    return symbol


def search_symbols(query: str) -> list:
    query = query.lower().strip()
    if not query:
        return []
    results = []
    for cat_key, cat_data in UNIVERSE.items():
        for s in cat_data["stocks"]:
            if query in s["symbol"].lower() or query in s["name"].lower():
                results.append({
                    "symbol":   s["symbol"],
                    "name":     s["name"],
                    "category": cat_key,
                    "label":    cat_data["label"],
                })
    return results