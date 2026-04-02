"""
Asset Mapper
────────────
Links every news article / social post to one or more financial assets.

Strategy (in priority order):
  1. Cashtag match         — "$TSLA" → TSLA (highest confidence)
  2. Ticker keyword match  — "Tesla" → TSLA via alias table
  3. Crypto name match     — "bitcoin" → BTC via name table
  4. Index/macro match     — "Federal Reserve" → SPY, QQQ, BTC (macro event)

Returns a list of (symbol, asset_class, confidence) tuples.
A single article can map to multiple assets (e.g. Fed news → all assets).
"""

from __future__ import annotations

import re

from ..models import AssetClass, AssetMatch, RawEvent

# ── Alias tables ──────────────────────────────────────────────────────────────

# Company name / keyword → ticker
# This is intentionally large — add your own as needed
_STOCK_ALIASES: dict[str, str] = {
    # Big Tech
    "apple":        "AAPL", "iphone":      "AAPL", "tim cook":    "AAPL",
    "microsoft":    "MSFT", "azure":        "MSFT", "satya":       "MSFT",
    "google":       "GOOGL","alphabet":     "GOOGL","sundar":      "GOOGL",
    "amazon":       "AMZN", "aws":          "AMZN", "andy jassy":  "AMZN",
    "meta":         "META", "facebook":     "META", "instagram":   "META",
                             "whatsapp":    "META", "zuckerberg":  "META",
    "nvidia":       "NVDA", "jensen huang": "NVDA", "cuda":        "NVDA",
    "tesla":        "TSLA", "elon musk":   "TSLA", "musk":        "TSLA",
    "netflix":      "NFLX",
    "uber":         "UBER",
    "airbnb":       "ABNB",
    "spotify":      "SPOT",
    # Finance
    "jpmorgan":     "JPM",  "j.p. morgan": "JPM",  "jamie dimon": "JPM",
    "goldman sachs":"GS",   "goldman":     "GS",
    "bank of america":"BAC",
    "wells fargo":  "WFC",
    "berkshire":    "BRK.B","warren buffett":"BRK.B",
    "visa":         "V",    "mastercard":  "MA",
    # Healthcare
    "pfizer":       "PFE",
    "moderna":      "MRNA",
    "johnson":      "JNJ",  "j&j":         "JNJ",
    "eli lilly":    "LLY",  "lilly":       "LLY",
    "unitedhealth": "UNH",
    # Energy
    "exxon":        "XOM",  "exxonmobil":  "XOM",
    "chevron":      "CVX",
    # Semiconductors
    "intel":        "INTC",
    "amd":          "AMD",  "advanced micro": "AMD",
    "qualcomm":     "QCOM",
    "broadcom":     "AVGO",
    "tsmc":         "TSM",
    # Retail
    "walmart":      "WMT",
    "target":       "TGT",
    "costco":       "COST",
    "home depot":   "HD",
    # Other
    "openai":       "MSFT", # OpenAI → Microsoft (major stakeholder)
    "anthropic":    "AMZN", # Anthropic → Amazon (major stakeholder)
    "spacex":       "TSLA", # SpaceX news often moves Tesla
    "sec":          "__MACRO__",
    "federal reserve": "__MACRO__",
    "fed rate":     "__MACRO__",
    "interest rate":"__MACRO__",
    "inflation":    "__MACRO__",
    "cpi":          "__MACRO__",
    "pce":          "__MACRO__",
    "gdp":          "__MACRO__",
    "recession":    "__MACRO__",
}

# Crypto name / keyword → symbol
_CRYPTO_ALIASES: dict[str, str] = {
    "bitcoin":      "BTC",  "btc":        "BTC",  "satoshi":    "BTC",
    "ethereum":     "ETH",  "eth":        "ETH",  "ether":      "ETH",
    "solana":       "SOL",  "sol":        "SOL",
    "binance":      "BNB",  "bnb":        "BNB",
    "xrp":          "XRP",  "ripple":     "XRP",
    "cardano":      "ADA",  "ada":        "ADA",
    "avalanche":    "AVAX", "avax":       "AVAX",
    "polkadot":     "DOT",  "dot":        "DOT",
    "chainlink":    "LINK", "link":       "LINK",
    "dogecoin":     "DOGE", "doge":       "DOGE",
    "shiba":        "SHIB", "shib":       "SHIB",
    "polygon":      "MATIC","matic":      "MATIC",
    "tron":         "TRX",  "trx":        "TRX",
    "litecoin":     "LTC",  "ltc":        "LTC",
    "uniswap":      "UNI",  "uni":        "UNI",
    "pepe":         "PEPE",
    "ton":          "TON",  "telegram":   "TON",
    "crypto":       "__ALL_CRYPTO__",
    "defi":         "__ALL_CRYPTO__",
    "nft":          "__ALL_CRYPTO__",
    "blockchain":   "__ALL_CRYPTO__",
    "altcoin":      "__ALL_CRYPTO__",
    "stablecoin":   "__ALL_CRYPTO__",
    "hack":         "__ALL_CRYPTO__",   # crypto hacks hit the whole market
    "exploit":      "__ALL_CRYPTO__",
    "sec crypto":   "__ALL_CRYPTO__",
    "etf bitcoin":  "BTC",
    "bitcoin etf":  "BTC",
    "whale":        "__ALL_CRYPTO__",
}

# Macro events → affected asset baskets
_MACRO_BASKETS: dict[str, list[tuple[str, AssetClass]]] = {
    "__MACRO__": [
        ("SPY",  AssetClass.STOCK),
        ("QQQ",  AssetClass.STOCK),
        ("BTC",  AssetClass.CRYPTO),
        ("ETH",  AssetClass.CRYPTO),
    ],
    "__ALL_CRYPTO__": [
        ("BTC",  AssetClass.CRYPTO),
        ("ETH",  AssetClass.CRYPTO),
        ("SOL",  AssetClass.CRYPTO),
        ("BNB",  AssetClass.CRYPTO),
        ("XRP",  AssetClass.CRYPTO),
    ],
}

# Cashtag regex — matches $TSLA, $BTC, $ETH (2-6 uppercase letters)
_CASHTAG_RE = re.compile(r"\$([A-Z]{1,6})\b")

class AssetMapper:
    """
    Links a RawEvent to one or more financial assets.
    Returns a list of AssetMatch objects sorted by confidence descending.
    """

    def map(self, event: RawEvent) -> list[AssetMatch]:
        text  = (event.title + " " + event.text).lower()
        title = event.title.lower()
        raw   = event.raw

        results: dict[str, AssetMatch] = {}

        # 1. Cashtags (highest confidence — explicit ticker mention)
        cashtags = _CASHTAG_RE.findall(event.title + " " + event.text)
        for tag in cashtags:
            ac = self._infer_asset_class(tag)
            self._add(results, tag, ac, 0.95)

        # 2. Reddit cashtags pre-extracted
        for tag in raw.get("cashtags", []):
            ac = self._infer_asset_class(tag)
            self._add(results, tag, ac, 0.92)

        # 3. Crypto name aliases
        for keyword, symbol in _CRYPTO_ALIASES.items():
            if self._contains_alias(text, keyword):
                if symbol.startswith("__"):
                    for sym, ac in _MACRO_BASKETS.get(symbol, []):
                        self._add(results, sym, ac, 0.65)
                else:
                    # Higher confidence if in title
                    conf = 0.88 if self._contains_alias(title, keyword) else 0.72
                    self._add(results, symbol, AssetClass.CRYPTO, conf)

        # 4. Stock name aliases
        for keyword, symbol in _STOCK_ALIASES.items():
            if self._contains_alias(text, keyword):
                if symbol == "__MACRO__":
                    for sym, ac in _MACRO_BASKETS["__MACRO__"]:
                        self._add(results, sym, ac, 0.50)
                else:
                    conf = 0.85 if self._contains_alias(title, keyword) else 0.68
                    self._add(results, symbol, AssetClass.STOCK, conf)

        # Sort by confidence desc, deduplicate
        return sorted(results.values(), key=lambda m: m.confidence, reverse=True)

    def _add(
        self,
        results: dict[str, AssetMatch],
        symbol: str,
        ac: AssetClass,
        conf: float,
    ) -> None:
        key = symbol.upper()
        if key not in results or results[key].confidence < conf:
            results[key] = AssetMatch(symbol=key, asset_class=ac, confidence=conf)

    @staticmethod
    def _infer_asset_class(symbol: str) -> AssetClass:
        _KNOWN_CRYPTO = {
            "BTC","ETH","SOL","BNB","XRP","ADA","AVAX","DOT","LINK",
            "DOGE","SHIB","MATIC","TRX","LTC","UNI","PEPE","TON",
        }
        return AssetClass.CRYPTO if symbol in _KNOWN_CRYPTO else AssetClass.STOCK

    @staticmethod
    def _contains_alias(text: str, keyword: str) -> bool:
        """
        Match aliases on token/phrase boundaries so short symbols like TON or TRX
        do not fire inside unrelated words such as "production" or "metrics".
        """
        pattern = rf"(^|[^a-z0-9]){re.escape(keyword.lower())}([^a-z0-9]|$)"
        return re.search(pattern, text) is not None


# Module-level singleton
ASSET_MAPPER = AssetMapper()
