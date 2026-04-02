"""
VOLTA Finance
─────────────
Autonomous market intelligence for crypto + US equities.

Architecture:
  collectors/   → always-on data ingest (prices, news, social)
  mapping/      → article/post → asset + event type
  intelligence/ → truth layer, knowledge graph, prediction engine
  execution/    → signal store, paper ledger, broker, reconciler
  dashboard/    → FastAPI + React UI with approve/reject

Env vars required (add to your .env):
  ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL
  FINNHUB_API_KEY
  COINGECKO_API_KEY        (optional — public endpoints work without it)
  NEWSAPI_KEY              (reused from VOLTA core)
  ALPHA_VANTAGE_KEY        (reused from VOLTA core)
  REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT
"""
