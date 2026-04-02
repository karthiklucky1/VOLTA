"""
VOLTA Finance — Startup Script
Run with: python -m volta.finance.run

Starts both the engine (data ingest + prediction) and the dashboard server.
Open http://localhost:8001 to see the signal dashboard.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import os

# Ensure VOLTA core is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-7s  [%(name)s]  %(message)s",
    datefmt = "%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("websockets").setLevel(logging.WARNING)

from .engine import VoltaFinanceEngine
from .dashboard.server import app as dashboard_app


async def main():
    import uvicorn

    engine = VoltaFinanceEngine()

    # Serve dashboard on port 8001 (VOLTA core API is on 8000)
    config = uvicorn.Config(
        dashboard_app,
        host  = "0.0.0.0",
        port  = 8001,
        log_level = "warning",
    )
    server = uvicorn.Server(config)

    print("\n" + "="*60)
    print("  VOLTA Finance is starting")
    print("  Dashboard → http://localhost:8001")
    print("  API Docs  → http://localhost:8001/docs")
    print("="*60 + "\n")

    # Run engine + server concurrently
    await asyncio.gather(
        engine.start(),
        server.serve(),
    )


if __name__ == "__main__":
    asyncio.run(main())
