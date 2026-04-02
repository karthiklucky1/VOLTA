"""
VOLTA Finance Dashboard — FastAPI Server
────────────────────────────────────────
Endpoints:
  GET  /                        Serve React UI
  GET  /api/signals             Live signal feed (pending + actionable)
  GET  /api/signals/{id}        Single signal detail
  POST /api/signals/{id}/approve  User approves a signal → broker executes
  POST /api/signals/{id}/reject   User rejects a signal
  GET  /api/portfolio           Paper + live portfolio stats
  GET  /api/trades              Recent paper trades
  GET  /api/accuracy            Self-improvement accuracy report
  GET  /api/prices              Latest prices for tracked assets
  WS   /ws/signals              WebSocket for real-time signal push
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path

from ..config import FINANCE_CONFIG
from ..execution.signal_store import SIGNAL_STORE
from ..execution.paper_ledger import PAPER_LEDGER
from ..execution.broker       import BROKER
from ..execution.price_store  import PRICE_STORE
from ..execution.news_store   import NEWS_STORE
from ..intelligence.knowledge_graph import KNOWLEDGE_GRAPH
from ..models import SignalState

logger = logging.getLogger("volta.finance.dashboard")

app = FastAPI(title="VOLTA Finance", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connection manager
class WSManager:
    def __init__(self):
        self._connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._connections:
            self._connections.remove(ws)

    async def broadcast(self, data: dict) -> None:
        dead = []
        for ws in self._connections:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.remove(ws)


_WS = WSManager()
_EXECUTION_LOOP_TASK: Optional[asyncio.Task] = None

# Register signal store callback to push new signals via WS
async def _on_new_signal(signal) -> None:
    await _WS.broadcast({
        "type":   "new_signal",
        "signal": _signal_to_dict(signal),
    })

SIGNAL_STORE.on_new_signal(_on_new_signal)


def _current_price_map() -> dict[str, float]:
    prices = {
        snapshot.symbol.upper(): float(snapshot.price)
        for snapshot in PRICE_STORE.get_all()
        if snapshot.price
    }
    for position in BROKER.get_positions():
        symbol = str(position.get("symbol", "")).upper()
        if not symbol:
            continue
        current_price = _safe_float(position.get("current_price"))
        if current_price and current_price > 0:
            prices[symbol] = current_price
    return prices


async def _execute_queued_signal(sig) -> bool:
    portfolio = BROKER.get_portfolio()
    portfolio_value = float(portfolio.get("portfolio_value", 10_000.0) or 10_000.0)
    result = BROKER.execute_signal(sig, portfolio_value)
    if not result.success:
        logger.warning(f"Queued signal {sig.signal_id} execution failed: {result.error}")
        return False

    current_price = result.filled_at
    if not current_price:
        price_snap = PRICE_STORE.get(sig.symbol)
        current_price = price_snap.price if price_snap else 0.0
    if current_price:
        PAPER_LEDGER.open_trade(
            signal=sig,
            current_price=float(current_price),
            portfolio_value=portfolio_value,
        )
    await SIGNAL_STORE.mark_executed(sig.signal_id)
    await _WS.broadcast({
        "type": "signal_executed",
        "signal_id": sig.signal_id,
        "order_id": result.order_id,
        "is_paper": result.is_paper,
    })
    logger.info(f"Queued signal {sig.signal_id} executed at market open: order {result.order_id}")
    return True


async def _approved_signal_loop() -> None:
    while True:
        try:
            await asyncio.sleep(30)
            approved = await SIGNAL_STORE.get_approved()
            if not approved or not BROKER.is_market_open():
                continue
            for sig in approved:
                if sig.asset_class.value != "stock":
                    continue
                await _execute_queued_signal(sig)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning(f"Queued execution loop error: {exc}")


@app.on_event("startup")
async def _startup_tasks() -> None:
    global _EXECUTION_LOOP_TASK
    if _EXECUTION_LOOP_TASK is None or _EXECUTION_LOOP_TASK.done():
        _EXECUTION_LOOP_TASK = asyncio.create_task(_approved_signal_loop())


@app.on_event("shutdown")
async def _shutdown_tasks() -> None:
    global _EXECUTION_LOOP_TASK
    if _EXECUTION_LOOP_TASK is not None:
        _EXECUTION_LOOP_TASK.cancel()
        _EXECUTION_LOOP_TASK = None


# ── REST endpoints ─────────────────────────────────────────────────────────────

@app.get("/api/signals")
async def get_signals(state: Optional[str] = None, limit: int = 50):
    signals = await SIGNAL_STORE.get_all(limit=limit)
    if state:
        signals = [s for s in signals if s.state.value == state]
    return [_signal_to_dict(s) for s in _sort_signals(signals)]


@app.get("/api/signals/actionable")
async def get_actionable_signals():
    signals = await SIGNAL_STORE.get_actionable()
    signals = [s for s in signals if BROKER.validate_signal(s, None)[0]]
    return [_signal_to_dict(s) for s in _sort_signals(signals)]


@app.get("/api/signals/{signal_id}")
async def get_signal(signal_id: str):
    sig = await SIGNAL_STORE.get(signal_id)
    if not sig:
        raise HTTPException(status_code=404, detail="Signal not found")
    return _signal_to_dict(sig)


@app.post("/api/signals/{signal_id}/approve")
async def approve_signal(signal_id: str):
    sig = await SIGNAL_STORE.get(signal_id)
    if not sig or sig.state != SignalState.PENDING:
        raise HTTPException(status_code=404, detail="Signal not found or not pending")

    # Get portfolio value
    portfolio = BROKER.get_portfolio()
    portfolio_value = portfolio.get("portfolio_value", 10_000.0)

    can_execute, error, _ = BROKER.validate_signal(sig, float(portfolio_value))
    if not can_execute:
        if sig.asset_class.value == "stock" and not BROKER.is_market_open():
            approved = await SIGNAL_STORE.approve(signal_id)
            if not approved:
                raise HTTPException(status_code=404, detail="Signal not found or not pending")
            execute_at = BROKER.next_market_open().isoformat()
            await _WS.broadcast({
                "type": "signal_queued",
                "signal_id": signal_id,
                "execute_at": execute_at,
            })
            return {
                "status": "queued_for_open",
                "symbol": sig.symbol,
                "execute_at": execute_at,
                "is_paper": FINANCE_CONFIG.is_paper_mode(),
            }
        return JSONResponse(
            status_code=409,
            content={"status": "execution_blocked", "error": error, "symbol": sig.symbol},
        )

    # Execute via broker
    result = BROKER.execute_signal(sig, portfolio_value)

    if result.success:
        await SIGNAL_STORE.approve(signal_id)
        current_price = result.filled_at
        if not current_price:
            price_snap = PRICE_STORE.get(sig.symbol)
            current_price = price_snap.price if price_snap else 0.0
        if current_price:
            PAPER_LEDGER.open_trade(
                signal=sig,
                current_price=float(current_price),
                portfolio_value=portfolio_value,
            )
        await SIGNAL_STORE.mark_executed(signal_id)
        await _WS.broadcast({
            "type":     "signal_executed",
            "signal_id": signal_id,
            "order_id":  result.order_id,
            "is_paper":  result.is_paper,
        })
        logger.info(f"Signal {signal_id} approved and executed: order {result.order_id}")
        return {
            "status":   "executed",
            "order_id": result.order_id,
            "is_paper": result.is_paper,
            "symbol":   result.symbol,
            "side":     result.side,
        }
    else:
        logger.warning(f"Signal {signal_id} execution failed: {result.error}")
        return JSONResponse(
            status_code=409,
            content={
                "status": "execution_failed",
                "error": result.error,
                "symbol": sig.symbol,
            },
        )


@app.post("/api/signals/{signal_id}/reject")
async def reject_signal(signal_id: str):
    ok = await SIGNAL_STORE.reject(signal_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Signal not found or not pending")
    await _WS.broadcast({"type": "signal_rejected", "signal_id": signal_id})
    return {"status": "rejected"}


@app.get("/api/portfolio")
async def get_portfolio():
    broker_data = BROKER.get_portfolio()
    price_map = _current_price_map()
    paper_data  = PAPER_LEDGER.portfolio_summary(price_map)
    positions   = [_position_to_dict(p) for p in BROKER.get_positions()]
    open_trades = [_trade_to_dict(t, price_map) for t in PAPER_LEDGER.get_open_trades()]
    return {
        "broker":     broker_data,
        "paper":      paper_data,
        "positions":  positions,
        "open_trades": open_trades,
        "is_paper":   FINANCE_CONFIG.is_paper_mode(),
    }


@app.get("/api/trades")
async def get_trades(limit: int = 30):
    price_map = _current_price_map()
    return {
        "open": [_trade_to_dict(t, price_map) for t in PAPER_LEDGER.get_open_trades()],
        "recent": [_trade_to_dict(t, price_map) for t in PAPER_LEDGER.get_recent_trades(limit=limit)],
    }


@app.get("/api/accuracy")
async def get_accuracy(days: int = 30):
    report  = KNOWLEDGE_GRAPH.get_accuracy_report(last_n_days=days)
    signals = await SIGNAL_STORE.stats()
    return {
        "accuracy_by_horizon": report,
        "signal_stats":        signals,
    }


@app.get("/api/stats")
async def get_stats():
    return await SIGNAL_STORE.stats()


@app.get("/api/news")
async def get_news(limit: int = 60):
    return NEWS_STORE.get_recent(limit=limit)


@app.get("/api/videos")
async def get_videos(q: str = "stock market crypto finance today", max_results: int = 9):
    import os, requests as _req
    key = os.environ.get("YOUTUBE_API_KEY", "")
    if not key:
        return []
    try:
        resp = _req.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": q,
                "type": "video",
                "order": "date",
                "maxResults": max_results,
                "key": key,
            },
            timeout=8,
        )
        items = resp.json().get("items", [])
        return [
            {
                "video_id":  it["id"]["videoId"],
                "title":     it["snippet"]["title"],
                "channel":   it["snippet"]["channelTitle"],
                "thumbnail": it["snippet"]["thumbnails"].get("medium", {}).get("url", ""),
                "published": it["snippet"]["publishedAt"],
                "url":       f"https://www.youtube.com/watch?v={it['id']['videoId']}",
                "embed_url": f"https://www.youtube.com/embed/{it['id']['videoId']}",
            }
            for it in items
            if it.get("id", {}).get("videoId")
        ]
    except Exception as exc:
        logger.warning(f"YouTube fetch error: {exc}")
        return []


@app.get("/api/prices")
async def get_prices(limit: int = 24, history: int = 24):
    return [
        {
            "symbol":         s.symbol,
            "asset_class":    s.asset_class.value,
            "price":          s.price,
            "change_1h_pct":  s.change_1h_pct,
            "change_24h_pct": s.change_24h_pct,
            "volume_24h":     s.volume_24h,
            "market_cap":     s.market_cap,
            "history":        PRICE_STORE.get_history(s.symbol, limit=history),
        }
        for s in PRICE_STORE.get_all()[:limit]
    ]


@app.get("/api/dashboard")
async def get_dashboard():
    signals = [_signal_to_dict(s) for s in _sort_signals(await SIGNAL_STORE.get_all(limit=100))]
    accuracy = KNOWLEDGE_GRAPH.get_accuracy_report(last_n_days=30)
    broker_data = BROKER.get_portfolio()
    price_map = _current_price_map()
    paper_data = PAPER_LEDGER.portfolio_summary(price_map)
    positions = [_position_to_dict(p) for p in BROKER.get_positions()]
    open_trades = [_trade_to_dict(t, price_map) for t in PAPER_LEDGER.get_open_trades()]
    recent_trades = [_trade_to_dict(t, price_map) for t in PAPER_LEDGER.get_recent_trades(limit=25)]
    prices = [
        {
            "symbol":         s.symbol,
            "asset_class":    s.asset_class.value,
            "price":          s.price,
            "change_1h_pct":  s.change_1h_pct,
            "change_24h_pct": s.change_24h_pct,
            "volume_24h":     s.volume_24h,
            "market_cap":     s.market_cap,
            "history":        PRICE_STORE.get_history(s.symbol, limit=24),
        }
        for s in PRICE_STORE.get_all()[:24]
    ]
    return _json_safe({
        "signals": signals,
        "portfolio": {
            "broker": broker_data,
            "paper": paper_data,
            "positions": positions,
            "open_trades": open_trades,
            "is_paper": FINANCE_CONFIG.is_paper_mode(),
        },
        "trades": {
            "open": open_trades,
            "recent": recent_trades,
        },
        "accuracy": {
            "accuracy_by_horizon": accuracy,
            "signal_stats": await SIGNAL_STORE.stats(),
        },
        "prices": prices,
        "news": NEWS_STORE.get_recent(limit=30),
    })


# ── Serve UI ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    ui_path = Path(__file__).parent / "ui" / "index.html"
    return HTMLResponse(content=ui_path.read_text(), status_code=200)


# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws/signals")
async def ws_signals(websocket: WebSocket):
    await _WS.connect(websocket)
    try:
        # Send current pending signals on connect
        pending = await SIGNAL_STORE.get_pending()
        for sig in pending:
            await websocket.send_json({
                "type":   "existing_signal",
                "signal": _signal_to_dict(sig),
            })
        # Keep alive
        while True:
            await asyncio.sleep(30)
            try:
                await websocket.send_json({"type": "ping"})
            except RuntimeError:
                break
    except WebSocketDisconnect:
        _WS.disconnect(websocket)
    finally:
        _WS.disconnect(websocket)


# ── Helper ────────────────────────────────────────────────────────────────────

def _signal_to_dict(signal) -> dict:
    can_execute, execution_error, broker_symbol = BROKER.validate_signal(signal, None)
    can_queue = (
        signal.state == SignalState.PENDING
        and signal.asset_class.value == "stock"
        and not BROKER.is_market_open()
    )
    return _json_safe({
        "signal_id":         signal.signal_id,
        "symbol":            signal.symbol,
        "asset_class":       signal.asset_class.value,
        "horizon_hours":     signal.horizon_hours,
        "horizon_label":     _horizon_label(signal.horizon_hours),
        "bias":              signal.bias.value,
        "up_prob":           _safe_float(signal.up_prob),
        "down_prob":         _safe_float(signal.down_prob),
        "neutral_prob":      _safe_float(signal.neutral_prob),
        "confidence":        _safe_float(signal.confidence),
        "raw_confidence":    _safe_float(signal.raw_confidence),
        "calibrated_confidence": _safe_float(signal.calibrated_confidence),
        "expected_move_pct": _safe_float(signal.expected_move_pct),
        "move_ci_pct":       _safe_float(signal.move_ci_pct),
        "expected_value":    _safe_float(signal.expected_value),
        "conformal_interval_pct": signal.conformal_interval_pct,
        "coverage_guarantee_pct": _safe_float(signal.coverage_guarantee_pct),
        "calibration_set_size": int(signal.calibration_set_size or 0),
        "is_conformal": bool(signal.is_conformal),
        "regime":            signal.regime.value,
        "alpha_decay_hours": _safe_float(signal.alpha_decay_hours),
        "top_drivers":       signal.top_drivers,
        "modality_tags":     signal.modality_tags or _modality_tags(signal),
        "conflicts":         signal.conflicts,
        "expert_weights":    signal.expert_weights,
        "expert_confidences": signal.expert_confidences,
        "routing_regime":    signal.routing_regime,
        "routing_reason":    signal.routing_reason,
        "graph_context":     signal.graph_context,
        "order_flow":        signal.order_flow,
        "foundation_context": signal.foundation_context,
        "state":             signal.state.value,
        "is_actionable":     bool(signal.is_actionable() and can_execute),
        "can_execute":       bool(can_execute),
        "can_approve":       bool(can_execute or can_queue),
        "approval_mode":     "queue_for_open" if can_queue and not can_execute else ("execute_now" if can_execute else "blocked"),
        "execution_error":   execution_error,
        "broker_symbol":     broker_symbol or signal.symbol,
        "execute_at":        BROKER.next_market_open().isoformat() if can_queue else None,
        "created_at":        signal.created_at.isoformat(),
    })


def _sort_signals(signals: list) -> list:
    horizon_rank = {1: 0, 24: 1, 168: 2}
    state_rank = {"pending": 0, "approved": 1, "executed": 2, "rejected": 3, "expired": 4, "cancelled": 5}
    return sorted(
        signals,
        key=lambda signal: (
            state_rank.get(signal.state.value, 99),
            horizon_rank.get(signal.horizon_hours, 99),
            -float(signal.confidence or 0.0),
            signal.symbol,
            signal.created_at,
        ),
    )


def _position_to_dict(position: dict) -> dict:
    return {
        "symbol": position.get("symbol", ""),
        "side": position.get("side", ""),
        "qty": _safe_float(position.get("qty")),
        "market_value": _safe_float(position.get("market_value")),
        "cost_basis": _safe_float(position.get("cost_basis")),
        "avg_entry_price": _safe_float(position.get("avg_entry_price")),
        "current_price": _safe_float(position.get("current_price")),
        "unrealized_pl": _safe_float(position.get("unrealized_pl")),
        "unrealized_plpc": _safe_float(position.get("unrealized_plpc")),
        "change_today": _safe_float(position.get("change_today")),
    }


def _trade_to_dict(trade: dict, current_prices: Optional[dict[str, float]] = None) -> dict:
    current_prices = current_prices or {}
    current_price = current_prices.get(str(trade.get("symbol", "")).upper())
    unrealized_pnl_usd = None
    unrealized_pnl_pct = None
    if trade.get("exit_price") is None and current_price and trade.get("entry_price"):
        entry_price = float(trade.get("entry_price"))
        if trade.get("direction") == "long":
            pnl_pct = ((current_price - entry_price) / entry_price * 100)
        else:
            pnl_pct = ((entry_price - current_price) / entry_price * 100)
        pnl_pct -= 0.15
        unrealized_pnl_pct = pnl_pct
        unrealized_pnl_usd = float(trade.get("position_size") or 0) * pnl_pct / 100
    return {
        "trade_id": trade.get("trade_id", ""),
        "signal_id": trade.get("signal_id", ""),
        "symbol": trade.get("symbol", ""),
        "asset_class": trade.get("asset_class", ""),
        "direction": trade.get("direction", ""),
        "entry_price": _safe_float(trade.get("entry_price")),
        "position_size": _safe_float(trade.get("position_size")),
        "entry_time": trade.get("entry_time"),
        "exit_price": _safe_float(trade.get("exit_price")),
        "exit_time": trade.get("exit_time"),
        "pnl_usd": _safe_float(trade.get("pnl_usd")),
        "pnl_pct": _safe_float(trade.get("pnl_pct")),
        "current_price": _safe_float(current_price),
        "unrealized_pnl_usd": _safe_float(unrealized_pnl_usd),
        "unrealized_pnl_pct": _safe_float(unrealized_pnl_pct),
        "exit_reason": trade.get("exit_reason", ""),
        "status": "closed" if trade.get("exit_price") is not None else "open",
    }


def _safe_float(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _json_safe(value):
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if np is not None and isinstance(value, np.generic):
        return value.item()
    return value


def _horizon_label(hours: int) -> str:
    if hours == 1:
        return "1 hour"
    if hours == 24:
        return "1 day"
    if hours == 168:
        return "1 week"
    return f"{hours}h"


def _modality_tags(signal) -> list[str]:
    tags: list[str] = []
    for driver in signal.top_drivers or []:
        lower = driver.lower()
        if "chart_agent" in lower and "Vision-backed" not in tags:
            tags.append("Vision-backed")
        elif "price_action" in lower and "Momentum" not in tags:
            tags.append("Momentum")
        elif any(src in lower for src in ("finnhub", "newsapi", "gdelt")) and "News-backed" not in tags:
            tags.append("News-backed")
        elif any(src in lower for src in ("reddit", "google trends")) and "Attention-backed" not in tags:
            tags.append("Attention-backed")
    if not tags:
        tags.append("Quant-backed")
    return tags[:3]
