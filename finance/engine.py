"""
VOLTA Finance Engine
─────────────────────
The central orchestrator that ties all layers together.

Flow per event:
  RawEvent → AssetMapper → EventExtractor → MappedEvent
  → Group by symbol → PredictionEngine → PredictionSignal
  → SignalStore (pending) → Dashboard shows it
  → User approves → Broker executes
  → Reconciler grades it → KnowledgeGraph learns

Run with: python -m volta.finance.engine
"""

from __future__ import annotations

import asyncio
import logging
import uuid
import datetime
from typing import Optional

from .collectors.crypto_collector  import CryptoCollector
from .collectors.stock_collector   import StockCollector
from .collectors.news_collector    import NewsCollector
from .collectors.social_collector  import SocialCollector
from .collectors.trends_collector  import TrendsCollector
from .mapping.asset_mapper         import ASSET_MAPPER
from .mapping.event_extractor      import EVENT_EXTRACTOR
from .intelligence.prediction_engine import PREDICTION_ENGINE
from .intelligence.knowledge_graph   import KNOWLEDGE_GRAPH
from .intelligence.trend_signal      import TREND_SIGNAL
from .intelligence.correlation_graph import CORR_GRAPH
from .intelligence.order_flow        import ORDER_FLOW
from .execution.signal_store         import SIGNAL_STORE
from .execution.paper_ledger         import PAPER_LEDGER
from .execution.broker               import BROKER
from .execution.reconciler           import RECONCILER
from .execution.price_store          import PRICE_STORE
from .execution.news_store           import NEWS_STORE
from .vision.chart_agent             import CHART_AGENT
from .models import (
    AssetClass, EventType, MappedEvent, PriceSnapshot,
    RawEvent, SourceTier, MarketRegime,
)
from .config import FINANCE_CONFIG

logger = logging.getLogger("volta.finance.engine")

# Buffer: group events for the same asset within this window before predicting
_EVENT_WINDOW_SECONDS = 30


class VoltaFinanceEngine:
    """
    Main orchestration engine.
    Runs all collectors and pipelines as concurrent async tasks.
    """

    def __init__(self):
        # Shared queues
        self._price_queue: asyncio.Queue[PriceSnapshot] = asyncio.Queue(maxsize=10000)
        self._event_queue: asyncio.Queue[RawEvent]      = asyncio.Queue(maxsize=10000)

        # Collectors
        self._crypto_col  = CryptoCollector(self._price_queue, FINANCE_CONFIG.crypto_top_n)
        self._stock_col   = StockCollector(self._price_queue)
        self._news_col    = NewsCollector(self._event_queue)
        self._social_col  = SocialCollector(self._event_queue)
        self._trends_col  = TrendsCollector(self._event_queue)   # Google Trends (no key needed)

        # Wire collectors into TrendSignalCombiner for combined scoring
        TREND_SIGNAL.set_collectors(self._crypto_col, self._trends_col)

        # Event buffer: symbol → list of MappedEvents (batched before predicting)
        self._event_buffer:    dict[str, list[MappedEvent]]      = {}
        self._last_prices:     dict[str, float]                   = {}
        self._regime:          MarketRegime                       = MarketRegime.CALM
        # Cooldown: don't emit price-action events for the same symbol too frequently
        self._price_cooldown:  dict[str, datetime.datetime]       = {}
        self._visual_cooldown: dict[str, datetime.datetime]       = {}

        self._running = False

    # ── Start ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._running = True
        logger.info("=" * 60)
        logger.info("  VOLTA Finance Engine starting")
        logger.info(f"  Paper mode:  {FINANCE_CONFIG.is_paper_mode()}")
        logger.info(f"  Alpaca:      {'✓' if FINANCE_CONFIG.has_alpaca() else '✗ (add key)'}")
        logger.info(f"  Finnhub:     {'✓' if FINANCE_CONFIG.has_finnhub() else '✗ (add key)'}")
        logger.info(f"  Reddit:      {'✓' if FINANCE_CONFIG.has_reddit() else '✗ (add key)'}")
        logger.info(f"  G.Trends:   ✓ (free — no key needed)")
        logger.info(f"  CoinGecko:  ✓ free tier{' + Demo key' if FINANCE_CONFIG.coingecko_key else ' (add COINGECKO_API_KEY for higher limits)'}")
        logger.info(f"  Crypto top N:{FINANCE_CONFIG.crypto_top_n}")
        logger.info("=" * 60)

        await asyncio.gather(
            # Data collectors
            self._crypto_col.start(),
            self._stock_col.start(),
            self._news_col.start(),
            self._social_col.start(),
            self._trends_col.start(),       # Google Trends attention signals
            # Processing pipelines
            self._price_consumer(),
            self._event_consumer(),
            self._event_dispatcher(),
            self._visual_pattern_loop(),
            # Background maintenance
            self._expire_loop(),
            self._reconciler_loop(),
        )

    def stop(self) -> None:
        self._running = False

    # ── Price consumer ────────────────────────────────────────────────────

    # Significant move thresholds that trigger a price-action event
    _PRICE_THRESHOLD_24H = 2.0   # % 24h change
    _PRICE_THRESHOLD_1H  = 1.5   # % 1h change
    _PRICE_COOLDOWN_SECS = 1800  # 30 min between events for the same symbol

    async def _price_consumer(self) -> None:
        """
        Consume price snapshots:
          1. Keep last-price cache up to date (used as entry price for trades).
          2. Detect significant price moves and emit MappedEvents directly into
             the event buffer — bypassing text-based mapping/extraction since
             we already have the exact symbol and numeric sentiment from the
             live price feed (Tier 1 data).

        Three MappedEvents are generated per trigger (magnitudes 0.80 / 0.65 / 0.50)
        so that source_conf and volume_conf in the prediction engine combine to
        exceed the 0.58 min_confidence threshold for moves ≥ 4 % / 24 h.
        """
        while self._running:
            try:
                snap: PriceSnapshot = await asyncio.wait_for(
                    self._price_queue.get(), timeout=5.0
                )

                # Always update entry-price cache and shared price store
                self._last_prices[snap.symbol] = snap.price
                PRICE_STORE.update(snap)
                live_change = snap.change_1h_pct if abs(snap.change_1h_pct or 0.0) > 0 else snap.change_24h_pct
                CORR_GRAPH.update_price(snap.symbol, float(live_change or 0.0))
                if FINANCE_CONFIG.enable_order_flow:
                    ORDER_FLOW.update_proxy(snap)

                # ── Significant-move detection ─────────────────────────────
                move_24h = snap.change_24h_pct or 0.0
                move_1h  = snap.change_1h_pct  or 0.0

                if (abs(move_24h) < self._PRICE_THRESHOLD_24H and
                        abs(move_1h) < self._PRICE_THRESHOLD_1H):
                    continue

                now  = datetime.datetime.utcnow()
                last = self._price_cooldown.get(snap.symbol)
                if last and (now - last).total_seconds() < self._PRICE_COOLDOWN_SECS:
                    continue
                self._price_cooldown[snap.symbol] = now

                # Use the larger move as the primary signal
                primary_move = move_24h if abs(move_24h) >= self._PRICE_THRESHOLD_24H else move_1h
                sentiment    = max(-1.0, min(1.0, primary_move / 10.0))
                direction    = "surged" if primary_move > 0 else "dropped"

                logger.info(
                    f"Price action: {snap.symbol} {direction} {primary_move:+.1f}% "
                    f"(24h={move_24h:+.1f}%  1h={move_1h:+.1f}%) → buffering events"
                )

                # Synthetic RawEvent — used only for the driver label in the UI
                title  = (
                    f"${snap.symbol} {direction} {primary_move:+.1f}% "
                    f"(24h: {move_24h:+.1f}%, 1h: {move_1h:+.1f}%)"
                )
                raw_ev = RawEvent(
                    event_id    = f"price_{snap.symbol}_{int(now.timestamp())}",
                    source      = "price_action",
                    source_tier = SourceTier.TIER_1,
                    timestamp   = now,
                    title       = title,
                    text        = title,
                    raw         = {
                        "price":          snap.price,
                        "change_24h_pct": move_24h,
                        "change_1h_pct":  move_1h,
                        "volume_24h":     snap.volume_24h,
                    },
                )

                # Three events with decreasing magnitude.
                # With TIER_1 trust (0.95) and magnitudes [0.80, 0.65, 0.50]:
                #   total_weight ≈ 1.85  →  source_conf ≈ 0.93
                #   volume_conf  = 3/5   = 0.60
                # For a 4 % move (sentiment=0.40, signal_conf=0.60):
                #   confidence  ≈ 0.24 + 0.28 + 0.12 = 0.64  ✓ (above 0.58)
                base_id = raw_ev.event_id
                new_events = [
                    MappedEvent(
                        event_id    = f"{base_id}_a",
                        raw_event   = raw_ev,
                        symbol      = snap.symbol,
                        asset_class = snap.asset_class,
                        event_type  = EventType.PRICE_ACTION,
                        sentiment   = round(sentiment, 3),
                        magnitude   = 0.80,
                        novelty     = 1.0,
                        source_tier = SourceTier.TIER_1,
                        trust_score = 0.95,
                        timestamp   = now,
                    ),
                    MappedEvent(
                        event_id    = f"{base_id}_b",
                        raw_event   = raw_ev,
                        symbol      = snap.symbol,
                        asset_class = snap.asset_class,
                        event_type  = EventType.PRICE_ACTION,
                        sentiment   = round(sentiment, 3),
                        magnitude   = 0.65,
                        novelty     = 1.0,
                        source_tier = SourceTier.TIER_1,
                        trust_score = 0.95,
                        timestamp   = now,
                    ),
                    MappedEvent(
                        event_id    = f"{base_id}_c",
                        raw_event   = raw_ev,
                        symbol      = snap.symbol,
                        asset_class = snap.asset_class,
                        event_type  = EventType.PRICE_ACTION,
                        sentiment   = round(sentiment, 3),
                        magnitude   = 0.50,
                        novelty     = 1.0,
                        source_tier = SourceTier.TIER_1,
                        trust_score = 0.95,
                        timestamp   = now,
                    ),
                ]

                if snap.symbol not in self._event_buffer:
                    self._event_buffer[snap.symbol] = []
                self._event_buffer[snap.symbol].extend(new_events)

            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break

    # ── Event consumer ────────────────────────────────────────────────────

    async def _event_consumer(self) -> None:
        """
        Consume RawEvents, run asset mapping + event extraction,
        and add to the per-symbol buffer.
        """
        while self._running:
            try:
                raw: RawEvent = await asyncio.wait_for(
                    self._event_queue.get(), timeout=5.0
                )
                await self._process_raw_event(raw)
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break

    async def _process_raw_event(self, raw: RawEvent) -> None:
        """Map a RawEvent to assets and add to buffer."""
        # Extract once — reused for news store AND signal generation
        extracted = EVENT_EXTRACTOR.extract(
            raw.title, raw.text, raw.source_tier, raw.timestamp
        )
        NEWS_STORE.add(
            event_id    = raw.event_id,
            source      = raw.source,
            source_tier = raw.source_tier.value,
            title       = raw.title,
            url         = raw.url,
            sentiment   = extracted.sentiment,
            timestamp   = raw.timestamp.isoformat(),
        )

        matches = ASSET_MAPPER.map(raw)
        if not matches:
            return

        for match in matches[:3]:   # max 3 assets per article
            mapped = MappedEvent(
                event_id    = f"{raw.event_id}_{match.symbol}",
                raw_event   = raw,
                symbol      = match.symbol,
                asset_class = match.asset_class,
                event_type  = extracted.event_type,
                sentiment   = extracted.sentiment,
                magnitude   = extracted.magnitude * match.confidence,
                novelty     = extracted.novelty,
                source_tier = raw.source_tier,
                trust_score = self._source_trust(raw.source_tier, match.confidence),
                timestamp   = raw.timestamp,
            )

            if match.symbol not in self._event_buffer:
                self._event_buffer[match.symbol] = []
            self._event_buffer[match.symbol].append(mapped)

            logger.debug(
                f"Event buffered: {match.symbol}  "
                f"{extracted.event_type.value}  "
                f"sentiment={extracted.sentiment:+.2f}  "
                f"src={raw.source}  tier={raw.source_tier.value}"
            )

    # ── Event dispatcher ──────────────────────────────────────────────────

    async def _event_dispatcher(self) -> None:
        """
        Every EVENT_WINDOW_SECONDS, flush the event buffer:
        for each symbol with buffered events, run the prediction engine.
        """
        while self._running:
            await asyncio.sleep(_EVENT_WINDOW_SECONDS)
            await self._flush_buffer()

    async def _flush_buffer(self) -> None:
        """Process all buffered events and generate signals."""
        if not self._event_buffer:
            return

        snapshot = dict(self._event_buffer)
        self._event_buffer.clear()
        snapshot = self._augment_with_graph_propagation(snapshot)

        for symbol, events in snapshot.items():
            if not events:
                continue
            # Use the first event's asset class (all same symbol)
            asset_class = events[0].asset_class

            for horizon in FINANCE_CONFIG.horizons:
                signal = PREDICTION_ENGINE.predict(
                    symbol        = symbol,
                    asset_class   = asset_class,
                    events        = events,
                    horizon_hours = horizon,
                    regime        = self._regime,
                )
                if signal:
                    await SIGNAL_STORE.add(signal)

    def _augment_with_graph_propagation(
        self,
        snapshot: dict[str, list[MappedEvent]],
    ) -> dict[str, list[MappedEvent]]:
        """
        Inject attenuated peer events so sector/supply-chain ripple effects are
        visible to the downstream prediction path.
        """
        if not FINANCE_CONFIG.enable_graph_propagation:
            return snapshot

        augmented = {symbol: list(events) for symbol, events in snapshot.items()}
        for symbol, events in snapshot.items():
            if not events:
                continue

            anchor = max(events, key=lambda ev: ev.magnitude * ev.trust_score)
            propagated = CORR_GRAPH.propagate_event(
                symbol=symbol,
                sentiment=anchor.sentiment,
                magnitude=anchor.magnitude,
                asset_class=anchor.asset_class,
                max_peers=FINANCE_CONFIG.graph_max_propagation_peers,
            )
            for peer in propagated:
                raw_event = RawEvent(
                    event_id=f"graph_{anchor.event_id}_{peer['symbol'].lower()}",
                    source="graph_propagation",
                    source_tier=SourceTier.TIER_2,
                    timestamp=anchor.timestamp,
                    title=f"{symbol} ripple propagated to {peer['symbol']}",
                    text=(
                        f"{symbol} event propagated to {peer['symbol']} via "
                        f"{peer['sector']} graph (edge={peer['edge_weight']:.2f})"
                    ),
                    raw={
                        "origin_symbol": symbol,
                        "correlation": peer["correlation"],
                        "edge_weight": peer["edge_weight"],
                        "reason": peer["reason"],
                    },
                )
                augmented.setdefault(peer["symbol"], []).append(
                    MappedEvent(
                        event_id=f"{raw_event.event_id}_mapped",
                        raw_event=raw_event,
                        symbol=peer["symbol"],
                        asset_class=peer["asset_class"],
                        event_type=anchor.event_type,
                        sentiment=float(peer["sentiment"]),
                        magnitude=float(peer["magnitude"]),
                        novelty=max(0.20, anchor.novelty * 0.80),
                        source_tier=SourceTier.TIER_2,
                        trust_score=min(0.80, 0.45 + float(peer["edge_weight"]) * 0.35),
                        timestamp=anchor.timestamp,
                    )
                )

        return augmented

    async def _visual_pattern_loop(self) -> None:
        """
        Periodically scan the most relevant symbols and inject chart-derived
        visual pattern events into the shared event buffer.
        """
        await asyncio.sleep(12)
        while self._running:
            try:
                now = datetime.datetime.utcnow()
                for symbol, asset_class in self._visual_candidates():
                    last = self._visual_cooldown.get(symbol)
                    if last and (now - last).total_seconds() < FINANCE_CONFIG.visual_scan_cooldown_sec:
                        continue
                    mapped = CHART_AGENT.analyze(symbol, asset_class, now=now)
                    if not mapped:
                        continue
                    self._event_buffer.setdefault(symbol, []).append(mapped)
                    self._visual_cooldown[symbol] = now
                    logger.debug(
                        f"Visual pattern buffered: {symbol} "
                        f"{mapped.sentiment:+.2f} mag={mapped.magnitude:.2f}"
                    )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Visual pattern loop error: {exc}")

            await asyncio.sleep(FINANCE_CONFIG.visual_scan_interval_sec)

    # ── Background tasks ──────────────────────────────────────────────────

    async def _expire_loop(self) -> None:
        """Every 15 minutes, expire stale pending signals."""
        while self._running:
            await asyncio.sleep(900)
            await SIGNAL_STORE.expire_stale()

    async def _reconciler_loop(self) -> None:
        """Start the reconciler (runs its own hourly loop)."""
        await RECONCILER.start()

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _source_trust(tier: SourceTier, match_confidence: float) -> float:
        base = {SourceTier.TIER_1: 0.95, SourceTier.TIER_2: 0.75, SourceTier.TIER_3: 0.30}
        return base.get(tier, 0.50) * match_confidence

    def get_last_price(self, symbol: str) -> Optional[float]:
        return self._last_prices.get(symbol)

    def _visual_candidates(self) -> list[tuple[str, AssetClass]]:
        """
        Prefer currently held symbols, then top movers. This keeps the chart
        agent focused and avoids scanning every tracked asset on each cycle.
        """
        candidates: list[tuple[str, AssetClass]] = []
        seen: set[str] = set()

        for position in BROKER.get_positions():
            symbol = str(position.get("symbol", "")).upper()
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            candidates.append((symbol, AssetClass.STOCK))

        for snapshot in PRICE_STORE.get_all():
            symbol = snapshot.symbol.upper()
            if symbol in seen:
                continue
            if snapshot.asset_class != AssetClass.STOCK:
                continue
            seen.add(symbol)
            candidates.append((symbol, snapshot.asset_class))
            if len(candidates) >= FINANCE_CONFIG.visual_max_symbols:
                break

        return candidates[:FINANCE_CONFIG.visual_max_symbols]
