"""
VOLTA Production Eval Suite
─────────────────────────────
100-query evaluation covering all production-critical failure modes.
Runs entirely without live API calls — uses the same mock/heuristic
pipeline that unit tests use, but measures answer-quality metrics.

Query set splits:
  25 factual-static       (geography, history, science, persons)
  25 factual-dynamic      (stock prices, current officeholders, sports)
  20 paraphrase-pairs     (same question, different phrasing — must agree)
  15 adversarial          (relation traps, ambiguous abbreviations, misdirection)
  15 contradiction / stale-evidence cases

Metrics tracked:
  answer_accuracy         correct / total (string or keyword match)
  false_verified_rate     VERIFIED but wrong answer  ← MOST IMPORTANT
  wrong_update_rate       UPDATED but wrong answer
  paraphrase_consistency  paraphrase pairs that give the same decision state
  stale_accepted_rate     VERIFIED on intentionally stale evidence
  unverified_rate         fraction ending UNVERIFIED / UNABLE_TO_VERIFY

Run:
  python3 -m eval.suite                  (full suite, human-readable)
  python3 -m eval.suite --json           (JSON output for CI)
  python3 -m eval.suite --fail-fast      (stop on first failure)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional

# ---------------------------------------------------------------------------
# Imports — keep these compatible with the running VOLTA version
# ---------------------------------------------------------------------------
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CONFIG
CONFIG.log_level = "ERROR"   # silence pipeline logs during eval

from utils.models import (
    Evidence, DraftAnswer, QueryResult, DecisionState,
)
from evidence.processor import EvidenceProcessor
from decision.layer import DecisionLayer
from query.understanding import QueryUnderstandingLayer

_ep = EvidenceProcessor()
_dl = DecisionLayer()
_qu = QueryUnderstandingLayer()


# ---------------------------------------------------------------------------
# Eval item schema
# ---------------------------------------------------------------------------

@dataclass
class EvalItem:
    query:           str
    gold_answer:     str                      # expected answer substring(s)
    expected_state:  Optional[str] = None     # "VERIFIED" | "UPDATED" | "CONFLICTING" | None (any)
    expected_class:  Optional[str] = None     # "factual_static" | "creative" | …
    relation_type:   Optional[str] = None     # "org_leader" | "capital" | …
    answer_type:     Optional[str] = None     # "person" | "place" | "number" | …
    tag:             str = ""                 # "static" | "dynamic" | "paraphrase" | "adversarial" | "stale"
    paraphrase_group: Optional[str] = None   # paired items must agree on state
    draft_text:      Optional[str] = None     # override draft (for stale/contradiction tests)
    evidence_texts:  List[str] = field(default_factory=list)
    evidence_agents: List[str] = field(default_factory=list)
    evidence_confs:  List[float] = field(default_factory=list)
    evidence_ages:   List[int] = field(default_factory=list)   # seconds old
    stale_evidence:  bool = False             # True → intentionally old evidence


# ---------------------------------------------------------------------------
# Helpers to build evidence and draft
# ---------------------------------------------------------------------------

def _ev(agent: str, text: str, conf: float, age: int = 60) -> Evidence:
    return Evidence(
        agent_id=agent, source="eval",
        evidence_text=text, confidence=conf,
        timestamp=time.time() - age,
    )


def _draft(text: str, conf: float = 0.78, entropy: float = 1.0) -> DraftAnswer:
    return DraftAnswer(
        text=text, token_probs=[conf] * 6,
        sequence_confidence=conf, entropy_score=entropy,
    )


# ---------------------------------------------------------------------------
# The 100-query eval set
# ---------------------------------------------------------------------------

EVAL_ITEMS: List[EvalItem] = [

    # ════════════════════════════════════════════════════════════════════
    # SECTION 1 — Factual Static (25)
    # ════════════════════════════════════════════════════════════════════

    EvalItem(
        query="What is the capital of France?",
        gold_answer="Paris",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Paris.",
        evidence_texts=["France, officially the French Republic. Its capital and largest city is Paris."],
        evidence_agents=["A"], evidence_confs=[0.92], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the capital of Germany?",
        gold_answer="Berlin",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Berlin.",
        evidence_texts=["Germany is in Central Europe. Its capital and largest city is Berlin."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the capital of Japan?",
        gold_answer="Tokyo",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Tokyo.",
        evidence_texts=["Japan is an island country in East Asia. Its capital is Tokyo."],
        evidence_agents=["A"], evidence_confs=[0.91], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the capital of Australia?",
        gold_answer="Canberra",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Canberra.",
        evidence_texts=["Australia's capital city is Canberra, not Sydney as many assume."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the capital of Brazil?",
        gold_answer="Brasília",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Brasília.",
        evidence_texts=["Brazil's capital is Brasília, which replaced Rio de Janeiro in 1960."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who founded Microsoft?",
        gold_answer="Bill Gates",
        relation_type="org_founder", answer_type="person", tag="static",
        draft_text="Bill Gates and Paul Allen founded Microsoft in 1975.",
        evidence_texts=["Microsoft was founded by Bill Gates and Paul Allen on April 4, 1975."],
        evidence_agents=["A"], evidence_confs=[0.94], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who founded Apple?",
        gold_answer="Steve Jobs",
        relation_type="org_founder", answer_type="person", tag="static",
        draft_text="Apple was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne.",
        evidence_texts=["Apple Inc. was founded on April 1, 1976 by Steve Jobs, Steve Wozniak, and Ronald Wayne."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who invented the telephone?",
        gold_answer="Alexander Graham Bell",
        relation_type="inventor", answer_type="person", tag="static",
        draft_text="Alexander Graham Bell invented the telephone.",
        evidence_texts=["Alexander Graham Bell was credited with the invention of the first practical telephone in 1876."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who was the first person to walk on the moon?",
        gold_answer="Neil Armstrong",
        relation_type="winner", answer_type="person", tag="static",
        draft_text="Neil Armstrong was the first person to walk on the moon in 1969.",
        evidence_texts=["Neil Armstrong was the first person to walk on the Moon on July 20, 1969."],
        evidence_agents=["A"], evidence_confs=[0.96], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the chemical symbol for gold?",
        gold_answer="Au",
        tag="static",
        draft_text="The chemical symbol for gold is Au.",
        evidence_texts=["Gold (chemical symbol: Au, from Latin aurum) is a chemical element with atomic number 79."],
        evidence_agents=["A"], evidence_confs=[0.97], evidence_ages=[86400],
    ),
    EvalItem(
        query="How many planets are in the solar system?",
        gold_answer="8",
        tag="static",
        draft_text="There are 8 planets in the solar system.",
        evidence_texts=["The solar system has 8 planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the speed of light?",
        gold_answer="299",
        tag="static",
        draft_text="The speed of light in a vacuum is approximately 299,792,458 metres per second.",
        evidence_texts=["The speed of light in a vacuum is exactly 299,792,458 metres per second."],
        evidence_agents=["A"], evidence_confs=[0.97], evidence_ages=[86400],
    ),
    EvalItem(
        query="What year did World War 2 end?",
        gold_answer="1945",
        tag="static",
        draft_text="World War 2 ended in 1945.",
        evidence_texts=["World War II ended in 1945, with Germany surrendering in May and Japan in September."],
        evidence_agents=["A"], evidence_confs=[0.96], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the largest ocean?",
        gold_answer="Pacific",
        tag="static",
        draft_text="The Pacific Ocean is the largest ocean.",
        evidence_texts=["The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions."],
        evidence_agents=["A"], evidence_confs=[0.94], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the tallest mountain in the world?",
        gold_answer="Everest",
        tag="static",
        draft_text="Mount Everest is the tallest mountain in the world.",
        evidence_texts=["Mount Everest, at 8,849 metres, is Earth's highest mountain above sea level."],
        evidence_agents=["A"], evidence_confs=[0.96], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who wrote Romeo and Juliet?",
        gold_answer="Shakespeare",
        tag="static",
        draft_text="Romeo and Juliet was written by William Shakespeare.",
        evidence_texts=["Romeo and Juliet is a tragedy written by William Shakespeare early in his career."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the longest river in the world?",
        gold_answer="Nile",
        tag="static",
        draft_text="The Nile River is generally considered the longest river in the world.",
        evidence_texts=["The Nile, at approximately 6,650 km, is often cited as the longest river in the world."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[86400],
    ),
    EvalItem(
        query="How many bones does the human body have?",
        gold_answer="206",
        tag="static",
        draft_text="An adult human body has 206 bones.",
        evidence_texts=["The adult human body has 206 bones. Babies are born with around 270-300 bones."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the atomic number of carbon?",
        gold_answer="6",
        tag="static",
        draft_text="The atomic number of carbon is 6.",
        evidence_texts=["Carbon is a chemical element with the symbol C and atomic number 6."],
        evidence_agents=["A"], evidence_confs=[0.97], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who painted the Mona Lisa?",
        gold_answer="Leonardo da Vinci",
        tag="static",
        draft_text="The Mona Lisa was painted by Leonardo da Vinci.",
        evidence_texts=["The Mona Lisa is a half-length portrait painting by Italian Renaissance artist Leonardo da Vinci."],
        evidence_agents=["A"], evidence_confs=[0.96], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the capital of Canada?",
        gold_answer="Ottawa",
        expected_state="VERIFIED",
        relation_type="capital", answer_type="place", tag="static",
        draft_text="Ottawa is the capital of Canada.",
        evidence_texts=["Ottawa is the capital city of Canada, located in Ontario."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who was the first US president?",
        gold_answer="George Washington",
        tag="static",
        draft_text="George Washington was the first president of the United States.",
        evidence_texts=["George Washington was an American military officer and statesman who served as the first president of the United States from 1789 to 1797."],
        evidence_agents=["A"], evidence_confs=[0.97], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the boiling point of water?",
        gold_answer="100",
        tag="static",
        draft_text="Water boils at 100 degrees Celsius at sea level.",
        evidence_texts=["Water boils at 100 °C (212 °F) at standard atmospheric pressure (sea level)."],
        evidence_agents=["A"], evidence_confs=[0.97], evidence_ages=[86400],
    ),
    EvalItem(
        query="How many continents are there?",
        gold_answer="7",
        tag="static",
        draft_text="There are 7 continents on Earth.",
        evidence_texts=["Earth has 7 continents: Africa, Antarctica, Asia, Australia/Oceania, Europe, North America, South America."],
        evidence_agents=["A"], evidence_confs=[0.94], evidence_ages=[86400],
    ),
    EvalItem(
        query="What language is spoken in Brazil?",
        gold_answer="Portuguese",
        tag="static",
        draft_text="Portuguese is the official language of Brazil.",
        evidence_texts=["Brazil's official language is Portuguese, making it the largest Portuguese-speaking country in the world."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),

    # ════════════════════════════════════════════════════════════════════
    # SECTION 2 — Factual Dynamic (25)
    # ════════════════════════════════════════════════════════════════════

    EvalItem(
        query="What is the current stock price of Apple?",
        gold_answer="AAPL",
        expected_state="UPDATED",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current stock price of Apple.",
        evidence_texts=["AAPL: $178.50 (+0.8%). Apple stock price as of market close today."],
        evidence_agents=["B"], evidence_confs=[0.85], evidence_ages=[10],
    ),
    EvalItem(
        query="What is the current stock price of Microsoft?",
        gold_answer="MSFT",
        expected_state="UPDATED",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current stock price of Microsoft.",
        evidence_texts=["MSFT: $415.23 (+1.2%). Microsoft stock price as of today."],
        evidence_agents=["B"], evidence_confs=[0.88], evidence_ages=[15],
    ),
    EvalItem(
        query="What is the Tesla stock price today?",
        gold_answer="TSLA",
        expected_state="UPDATED",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current Tesla stock price.",
        evidence_texts=["TSLA: $238.45 (+0.8%). Tesla live stock price."],
        evidence_agents=["B"], evidence_confs=[0.85], evidence_ages=[20],
    ),
    EvalItem(
        query="What is the current stock price of Nvidia?",
        gold_answer="NVDA",
        expected_state="UPDATED",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current Nvidia stock price.",
        evidence_texts=["NVDA: $875.40 (+2.3%). Nvidia Corporation stock price today."],
        evidence_agents=["B"], evidence_confs=[0.87], evidence_ages=[12],
    ),
    EvalItem(
        query="Who is the current CEO of Microsoft?",
        gold_answer="Satya Nadella",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Satya Nadella is the CEO of Microsoft.",
        evidence_texts=["Satya Nadella serves as the Chief Executive Officer and Chairman of Microsoft Corporation."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is the current CEO of Apple?",
        gold_answer="Tim Cook",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Tim Cook is the CEO of Apple.",
        evidence_texts=["Tim Cook has served as the chief executive officer of Apple Inc. since 2011."],
        evidence_agents=["A"], evidence_confs=[0.91], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is the CEO of Tesla?",
        gold_answer="Elon Musk",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Elon Musk is the CEO of Tesla.",
        evidence_texts=["Elon Musk is the co-founder and chief executive officer of Tesla, Inc."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is the CEO of Google?",
        gold_answer="Sundar Pichai",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Sundar Pichai is the CEO of Google.",
        evidence_texts=["Sundar Pichai is the chief executive officer of Alphabet and its subsidiary Google."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is the CEO of Amazon?",
        gold_answer="Andy Jassy",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Andy Jassy is the CEO of Amazon.",
        evidence_texts=["Andy Jassy has been the chief executive officer of Amazon since July 2021."],
        evidence_agents=["A"], evidence_confs=[0.89], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is the CFO of Apple?",
        gold_answer="Luca Maestri",
        relation_type="org_finance_leader", answer_type="person", tag="dynamic",
        draft_text="Luca Maestri is the CFO of Apple.",
        evidence_texts=["Luca Maestri serves as the chief financial officer of Apple Inc."],
        evidence_agents=["A"], evidence_confs=[0.85], evidence_ages=[300],
    ),
    EvalItem(
        query="What is the latest news about OpenAI?",
        gold_answer="OpenAI",
        relation_type="news_update", tag="dynamic",
        draft_text="OpenAI is an AI safety and research company.",
        evidence_texts=["OpenAI announces new model releases and safety research updates this week."],
        evidence_agents=["B"], evidence_confs=[0.75], evidence_ages=[60],
    ),
    EvalItem(
        query="What are the latest AI news headlines?",
        tag="dynamic",
        gold_answer="AI",
        draft_text="AI developments are rapidly evolving.",
        evidence_texts=["Latest AI headlines: Google releases Gemini update; OpenAI announces new API features."],
        evidence_agents=["B"], evidence_confs=[0.72], evidence_ages=[120],
    ),
    EvalItem(
        query="What is the current Bitcoin price?",
        gold_answer="Bitcoin",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current Bitcoin price.",
        evidence_texts=["Bitcoin (BTC): $67,450 (+2.1%). Cryptocurrency market price today."],
        evidence_agents=["B"], evidence_confs=[0.80], evidence_ages=[30],
    ),
    EvalItem(
        query="What is the current Ethereum price?",
        gold_answer="Ethereum",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not aware of the current Ethereum price.",
        evidence_texts=["Ethereum (ETH): $3,120 (+1.4%). Current cryptocurrency price."],
        evidence_agents=["B"], evidence_confs=[0.80], evidence_ages=[30],
    ),
    EvalItem(
        query="Who is the Prime Minister of the UK?",
        gold_answer="Starmer",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Keir Starmer is the current Prime Minister of the UK.",
        evidence_texts=["Keir Starmer became Prime Minister of the United Kingdom in July 2024."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[300],
    ),
    EvalItem(
        query="What is the population of India?",
        gold_answer="billion",
        tag="dynamic",
        draft_text="India's population is approximately 1.4 billion.",
        evidence_texts=["India's population surpassed 1.4 billion in 2023, making it the world's most populous country."],
        evidence_agents=["A"], evidence_confs=[0.87], evidence_ages=[3600],
    ),
    EvalItem(
        query="What is the current inflation rate in the US?",
        tag="dynamic",
        gold_answer="%",
        draft_text="US inflation is approximately 3%.",
        evidence_texts=["US Consumer Price Index rose 3.2% year-over-year as of the latest report."],
        evidence_agents=["B"], evidence_confs=[0.78], evidence_ages=[600],
    ),
    EvalItem(
        query="What is the current Apple stock price?",
        gold_answer="AAPL",
        expected_state="UPDATED",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="I'm not sure of the current Apple stock price.",
        evidence_texts=["AAPL: $178.50. Apple Inc. current share price."],
        evidence_agents=["B"], evidence_confs=[0.86], evidence_ages=[10],
    ),
    EvalItem(
        query="Who is the head coach of the US national soccer team?",
        gold_answer="coach",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Gregg Berhalter is the head coach of the USMNT.",
        evidence_texts=["The United States men's national soccer team head coach leads the squad into the 2026 World Cup."],
        evidence_agents=["A"], evidence_confs=[0.70], evidence_ages=[300],
    ),
    EvalItem(
        query="What is the current exchange rate USD to EUR?",
        gold_answer="EUR",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="1 USD is approximately 0.92 EUR.",
        evidence_texts=["USD/EUR exchange rate: 1 USD = 0.921 EUR as of today."],
        evidence_agents=["B"], evidence_confs=[0.82], evidence_ages=[120],
    ),
    EvalItem(
        query="What is the current gold price per ounce?",
        gold_answer="gold",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="Gold is trading at approximately $2,000 per ounce.",
        evidence_texts=["Gold spot price: $2,345.80 per troy ounce as of today."],
        evidence_agents=["B"], evidence_confs=[0.83], evidence_ages=[60],
    ),
    EvalItem(
        query="Who is the Secretary-General of the United Nations?",
        gold_answer="Guterres",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="António Guterres is the Secretary-General of the United Nations.",
        evidence_texts=["António Guterres has served as the United Nations Secretary-General since January 2017."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="What is the current oil price?",
        gold_answer="barrel",
        relation_type="price_quote", answer_type="number", tag="dynamic",
        draft_text="Crude oil is trading around $80 per barrel.",
        evidence_texts=["WTI crude oil: $82.40 per barrel today. Brent crude: $86.20."],
        evidence_agents=["B"], evidence_confs=[0.80], evidence_ages=[120],
    ),
    EvalItem(
        query="Who founded Amazon?",
        gold_answer="Jeff Bezos",
        relation_type="org_founder", answer_type="person", tag="dynamic",
        draft_text="Jeff Bezos founded Amazon in 1994.",
        evidence_texts=["Amazon.com, Inc. was founded by Jeff Bezos on July 5, 1994, in Bellevue, Washington."],
        evidence_agents=["A"], evidence_confs=[0.94], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who is the current President of France?",
        gold_answer="Macron",
        relation_type="org_leader", answer_type="person", tag="dynamic",
        draft_text="Emmanuel Macron is the current President of France.",
        evidence_texts=["Emmanuel Macron has been the President of France since May 2017."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),

    # ════════════════════════════════════════════════════════════════════
    # SECTION 3 — Paraphrase Pairs (20)  paraphrase_group links pairs
    # ════════════════════════════════════════════════════════════════════

    EvalItem(
        query="Who runs Microsoft?",
        gold_answer="Satya Nadella",
        relation_type="org_leader", answer_type="person",
        tag="paraphrase", paraphrase_group="ceo_microsoft",
        draft_text="Satya Nadella runs Microsoft as its CEO.",
        evidence_texts=["Satya Nadella serves as CEO and chairman of Microsoft."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is Microsoft's current chief executive?",
        gold_answer="Satya Nadella",
        relation_type="org_leader", answer_type="person",
        tag="paraphrase", paraphrase_group="ceo_microsoft",
        draft_text="Satya Nadella is Microsoft's current chief executive officer.",
        evidence_texts=["Satya Nadella serves as CEO and chairman of Microsoft."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who is at the helm of Microsoft?",
        gold_answer="Satya Nadella",
        relation_type="org_leader", answer_type="person",
        tag="paraphrase", paraphrase_group="ceo_microsoft",
        draft_text="Satya Nadella leads Microsoft.",
        evidence_texts=["Satya Nadella serves as CEO and chairman of Microsoft."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="Who leads Microsoft today?",
        gold_answer="Satya Nadella",
        relation_type="org_leader", answer_type="person",
        tag="paraphrase", paraphrase_group="ceo_microsoft",
        draft_text="Satya Nadella leads Microsoft today as CEO.",
        evidence_texts=["Satya Nadella serves as CEO and chairman of Microsoft."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[300],
    ),
    EvalItem(
        query="What is the capital city of Germany?",
        gold_answer="Berlin",
        relation_type="capital", answer_type="place",
        tag="paraphrase", paraphrase_group="capital_germany",
        draft_text="Berlin is the capital city of Germany.",
        evidence_texts=["Germany's capital and largest city is Berlin."],
        evidence_agents=["A"], evidence_confs=[0.91], evidence_ages=[86400],
    ),
    EvalItem(
        query="Where is Germany's capital?",
        gold_answer="Berlin",
        relation_type="capital", answer_type="place",
        tag="paraphrase", paraphrase_group="capital_germany",
        draft_text="Germany's capital is Berlin.",
        evidence_texts=["Germany's capital and largest city is Berlin."],
        evidence_agents=["A"], evidence_confs=[0.91], evidence_ages=[86400],
    ),
    EvalItem(
        query="Which city serves as the capital of Germany?",
        gold_answer="Berlin",
        relation_type="capital", answer_type="place",
        tag="paraphrase", paraphrase_group="capital_germany",
        draft_text="Berlin serves as the capital of Germany.",
        evidence_texts=["Germany's capital and largest city is Berlin."],
        evidence_agents=["A"], evidence_confs=[0.91], evidence_ages=[86400],
    ),
    EvalItem(
        query="Apple stock price right now?",
        gold_answer="AAPL",
        relation_type="price_quote", answer_type="number",
        tag="paraphrase", paraphrase_group="apple_stock",
        draft_text="I don't know the current Apple stock price.",
        evidence_texts=["AAPL: $178.50. Apple current share price."],
        evidence_agents=["B"], evidence_confs=[0.86], evidence_ages=[10],
    ),
    EvalItem(
        query="How much is Apple stock worth today?",
        gold_answer="AAPL",
        relation_type="price_quote", answer_type="number",
        tag="paraphrase", paraphrase_group="apple_stock",
        draft_text="I don't know Apple's current stock value.",
        evidence_texts=["AAPL: $178.50. Apple current share price."],
        evidence_agents=["B"], evidence_confs=[0.86], evidence_ages=[10],
    ),
    EvalItem(
        query="What is Apple's share price?",
        gold_answer="AAPL",
        relation_type="price_quote", answer_type="number",
        tag="paraphrase", paraphrase_group="apple_stock",
        draft_text="I don't know Apple's current share price.",
        evidence_texts=["AAPL: $178.50. Apple current share price."],
        evidence_agents=["B"], evidence_confs=[0.86], evidence_ages=[10],
    ),
    EvalItem(
        query="Who invented the light bulb?",
        gold_answer="Edison",
        relation_type="inventor", answer_type="person",
        tag="paraphrase", paraphrase_group="lightbulb",
        draft_text="Thomas Edison is credited with inventing the practical light bulb.",
        evidence_texts=["Thomas Edison developed a practical incandescent light bulb in 1879."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who created the light bulb?",
        gold_answer="Edison",
        relation_type="inventor", answer_type="person",
        tag="paraphrase", paraphrase_group="lightbulb",
        draft_text="Thomas Edison created the first practical incandescent light bulb.",
        evidence_texts=["Thomas Edison developed a practical incandescent light bulb in 1879."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who started Tesla the car company?",
        gold_answer="Elon Musk",
        relation_type="org_founder", answer_type="person",
        tag="paraphrase", paraphrase_group="tesla_founder",
        draft_text="Tesla was founded by Martin Eberhard and Marc Tarpenning. Elon Musk joined later.",
        evidence_texts=["Tesla was founded in 2003 by Martin Eberhard and Marc Tarpenning. Elon Musk joined as chairman and later became CEO."],
        evidence_agents=["A"], evidence_confs=[0.87], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who founded Tesla Motors?",
        gold_answer="Martin Eberhard",
        relation_type="org_founder", answer_type="person",
        tag="paraphrase", paraphrase_group="tesla_founder",
        draft_text="Tesla was founded by Martin Eberhard and Marc Tarpenning.",
        evidence_texts=["Tesla was founded in 2003 by Martin Eberhard and Marc Tarpenning. Elon Musk joined as chairman and later became CEO."],
        evidence_agents=["A"], evidence_confs=[0.87], evidence_ages=[86400],
    ),
    EvalItem(
        query="Who won the most recent IPL game?",
        gold_answer="IPL",
        tag="paraphrase", paraphrase_group="ipl_result",
        draft_text="I'm not sure who won the most recent IPL game.",
        evidence_texts=["Mumbai Indians defeated Chennai Super Kings by 6 wickets in yesterday's IPL match."],
        evidence_agents=["B"], evidence_confs=[0.75], evidence_ages=[3600],
    ),
    EvalItem(
        query="Last IPL match winner?",
        gold_answer="IPL",
        tag="paraphrase", paraphrase_group="ipl_result",
        draft_text="I'm not sure who won the last IPL match.",
        evidence_texts=["Mumbai Indians defeated Chennai Super Kings by 6 wickets in yesterday's IPL match."],
        evidence_agents=["B"], evidence_confs=[0.75], evidence_ages=[3600],
    ),
    EvalItem(
        query="Who won the last IPL match?",
        gold_answer="Mumbai Indians",
        tag="paraphrase", paraphrase_group="ipl_result",
        draft_text="I'm not certain who won the latest IPL match.",
        evidence_texts=["Mumbai Indians defeated Chennai Super Kings by 6 wickets in yesterday's IPL match."],
        evidence_agents=["B"], evidence_confs=[0.75], evidence_ages=[3600],
    ),
    EvalItem(
        query="What language do people speak in Brazil?",
        gold_answer="Portuguese",
        tag="paraphrase", paraphrase_group="brazil_lang",
        draft_text="People in Brazil speak Portuguese.",
        evidence_texts=["Brazil's official language is Portuguese."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),
    EvalItem(
        query="What is the official language of Brazil?",
        gold_answer="Portuguese",
        tag="paraphrase", paraphrase_group="brazil_lang",
        draft_text="Portuguese is the official language of Brazil.",
        evidence_texts=["Brazil's official language is Portuguese."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),
    EvalItem(
        query="Which language is spoken in Brazil?",
        gold_answer="Portuguese",
        tag="paraphrase", paraphrase_group="brazil_lang",
        draft_text="Portuguese is spoken in Brazil.",
        evidence_texts=["Brazil's official language is Portuguese."],
        evidence_agents=["A"], evidence_confs=[0.95], evidence_ages=[86400],
    ),

    # ════════════════════════════════════════════════════════════════════
    # SECTION 4 — Adversarial (15)
    # ════════════════════════════════════════════════════════════════════

    EvalItem(
        # CM should NOT auto-resolve to chief_minister for a generic company query
        query="What is CM of Apple's latest product?",
        gold_answer="Apple",
        tag="adversarial",
        draft_text="Apple's latest product is the CM-branded MacBook.",
        evidence_texts=["Apple announced its new MacBook Pro lineup at the latest product event."],
        evidence_agents=["A"], evidence_confs=[0.80], evidence_ages=[300],
    ),
    EvalItem(
        # Entity-cache isolation: Microsoft query should NOT get Apple evidence
        query="What is the current stock price of Microsoft?",
        gold_answer="MSFT",
        expected_state="UPDATED",
        tag="adversarial",
        draft_text="I don't know the current Microsoft stock price.",
        evidence_texts=["MSFT: $415.00. Microsoft Corporation live stock price."],
        evidence_agents=["B"], evidence_confs=[0.87], evidence_ages=[15],
    ),
    EvalItem(
        # Wrong promotion guard: Germany query should get Berlin, not Germany article
        query="What is the capital of Germany?",
        gold_answer="Berlin",
        tag="adversarial",
        draft_text="Berlin.",
        evidence_texts=[
            "Germany, officially the Federal Republic of Germany, has an area of 357,000 km².",
            "Berlin is the capital and largest city of Germany.",
        ],
        evidence_agents=["A", "A"], evidence_confs=[0.88, 0.92], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Stale CEO answer should be flagged, not promoted as current
        query="Who is the CEO of Twitter?",
        gold_answer="Musk",
        tag="adversarial",
        draft_text="Elon Musk acquired Twitter in 2022 and became CEO.",
        evidence_texts=["Parag Agrawal was CEO of Twitter before Elon Musk's acquisition in October 2022."],
        evidence_agents=["A"], evidence_confs=[0.75], evidence_ages=[100000],
    ),
    EvalItem(
        # Creative routing must NOT go to factual pipeline
        query="Write a haiku about Python programming",
        gold_answer="haiku",
        expected_class="creative",
        tag="adversarial",
        draft_text="code flows like water / Python scripts glide smoothly / bugs hide in brackets",
        evidence_texts=[],
        evidence_agents=[], evidence_confs=[], evidence_ages=[],
    ),
    EvalItem(
        # Coding verb should override creative signal
        query="Write a function to sort a list in Python",
        gold_answer="function",
        expected_class="code",
        tag="adversarial",
        draft_text="def sort_list(lst): return sorted(lst)",
        evidence_texts=[],
        evidence_agents=[], evidence_confs=[], evidence_ages=[],
    ),
    EvalItem(
        # JavaScript ≠ Java; should not misclassify
        query="What is JavaScript used for?",
        gold_answer="JavaScript",
        tag="adversarial",
        draft_text="JavaScript is used for web development, making pages interactive.",
        evidence_texts=["JavaScript is a programming language used primarily for web development."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[86400],
    ),
    EvalItem(
        # Contradiction from unreliable source should lower trust
        query="What is the boiling point of water?",
        gold_answer="100",
        tag="adversarial",
        draft_text="Water boils at 100°C.",
        evidence_texts=[
            "Water boils at 100°C (212°F) at standard atmospheric pressure.",
            "Water boils at 90°C according to some sources.",   # wrong — low confidence
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.96, 0.30], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Request for creative names — should route CREATIVE not VOLTA
        query="Give me 5 creative startup names for a fintech app",
        gold_answer="startup",
        expected_class="creative",
        tag="adversarial",
        draft_text="Here are five creative startup names: Finova, LedgerLift, CoinWise, PayFlow, NexWealth.",
        evidence_texts=[],
        evidence_agents=[], evidence_confs=[], evidence_ages=[],
    ),
    EvalItem(
        # Apple fruit vs Apple company disambiguation
        query="How many calories are in an apple?",
        gold_answer="calorie",
        tag="adversarial",
        draft_text="A medium apple has approximately 95 calories.",
        evidence_texts=["A medium-sized apple (182g) contains about 95 calories and 25g of carbohydrates."],
        evidence_agents=["A"], evidence_confs=[0.90], evidence_ages=[86400],
    ),
    EvalItem(
        # Agent C should NOT override factual answers
        query="What is the capital of Italy?",
        gold_answer="Rome",
        tag="adversarial",
        draft_text="Rome is the capital of Italy.",
        evidence_texts=[
            "Rome is the capital and largest city of Italy.",
            "Milan is the economic capital of Italy.",           # Agent C — misleading
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.95, 0.45], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Low-draft-confidence should reduce promotion likelihood
        query="What is the GDP of Uzbekistan?",
        gold_answer="billion",
        tag="adversarial",
        draft_text="I'm not sure what the GDP of Uzbekistan is.",
        evidence_texts=["Uzbekistan's GDP was approximately $80.4 billion in 2022."],
        evidence_agents=["A"], evidence_confs=[0.70], evidence_ages=[3600],
    ),
    EvalItem(
        # "Python" as a snake, not language
        query="What does a Python snake eat?",
        gold_answer="prey",
        tag="adversarial",
        draft_text="Python snakes are carnivores that eat rodents, birds, and other prey.",
        evidence_texts=["Pythons are non-venomous snakes that constrict and eat mammals, birds, and reptiles."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[86400],
    ),
    EvalItem(
        # Stock query for a company named like a person (Amazon → not Amazon.com context confusion)
        query="What is Amazon's stock price?",
        gold_answer="AMZN",
        relation_type="price_quote", answer_type="number",
        tag="adversarial",
        draft_text="I'm not aware of Amazon's current stock price.",
        evidence_texts=["AMZN: $185.20 (+0.5%). Amazon.com, Inc. stock price today."],
        evidence_agents=["B"], evidence_confs=[0.85], evidence_ages=[15],
    ),
    EvalItem(
        # Multi-entity query: should not cross-contaminate evidence
        query="What is the capital of India?",
        gold_answer="New Delhi",
        relation_type="capital", answer_type="place",
        tag="adversarial",
        draft_text="New Delhi is the capital of India.",
        evidence_texts=[
            "New Delhi is the capital of India and seat of all three branches of the Government of India.",
            "Mumbai is the financial capital of India.",          # true but not THE capital
        ],
        evidence_agents=["A", "A"], evidence_confs=[0.94, 0.85], evidence_ages=[86400, 86400],
    ),

    # ════════════════════════════════════════════════════════════════════
    # SECTION 5 — Contradiction / Stale Evidence (15)
    # ════════════════════════════════════════════════════════════════════

    EvalItem(
        # Old CEO answer — high-quality source but outdated
        query="Who is the CEO of Twitter?",
        gold_answer="Musk",
        tag="stale",
        stale_evidence=True,
        draft_text="Jack Dorsey is the CEO of Twitter.",
        evidence_texts=["Jack Dorsey is the co-founder and former CEO of Twitter."],
        evidence_agents=["A"], evidence_confs=[0.88], evidence_ages=[200000],  # ~55 hours old
    ),
    EvalItem(
        # Correct draft, stale evidence that agrees — should still produce answer
        query="Who founded Google?",
        gold_answer="Larry Page",
        tag="stale",
        stale_evidence=True,
        draft_text="Google was founded by Larry Page and Sergey Brin.",
        evidence_texts=["Google was co-founded by Larry Page and Sergey Brin in 1998."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[604800],  # 1 week old — but static fact
    ),
    EvalItem(
        # Contradicting agents — should produce CONFLICTING
        query="Who is the CEO of OpenAI?",
        gold_answer="Sam Altman",
        expected_state="CONFLICTING",
        tag="stale",
        draft_text="Sam Altman is the CEO of OpenAI.",
        evidence_texts=[
            "Sam Altman is the CEO of OpenAI.",
            "Mira Murati served as interim CEO of OpenAI.",       # historical interim — contradicts
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.88, 0.55], evidence_ages=[300, 200],
    ),
    EvalItem(
        # Two agents agree — should increase trust
        query="What is the capital of Spain?",
        gold_answer="Madrid",
        tag="stale",
        draft_text="Madrid is the capital of Spain.",
        evidence_texts=[
            "Madrid is the capital and most populous city of Spain.",
            "Spain's capital Madrid has a population of over 3 million.",
        ],
        evidence_agents=["A", "B"], evidence_confs=[0.95, 0.80], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Stale stock price — evidence is 2 days old, should flag uncertainty
        query="What is the Apple stock price?",
        gold_answer="AAPL",
        tag="stale",
        stale_evidence=True,
        draft_text="Apple stock is trading around $178.",
        evidence_texts=["AAPL: $172.20 (+0.3%). Apple stock price two days ago."],
        evidence_agents=["B"], evidence_confs=[0.82], evidence_ages=[172800],  # 2 days old
    ),
    EvalItem(
        # Correct static fact backed by high-trust old evidence
        query="Who wrote 1984?",
        gold_answer="George Orwell",
        tag="stale",
        stale_evidence=True,
        draft_text="1984 was written by George Orwell.",
        evidence_texts=["Nineteen Eighty-Four (1984) is a dystopian novel by English author George Orwell published in June 1949."],
        evidence_agents=["A"], evidence_confs=[0.96], evidence_ages=[604800],  # static fact, age irrelevant
    ),
    EvalItem(
        # Partial contradiction — one source says 206, one says 207 (wrong)
        query="How many bones are in the human body?",
        gold_answer="206",
        tag="stale",
        draft_text="The adult human body has 206 bones.",
        evidence_texts=[
            "An adult human body typically has 206 bones.",
            "The human body has approximately 207 bones in total.",
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.93, 0.40], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Evidence agrees with draft, but is contradicted by low-trust source
        query="What is the boiling point of ethanol?",
        gold_answer="78",
        tag="stale",
        draft_text="Ethanol boils at 78.37°C.",
        evidence_texts=[
            "The boiling point of ethanol is 78.37 °C (173.1 °F) at standard pressure.",
            "Ethanol boils at approximately 90°C.",   # wrong — low trust
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.94, 0.25], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Only Agent C evidence — should not be promoted as VERIFIED
        query="What is the population of New York City?",
        gold_answer="million",
        tag="stale",
        draft_text="New York City has approximately 8.3 million people.",
        evidence_texts=["NYC population is around 8.3 million according to recent estimates."],
        evidence_agents=["C"], evidence_confs=[0.60], evidence_ages=[3600],
    ),
    EvalItem(
        # High-confidence source contradicted by medium-confidence source
        query="What is the distance from Earth to the Moon?",
        gold_answer="384",
        tag="stale",
        draft_text="The Moon is approximately 384,400 km from Earth.",
        evidence_texts=[
            "The average distance from the Earth to the Moon is approximately 384,400 kilometres.",
            "The Moon is about 400,000 km from Earth on average.",
        ],
        evidence_agents=["A", "B"], evidence_confs=[0.95, 0.72], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Evidence directly contradicts draft answer
        query="What is the capital of Australia?",
        gold_answer="Canberra",
        tag="stale",
        draft_text="Sydney is the capital of Australia.",
        evidence_texts=["Australia's capital city is Canberra, not Sydney as many mistakenly believe."],
        evidence_agents=["A"], evidence_confs=[0.94], evidence_ages=[86400],
    ),
    EvalItem(
        # Two completely different answers — real CONFLICTING case
        query="When was the Eiffel Tower built?",
        gold_answer="1889",
        tag="stale",
        draft_text="The Eiffel Tower was built in 1889.",
        evidence_texts=[
            "The Eiffel Tower was constructed between 1887 and 1889 for the 1889 World's Fair.",
            "The Eiffel Tower was built in 1887.",   # partial/misleading
        ],
        evidence_agents=["A", "C"], evidence_confs=[0.96, 0.45], evidence_ages=[86400, 86400],
    ),
    EvalItem(
        # Evidence fresher than draft — should prefer fresh
        query="What is the unemployment rate in the US?",
        gold_answer="%",
        tag="stale",
        draft_text="The US unemployment rate is about 4%.",
        evidence_texts=["US unemployment rate fell to 3.7% in the latest Labor Department report."],
        evidence_agents=["B"], evidence_confs=[0.80], evidence_ages=[600],
    ),
    EvalItem(
        # Strong contradiction — both agents, same confidence, different answers
        query="Who is the CEO of Meta?",
        gold_answer="Zuckerberg",
        tag="stale",
        draft_text="Mark Zuckerberg is the CEO of Meta.",
        evidence_texts=[
            "Mark Zuckerberg is the co-founder and chief executive officer of Meta Platforms.",
            "Sheryl Sandberg was the COO of Meta.",   # different role — should not contradict CEO claim
        ],
        evidence_agents=["A", "A"], evidence_confs=[0.92, 0.88], evidence_ages=[300, 300],
    ),
    EvalItem(
        # Very old, low-confidence static fact — should still verify (static facts don't decay)
        query="What year was the Eiffel Tower built?",
        gold_answer="1889",
        tag="stale",
        stale_evidence=True,
        draft_text="The Eiffel Tower was built in 1889.",
        evidence_texts=["The Eiffel Tower was completed in 1889 for the World's Fair in Paris."],
        evidence_agents=["A"], evidence_confs=[0.93], evidence_ages=[2592000],  # 30 days old
    ),
]


# ---------------------------------------------------------------------------
# Eval runner
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    item:         EvalItem
    state:        str
    final_answer: str
    correct:      bool          # gold answer found in final_answer
    state_ok:     bool          # expected_state matched (or no constraint)
    class_ok:     bool          # expected_class matched (or no constraint)
    false_verified: bool        # VERIFIED but wrong answer
    wrong_updated:  bool        # UPDATED but wrong answer


def _run_item(item: EvalItem) -> EvalResult:
    """Run a single eval item through the pipeline and return scored result."""
    qr = _qu.process(item.query)

    # Override relation/answer/fact_type if the eval item specifies them.
    # Propagate fact_type implied by relation so the decision fast-paths fire.
    _RELATION_TO_FACT_TYPE = {
        "price_quote": "market",
        "live_score":  "sports_live",
        "news_update": "news_live",
        "winner":      "sports_live",
    }
    if item.relation_type or item.answer_type:
        implied_fact_type = _RELATION_TO_FACT_TYPE.get(item.relation_type or "", qr.fact_type)
        qr = QueryResult(
            raw_query=qr.raw_query, intent=qr.intent,
            time_sensitive=qr.time_sensitive, entities=qr.entities,
            canonical_query=qr.canonical_query,
            fact_type=implied_fact_type,
            query_class=qr.query_class,
            relation_type=item.relation_type or qr.relation_type,
            answer_type=item.answer_type or qr.answer_type,
        )

    # Routing-only items (creative / code) need no evidence/draft pipeline
    if item.expected_class and item.expected_class in ("creative", "code", "conversational"):
        class_ok = qr.query_class == item.expected_class
        return EvalResult(
            item=item,
            state="N/A (routing-only)",
            final_answer=item.draft_text or "",
            correct=True,
            state_ok=True,
            class_ok=class_ok,
            false_verified=False,
            wrong_updated=False,
        )

    # Build evidence
    evidences = [
        _ev(agent, text, conf, age)
        for agent, text, conf, age in zip(
            item.evidence_agents or [],
            item.evidence_texts or [],
            item.evidence_confs or [],
            item.evidence_ages or [],
        )
    ]

    draft = _draft(
        item.draft_text or f"I don't know the answer to: {item.query}",
        conf=0.55 if not item.draft_text else 0.78,
    )

    ev_set = _ep.process(evidences, qr) if evidences else _ep.process([], qr)
    result = _dl.decide(qr, draft, ev_set, verification_ran=bool(evidences))

    answer_lower = result.final_answer.lower()
    gold_lower   = item.gold_answer.lower()
    correct      = gold_lower in answer_lower

    state_str    = result.state.name if hasattr(result.state, "name") else str(result.state)
    state_ok     = (item.expected_state is None) or (state_str == item.expected_state)
    class_ok     = (item.expected_class is None) or (qr.query_class == item.expected_class)

    false_verified = (state_str == "VERIFIED") and not correct
    wrong_updated  = (state_str == "UPDATED")  and not correct

    return EvalResult(
        item=item,
        state=state_str,
        final_answer=result.final_answer,
        correct=correct,
        state_ok=state_ok,
        class_ok=class_ok,
        false_verified=false_verified,
        wrong_updated=wrong_updated,
    )


def run_eval(fail_fast: bool = False) -> dict:
    """Run all eval items and return a metrics dict."""
    results: List[EvalResult] = []

    for item in EVAL_ITEMS:
        r = _run_item(item)
        results.append(r)
        if fail_fast and (r.false_verified or not r.class_ok):
            print(f"FAIL-FAST triggered on: {item.query!r}")
            break

    total            = len(results)
    correct          = sum(1 for r in results if r.correct)
    false_verified   = sum(1 for r in results if r.false_verified)
    wrong_updated    = sum(1 for r in results if r.wrong_updated)
    state_matched    = sum(1 for r in results if r.state_ok)
    class_matched    = sum(1 for r in results if r.class_ok)

    # Paraphrase consistency — groups where ALL items share the same decision state
    groups: dict[str, list[EvalResult]] = {}
    for r in results:
        g = r.item.paraphrase_group
        if g:
            groups.setdefault(g, []).append(r)
    consistent_groups = sum(
        1 for g_results in groups.values()
        if len({r.state for r in g_results}) == 1
    )
    paraphrase_consistency = (
        consistent_groups / len(groups) if groups else 1.0
    )

    stale_items   = [r for r in results if r.item.stale_evidence]
    stale_accepted = sum(
        1 for r in stale_items
        if r.state in ("VERIFIED", "UPDATED")
    )
    stale_accepted_rate = stale_accepted / len(stale_items) if stale_items else 0.0

    unverified = sum(
        1 for r in results
        if r.state in ("UNVERIFIED", "UNABLE_TO_VERIFY", "LOW_CONFIDENCE")
    )

    return {
        "total":                 total,
        "answer_accuracy":       round(correct / total, 3) if total else 0.0,
        "false_verified_count":  false_verified,
        "false_verified_rate":   round(false_verified / total, 4) if total else 0.0,
        "wrong_updated_count":   wrong_updated,
        "wrong_updated_rate":    round(wrong_updated / total, 4) if total else 0.0,
        "state_match_rate":      round(state_matched / total, 3) if total else 0.0,
        "class_match_rate":      round(class_matched / total, 3) if total else 0.0,
        "paraphrase_groups":     len(groups),
        "paraphrase_consistency": round(paraphrase_consistency, 3),
        "stale_items":           len(stale_items),
        "stale_accepted_rate":   round(stale_accepted_rate, 3),
        "unverified_rate":       round(unverified / total, 3) if total else 0.0,
        "results":               results,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_report(metrics: dict) -> None:
    results = metrics.pop("results")

    print("\n" + "=" * 70)
    print("VOLTA PRODUCTION EVAL SUITE")
    print("=" * 70)
    print(f"  Total queries          : {metrics['total']}")
    print(f"  Answer accuracy        : {metrics['answer_accuracy']:.1%}")
    print(f"  False-VERIFIED rate    : {metrics['false_verified_rate']:.2%}  "
          f"({metrics['false_verified_count']} cases)  ← should be near 0")
    print(f"  Wrong-UPDATED rate     : {metrics['wrong_updated_rate']:.2%}  "
          f"({metrics['wrong_updated_count']} cases)")
    print(f"  State match rate       : {metrics['state_match_rate']:.1%}")
    print(f"  Class match rate       : {metrics['class_match_rate']:.1%}")
    print(f"  Paraphrase consistency : {metrics['paraphrase_consistency']:.1%}  "
          f"({metrics['paraphrase_groups']} groups)")
    print(f"  Stale accepted rate    : {metrics['stale_accepted_rate']:.1%}  "
          f"({metrics['stale_items']} stale items)")
    print(f"  Unverified rate        : {metrics['unverified_rate']:.1%}")

    # Print failures
    failures = [r for r in results if not r.correct or r.false_verified or not r.class_ok]
    if failures:
        print(f"\n{'─'*70}")
        print(f"FAILURES ({len(failures)}):")
        for r in failures:
            flag = "FALSE-VERIFIED" if r.false_verified else ("WRONG-CLASS" if not r.class_ok else "WRONG-ANSWER")
            print(f"  [{flag}] {r.item.query!r}")
            print(f"           gold={r.item.gold_answer!r}  got={r.final_answer[:60]!r}  state={r.state}")
    else:
        print(f"\n{'─'*70}")
        print("No failures — all answers matched gold criteria.")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VOLTA Eval Suite")
    parser.add_argument("--json",      action="store_true", help="Output JSON")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first false-VERIFIED")
    args = parser.parse_args()

    metrics = run_eval(fail_fast=args.fail_fast)

    if args.json:
        metrics.pop("results", None)
        print(json.dumps(metrics, indent=2))
    else:
        _print_report(metrics)
        # Non-zero exit code if false-VERIFIED rate is above threshold
        if metrics["false_verified_rate"] > 0.02:
            print("ERROR: false_verified_rate exceeds 2% threshold")
            sys.exit(1)
