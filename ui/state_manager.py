"""
UI State Manager
─────────────────
Manages the lifecycle of the UI representation of an answer.

States
  CHECKING   → initial (answer is being generated / verified)
  VERIFIED   → draft confirmed by evidence
  UPDATED    → draft corrected by evidence (patch applied)
  CONFLICTING→ evidence conflicts; showing draft with warning
  LOW_CONFIDENCE → verification failed and the draft is too weak to trust
  UNVERIFIED → verification skipped; draft shown as-is
  UNABLE     → verification ran but returned no usable evidence

Contradiction handling:
  UPDATED path uses span-level patching where possible,
  not full replacement — preserves user trust by showing
  what changed rather than silently rewriting the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from utils.models import DecisionResult, DecisionState, DraftAnswer, UIState
from utils.logging import get_logger

logger = get_logger("ui.state_manager")


# ANSI colour helpers (degrade gracefully in non-TTY)
import sys
_TTY = sys.stdout.isatty()

def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text

def _green(t):  return _c(t, "32")
def _yellow(t): return _c(t, "33")
def _red(t):    return _c(t, "31")
def _blue(t):   return _c(t, "34")
def _bold(t):   return _c(t, "1")
def _dim(t):    return _c(t, "2")


@dataclass
class UIOutput:
    state: UIState
    displayed_answer: str
    badge: str                          # e.g. "✓ Verified"
    patch_note: Optional[str] = None    # shown when answer was updated
    conflict_note: Optional[str] = None
    source_line: Optional[str] = None
    evidence_lines: List[str] = field(default_factory=list)
    contradiction_lines: List[str] = field(default_factory=list)
    trust_bar: str = ""

    def render(self) -> str:
        """Produce a formatted console representation."""
        lines: List[str] = []
        lines.append(_bold(f"\n  {self.badge}"))
        lines.append(f"  {self.displayed_answer}")

        if self.patch_note:
            lines.append(_yellow(f"  ⚠  {self.patch_note}"))
        if self.conflict_note:
            lines.append(_red(f"  ✗  {self.conflict_note}"))
        if self.source_line:
            lines.append(_dim(f"  📚 Source: {self.source_line}"))
        for evidence in self.evidence_lines:
            lines.append(_dim(f"  Evidence: {evidence}"))
        for conflict in self.contradiction_lines:
            lines.append(_dim(f"  Conflict: {conflict}"))
        if self.trust_bar:
            lines.append(_dim(f"  {self.trust_bar}"))

        return "\n".join(lines)


class UIStateManager:

    def initial_state(self, draft: DraftAnswer) -> UIOutput:
        """
        Called immediately after draft generation — before verification
        completes (SPECULATIVE path) or as the final state (SKIP path).
        """
        logger.debug("UI: emitting initial CHECKING state")
        return UIOutput(
            state            = UIState.CHECKING,
            displayed_answer = draft.text,
            badge            = "⏳ Checking...",
            trust_bar        = self._trust_bar(draft.sequence_confidence),
        )

    def resolve(self, decision: DecisionResult) -> UIOutput:
        """
        Called when the Decision Layer has produced a final DecisionResult.
        Returns the final UIOutput to display.
        """
        state = decision.state
        logger.info(f"UI: resolving state → {state.value}")

        source = (
            decision.evidence_used[0].source
            if decision.evidence_used else None
        )

        if state == DecisionState.VERIFIED:
            return UIOutput(
                state            = UIState.VERIFIED,
                displayed_answer = decision.final_answer,
                badge            = _green("✓ Verified"),
                source_line      = source,
                evidence_lines   = self._format_highlights(decision.evidence_highlights),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.UPDATED:
            patch_note = self._build_patch_note(decision)
            return UIOutput(
                state            = UIState.UPDATED,
                displayed_answer = decision.final_answer,
                badge            = _yellow("✏  Updated"),
                patch_note       = patch_note,
                source_line      = source,
                evidence_lines   = self._format_highlights(decision.evidence_highlights),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.CONFLICTING:
            return UIOutput(
                state            = UIState.CONFLICTING,
                displayed_answer = decision.final_answer,
                badge            = _red("⚡ Conflicting sources"),
                conflict_note    = decision.conflict_reason or "Sources disagree",
                source_line      = source,
                evidence_lines   = self._format_highlights(decision.evidence_highlights),
                contradiction_lines = self._format_highlights(decision.conflict_highlights),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.LOW_CONFIDENCE:
            return UIOutput(
                state            = UIState.LOW_CONFIDENCE,
                displayed_answer = decision.final_answer,
                badge            = _yellow("⚠ Low confidence — not verified"),
                # Surface the downgrade reason so users know why VOLTA pulled back.
                conflict_note    = decision.warning_note or "Verification failed and the draft confidence was too low",
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.UNABLE_TO_VERIFY:
            return UIOutput(
                state            = UIState.UNABLE,
                displayed_answer = decision.final_answer,
                badge            = _yellow("? Unable to verify"),
                # Prefer the concrete fail-safe reason when verification degraded mid-flight.
                conflict_note    = decision.warning_note or "No usable evidence found for this query",
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.STALE_UNVERIFIED:
            return UIOutput(
                state            = UIState.STALE_UNVERIFIED,
                displayed_answer = decision.final_answer,
                badge            = _yellow("⚠ Stale — unverified"),
                # Surface the staleness warning prominently so users know this
                # isn't merely "no evidence found" but "likely outdated answer".
                conflict_note    = (
                    decision.warning_note
                    or "This answer may be outdated — verification could not confirm the current state"
                ),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.SPECULATIVE:
            return UIOutput(
                state            = UIState.SPECULATIVE,
                displayed_answer = decision.final_answer,
                badge            = _blue("≈ Speculative"),
                patch_note       = decision.warning_note,
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.REASONING_SHOWN:
            return UIOutput(
                state            = UIState.REASONING_SHOWN,
                displayed_answer = decision.final_answer,
                badge            = _blue("∴ Reasoned"),
                patch_note       = decision.warning_note,
                source_line      = source,
                evidence_lines   = self._format_highlights(decision.evidence_highlights),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.GUIDELINE_ALIGNED:
            return UIOutput(
                state            = UIState.GUIDELINE_ALIGNED,
                displayed_answer = decision.final_answer,
                badge            = _green("✓ Guideline aligned"),
                source_line      = source,
                evidence_lines   = self._format_highlights(decision.evidence_highlights),
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.GENERATED:
            return UIOutput(
                state            = UIState.GENERATED,
                displayed_answer = decision.final_answer,
                badge            = _blue("✦ Generated"),
                patch_note       = decision.warning_note,
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.COMMUNITY_PENDING:
            return UIOutput(
                state            = UIState.COMMUNITY_PENDING,
                displayed_answer = decision.final_answer,
                badge            = _blue("… Community pending"),
                patch_note       = decision.warning_note,
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        if state == DecisionState.COMMUNITY_VERIFIED:
            return UIOutput(
                state            = UIState.COMMUNITY_VERIFIED,
                displayed_answer = decision.final_answer,
                badge            = _green("✓ Community verified"),
                patch_note       = decision.warning_note,
                trust_bar        = self._trust_bar(decision.trust_score),
            )

        # UNVERIFIED
        return UIOutput(
            state            = UIState.UNVERIFIED,
            displayed_answer = decision.final_answer,
            badge            = _dim("— Unverified"),
            patch_note       = decision.warning_note,
            trust_bar        = self._trust_bar(decision.trust_score),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_patch_note(self, decision: DecisionResult) -> str:
        """
        Describe what was changed.  Prefer span-level description over
        full-replacement message.
        """
        if decision.corrected_spans:
            changed = ", ".join(f'"{s}"' for s in decision.corrected_spans[:3])
            return f"Draft corrected — changed spans: {changed}"
        return "Draft answer was updated based on verified evidence"

    @staticmethod
    def _format_highlights(highlights) -> List[str]:
        lines = []
        for highlight in highlights[:2]:
            lines.append(
                f"{highlight.source}: \"{highlight.snippet}\""
            )
        return lines

    @staticmethod
    def _trust_bar(score: float, width: int = 20) -> str:
        """ASCII trust bar."""
        filled = round(score * width)
        bar    = "█" * filled + "░" * (width - filled)
        pct    = int(score * 100)
        return f"Trust [{bar}] {pct}%"
