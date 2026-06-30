"""
debate/agent.py — Multi-agent debate / consensus pattern.

Domain: Transfer pricing risk assessment — three independent agents each
assess the SAME intercompany transaction for arm's-length risk, then a
fourth reconciliation agent resolves any disagreement before a single
recommendation reaches the Tax Director.

The defining trait: each assessor agent runs INDEPENDENTLY with no
visibility into the others' conclusions — true debate, not sequential
refinement. The reconciler's job is specifically to handle disagreement,
not just average opinions: when assessors meaningfully disagree, the
reconciler must surface that disagreement rather than silently picking
a winner, since a 2-1 split on a material tax position is itself
information the Tax Director needs to see.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class Assessment:
    assessor: str
    risk_level: str  # "LOW" | "MEDIUM" | "HIGH"
    rationale: str
    confidence: float


@dataclass
class ConsensusResult:
    transaction_id: str
    assessments: list[Assessment]
    final_risk_level: str
    consensus_reached: bool
    disagreement_summary: Optional[str]
    recommendation: str


class TPRiskDebatePanel:
    """
    Three independent assessor agents (each modeling a different analytical
    lens) evaluate the same transaction, then a reconciler resolves or
    surfaces disagreement. No assessor sees another's output before
    forming its own assessment — this is enforced structurally by running
    each assessor against the SAME input transaction independently.
    """

    RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

    def __init__(self, assessors: Optional[list[Callable]] = None) -> None:
        self.assessors = assessors or self._default_assessors()

    def run(self, transaction: dict) -> ConsensusResult:
        assessments = [assessor(transaction) for assessor in self.assessors]
        return self._reconcile(transaction["transaction_id"], assessments)

    # ─────────────────────────────────────────────────────────────────────────
    # RECONCILE — the core logic of this pattern
    # ─────────────────────────────────────────────────────────────────────────

    def _reconcile(self, transaction_id: str, assessments: list[Assessment]) -> ConsensusResult:
        risk_levels = [a.risk_level for a in assessments]
        unique_levels = set(risk_levels)

        if len(unique_levels) == 1:
            # True consensus — all assessors agree.
            return ConsensusResult(
                transaction_id=transaction_id,
                assessments=assessments,
                final_risk_level=risk_levels[0],
                consensus_reached=True,
                disagreement_summary=None,
                recommendation=self._recommendation_for(risk_levels[0]),
            )

        # Disagreement exists. Resolve to the HIGHEST risk level flagged by
        # any assessor — a conservative tax position never silently averages
        # away a risk that even one analytical lens flagged as high.
        max_risk = max(risk_levels, key=lambda r: self.RISK_ORDER[r])
        dissenting = [a for a in assessments if a.risk_level != max_risk]

        disagreement_summary = (
            f"{len(dissenting)} of {len(assessments)} assessors rated this lower than {max_risk}: "
            + "; ".join(f"{a.assessor} rated {a.risk_level} ({a.rationale})" for a in dissenting)
        )

        return ConsensusResult(
            transaction_id=transaction_id,
            assessments=assessments,
            final_risk_level=max_risk,
            consensus_reached=False,
            disagreement_summary=disagreement_summary,
            recommendation=self._recommendation_for(max_risk, disagreement_flagged=True),
        )

    @staticmethod
    def _recommendation_for(risk_level: str, disagreement_flagged: bool = False) -> str:
        base = {
            "LOW": "Proceed as documented — standard TP file sufficient.",
            "MEDIUM": "Proceed with enhanced documentation — recommend a refreshed benchmarking study.",
            "HIGH": "Hold for Tax Director review before filing — do not proceed without sign-off.",
        }[risk_level]
        if disagreement_flagged:
            base += " Assessor disagreement noted — review the dissenting rationale before deciding."
        return base

    # ─────────────────────────────────────────────────────────────────────────
    # Default assessors — three independent analytical lenses
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _default_assessors() -> list[Callable]:
        def margin_based_assessor(txn: dict) -> Assessment:
            """Assesses risk purely from how far actual margin sits outside benchmark range."""
            margin = txn.get("actual_margin_pct", 0)
            low, high = txn.get("benchmark_low", 0), txn.get("benchmark_high", 100)
            if low <= margin <= high:
                return Assessment("margin_based", "LOW", f"Margin {margin}% within [{low},{high}]", 0.9)
            deviation = min(abs(margin - low), abs(margin - high))
            if deviation < 3:
                return Assessment("margin_based", "MEDIUM", f"Margin {margin}% marginally outside range", 0.7)
            return Assessment("margin_based", "HIGH", f"Margin {margin}% materially outside [{low},{high}]", 0.85)

        def jurisdiction_based_assessor(txn: dict) -> Assessment:
            """Assesses risk from jurisdiction pair — flags known high-scrutiny corridors."""
            high_scrutiny_pairs = {("DE", "SG"), ("US", "IE"), ("UK", "BVI")}
            pair = (txn.get("seller_jurisdiction"), txn.get("buyer_jurisdiction"))
            if pair in high_scrutiny_pairs or pair[::-1] in high_scrutiny_pairs:
                return Assessment(
                    "jurisdiction_based", "HIGH",
                    f"{pair[0]}-{pair[1]} is a known high-scrutiny corridor for this transaction type",
                    0.6,
                )
            return Assessment("jurisdiction_based", "LOW", f"{pair[0]}-{pair[1]} is a routine corridor", 0.5)

        def documentation_based_assessor(txn: dict) -> Assessment:
            """Assesses risk purely from documentation completeness, independent of the numbers."""
            has_master = txn.get("has_master_file", False)
            has_local = txn.get("has_local_file", False)
            has_benchmark = txn.get("has_benchmarking_study", False)
            missing = sum(not x for x in (has_master, has_local, has_benchmark))
            if missing == 0:
                return Assessment("documentation_based", "LOW", "Full documentation pack on file", 0.95)
            if missing == 1:
                return Assessment("documentation_based", "MEDIUM", f"{missing} documentation item missing", 0.8)
            return Assessment("documentation_based", "HIGH", f"{missing} documentation items missing", 0.9)

        return [margin_based_assessor, jurisdiction_based_assessor, documentation_based_assessor]
