"""
NeuroShield AI — Robustness Scoring Engine
============================================
Computes the **Concept Robustness Score (CRS)**.

Formulas
--------
CMS(c) = correct / total                        (Concept Mastery Score)
ARS(c) = adv_correct / adv_total                (Adversarial Robustness Score)
CRS(c) = α · CMS(c) + (1 − α) · ARS(c)         (Concept Robustness Score)

Fragility condition:
    A concept is **fragile** when  CMS − ARS > fragility_threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from core.student_model import StudentModel


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class RobustnessResult:
    """Immutable scoring result for one concept."""
    concept: str
    cms: float
    ars: float
    crs: float
    fragility_detected: bool
    fragility_gap: float  # CMS − ARS

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "CMS": round(self.cms, 4),
            "ARS": round(self.ars, 4),
            "CRS": round(self.crs, 4),
            "fragility_detected": self.fragility_detected,
            "fragility_gap": round(self.fragility_gap, 4),
        }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class RobustnessScorer:
    """
    Compute CRS and detect fragile knowledge for a student.

    Parameters
    ----------
    alpha : float
        Weight for CMS in CRS formula (default 0.5).
    fragility_threshold : float
        If CMS − ARS exceeds this, the concept is flagged fragile.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        fragility_threshold: float = 0.3,
    ) -> None:
        self.alpha = alpha
        self.fragility_threshold = fragility_threshold

    def compute_crs(
        self,
        concept: str,
        student_model: StudentModel,
    ) -> RobustnessResult:
        """
        Compute CRS for a single concept.

        Returns
        -------
        RobustnessResult
        """
        cms = student_model.get_mastery(concept)
        ars = student_model.get_adversarial_mastery(concept)
        crs = self.alpha * cms + (1 - self.alpha) * ars
        gap = cms - ars
        fragile = gap > self.fragility_threshold

        return RobustnessResult(
            concept=concept,
            cms=cms,
            ars=ars,
            crs=crs,
            fragility_detected=fragile,
            fragility_gap=gap,
        )

    def compute_all(
        self,
        student_model: StudentModel,
        concepts: Optional[List[str]] = None,
    ) -> Dict[str, RobustnessResult]:
        """
        Compute CRS for all (or specified) concepts.
        """
        if concepts is None:
            concepts = student_model.get_all_concepts()
        return {c: self.compute_crs(c, student_model) for c in concepts}

    def get_fragile_concepts(
        self,
        student_model: StudentModel,
        concepts: Optional[List[str]] = None,
    ) -> List[RobustnessResult]:
        """Return only concepts flagged as fragile."""
        results = self.compute_all(student_model, concepts)
        return [r for r in results.values() if r.fragility_detected]

    def summary(
        self,
        student_model: StudentModel,
        concepts: Optional[List[str]] = None,
    ) -> dict:
        """
        Produce a summary dictionary suitable for display / API response.
        """
        results = self.compute_all(student_model, concepts)
        items = [r.to_dict() for r in results.values()]
        fragile = [r.to_dict() for r in results.values() if r.fragility_detected]
        avg_crs = (
            sum(r.crs for r in results.values()) / len(results)
            if results
            else 0.0
        )
        return {
            "student_id": student_model.profile.student_id,
            "overall_crs": round(avg_crs, 4),
            "concepts": items,
            "fragile_concepts": fragile,
            "total_concepts": len(items),
            "fragile_count": len(fragile),
        }
