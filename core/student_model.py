"""
NeuroShield AI — Student Cognitive Model
=========================================
Tracks per-concept mastery for normal and adversarial questions.

Student Concept State Vector:  z_student ∈ R^d
    Each dimension corresponds to a concept; value = CMS for that concept.

Concept Mastery Score:   CMS(c) = correct / total
Adversarial Mastery:     ARS(c) = adv_correct / adv_total
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ConceptRecord:
    """Tracks answer history for a single concept."""
    correct: int = 0
    total: int = 0
    adversarial_correct: int = 0
    adversarial_total: int = 0
    history: List[dict] = field(default_factory=list)  # timestamped log


@dataclass
class StudentProfile:
    """Complete student profile with concept records."""
    student_id: str = "default"
    concepts: Dict[str, ConceptRecord] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Student Model
# ---------------------------------------------------------------------------

class StudentModel:
    """
    Manages one student's cognitive state across concepts.

    Usage
    -----
    >>> model = StudentModel("student_1")
    >>> model.update("newton_laws", correct=True, adversarial=False)
    >>> model.get_mastery("newton_laws")
    1.0
    """

    def __init__(self, student_id: str = "default") -> None:
        self.profile = StudentProfile(student_id=student_id)

    # ---- helpers ----------------------------------------------------------

    def _ensure_concept(self, concept: str) -> ConceptRecord:
        if concept not in self.profile.concepts:
            self.profile.concepts[concept] = ConceptRecord()
        return self.profile.concepts[concept]

    # ---- public API -------------------------------------------------------

    def update(self, concept: str, correct: bool, adversarial: bool = False) -> None:
        """Record an answer for *concept*."""
        rec = self._ensure_concept(concept)
        if adversarial:
            rec.adversarial_total += 1
            if correct:
                rec.adversarial_correct += 1
        else:
            rec.total += 1
            if correct:
                rec.correct += 1

        rec.history.append({
            "timestamp": time.time(),
            "correct": correct,
            "adversarial": adversarial,
        })

    def get_mastery(self, concept: str) -> float:
        """Return CMS(c) ∈ [0, 1].  Returns 0.0 if no data."""
        rec = self._ensure_concept(concept)
        if rec.total == 0:
            return 0.0
        return rec.correct / rec.total

    def get_adversarial_mastery(self, concept: str) -> float:
        """Return ARS(c) ∈ [0, 1].  Returns 0.0 if no data."""
        rec = self._ensure_concept(concept)
        if rec.adversarial_total == 0:
            return 0.0
        return rec.adversarial_correct / rec.adversarial_total

    def get_state_vector(self, concept_list: List[str]) -> np.ndarray:
        """
        Return z_student ∈ R^d where d = len(concept_list).
        Each dimension is the CMS for that concept.
        """
        return np.array([self.get_mastery(c) for c in concept_list])

    def get_concept_record(self, concept: str) -> ConceptRecord:
        """Return the raw ConceptRecord for a concept."""
        return self._ensure_concept(concept)

    def get_all_concepts(self) -> List[str]:
        """Return list of concepts the student has interacted with."""
        return list(self.profile.concepts.keys())

    def get_history(self, concept: str) -> List[dict]:
        """Return timestamped answer history for a concept."""
        return self._ensure_concept(concept).history

    def reset(self, concept: Optional[str] = None) -> None:
        """Reset a single concept or the entire profile."""
        if concept:
            if concept in self.profile.concepts:
                self.profile.concepts[concept] = ConceptRecord()
        else:
            self.profile.concepts.clear()

    # ---- placeholder: persistent storage ----------------------------------

    def save(self, path: str = "student_state.json") -> None:
        """Placeholder — serialize profile to JSON / SQLite."""
        import json
        data = {
            "student_id": self.profile.student_id,
            "concepts": {},
        }
        for c, rec in self.profile.concepts.items():
            data["concepts"][c] = {
                "correct": rec.correct,
                "total": rec.total,
                "adversarial_correct": rec.adversarial_correct,
                "adversarial_total": rec.adversarial_total,
            }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str = "student_state.json") -> None:
        """Placeholder — load profile from JSON."""
        import json
        with open(path) as f:
            data = json.load(f)
        self.profile.student_id = data["student_id"]
        for c, vals in data["concepts"].items():
            rec = self._ensure_concept(c)
            rec.correct = vals["correct"]
            rec.total = vals["total"]
            rec.adversarial_correct = vals["adversarial_correct"]
            rec.adversarial_total = vals["adversarial_total"]
