"""
NeuroShield AI — Question Engine
=================================
Loads the question bank from ``data/questions.json`` and provides random
access to normal and adversarial questions per concept.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional


# Default path (relative to project root)
_DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"


class QuestionEngine:
    """
    Serves normal and adversarial questions for a given concept.

    Parameters
    ----------
    questions_path : str | Path, optional
        Path to the questions JSON file.
    """

    def __init__(self, questions_path: Optional[str] = None) -> None:
        path = Path(questions_path) if questions_path else _DEFAULT_QUESTIONS_PATH
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self._concepts: Dict[str, dict] = raw.get("concepts", {})
        # Track which questions have been served (to avoid repeats in a session)
        self._served_normal: Dict[str, List[str]] = {}
        self._served_adversarial: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def get_available_concepts(self) -> List[str]:
        """Return list of concept keys."""
        return list(self._concepts.keys())

    def get_concept_name(self, concept: str) -> str:
        """Human-readable name for a concept."""
        return self._concepts.get(concept, {}).get("name", concept)

    # ------------------------------------------------------------------
    # Question access
    # ------------------------------------------------------------------

    def get_question(self, concept: str) -> Optional[Dict[str, Any]]:
        """
        Return a random **normal** question for *concept*.

        Returns None if the concept doesn't exist or all questions have
        been served (in which case the served set is reset).
        """
        return self._pick(concept, adversarial=False)

    def get_adversarial_question(self, concept: str) -> Optional[Dict[str, Any]]:
        """
        Return a random **adversarial** question for *concept*.
        """
        return self._pick(concept, adversarial=True)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _pick(self, concept: str, adversarial: bool) -> Optional[Dict[str, Any]]:
        concept_data = self._concepts.get(concept)
        if concept_data is None:
            return None

        pool_key = "adversarial" if adversarial else "normal"
        pool: List[dict] = concept_data.get(pool_key, [])
        if not pool:
            return None

        served = (self._served_adversarial if adversarial else self._served_normal)
        if concept not in served:
            served[concept] = []

        available = [q for q in pool if q["id"] not in served[concept]]
        if not available:
            # Reset and allow repeats
            served[concept] = []
            available = pool

        question = random.choice(available)
        served[concept].append(question["id"])

        # Attach metadata
        result = dict(question)
        result["is_adversarial"] = adversarial
        result["concept"] = concept
        result["concept_name"] = concept_data.get("name", concept)
        return result

    def get_all_normal(self, concept: str) -> List[dict]:
        """Return all normal questions for a concept."""
        return list(self._concepts.get(concept, {}).get("normal", []))

    def get_all_adversarial(self, concept: str) -> List[dict]:
        """Return all adversarial questions for a concept."""
        return list(self._concepts.get(concept, {}).get("adversarial", []))

    def reset_served(self) -> None:
        """Clear the served-question tracking for a new session."""
        self._served_normal.clear()
        self._served_adversarial.clear()
