"""
NeuroShield AI — Adversarial Question Generator
=================================================
Generates adversarial perturbations of normal questions to probe
conceptual robustness.

Perturbation types implemented (rule-based):
    1. **Concept Inversion**  — reverses a correct assumption
    2. **Edge Case Generation** — pushes values to boundary conditions
    3. **Context Shift** — re-frames the question in an unusual domain

Placeholder hooks are provided for future LLM-based generation.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Perturbation templates (rule-based)
# ---------------------------------------------------------------------------

_INVERSION_PREFIXES = [
    "A common misconception is that {stem}. Which of the following CORRECTLY addresses this?",
    "Students often believe {stem}. Why is this reasoning flawed?",
    "Consider the OPPOSITE of the standard understanding: {stem}. What is the actual truth?",
]

_EDGE_CASE_PREFIXES = [
    "In an extreme scenario where {stem}, what actually happens?",
    "What if we push this to the limit: {stem}?",
    "At the boundary condition where {stem}, the correct answer is:",
]

_CONTEXT_SHIFT_PREFIXES = [
    "Imagine this same principle applied in outer space: {stem}",
    "Now apply this concept in a completely different field: {stem}",
    "Transfer this idea to an everyday scenario: {stem}",
]

_TEMPLATES = {
    "concept_inversion": _INVERSION_PREFIXES,
    "edge_case": _EDGE_CASE_PREFIXES,
    "context_shift": _CONTEXT_SHIFT_PREFIXES,
}


# ---------------------------------------------------------------------------
# AdversarialGenerator
# ---------------------------------------------------------------------------

class AdversarialGenerator:
    """
    Generates adversarial variants of questions.

    For the prototype, adversarial questions are **pre-authored**
    (loaded by the QuestionEngine). This class provides additional
    rule-based perturbation utilities and an LLM placeholder.
    """

    PERTURBATION_TYPES = ["concept_inversion", "edge_case", "context_shift"]

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            random.seed(seed)

    # ------------------------------------------------------------------
    # Rule-based perturbation
    # ------------------------------------------------------------------

    def perturb_question(
        self,
        question_text: str,
        perturbation_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Apply a rule-based perturbation to *question_text*.

        Parameters
        ----------
        question_text : str
            The original question stem.
        perturbation_type : str, optional
            One of ``PERTURBATION_TYPES``.  Chosen at random if omitted.

        Returns
        -------
        dict with ``perturbed_question``, ``perturbation_type``.
        """
        if perturbation_type is None:
            perturbation_type = random.choice(self.PERTURBATION_TYPES)

        templates = _TEMPLATES.get(perturbation_type, _INVERSION_PREFIXES)
        template = random.choice(templates)
        perturbed = template.format(stem=question_text.rstrip("?").lower())

        return {
            "perturbed_question": perturbed,
            "perturbation_type": perturbation_type,
            "original_question": question_text,
        }

    def generate_adversarial_set(
        self,
        questions: List[dict],
        n: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Given a list of normal questions (dicts with a 'question' key),
        produce up to *n* adversarial variants.
        """
        results: List[Dict[str, Any]] = []
        for q in questions[:n]:
            ptype = random.choice(self.PERTURBATION_TYPES)
            result = self.perturb_question(q["question"], ptype)
            result["source_id"] = q.get("id", "unknown")
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Concept knowledge-graph helper (basic)
    # ------------------------------------------------------------------

    @staticmethod
    def get_related_concepts(concept: str) -> List[str]:
        """
        Return concepts related to *concept* (placeholder knowledge graph).

        In a production system this would query a real knowledge graph
        or vector-embedding neighbourhood.
        """
        _graph = {
            "newton_laws": ["gravity", "momentum", "energy_conservation"],
            "photosynthesis": ["cellular_respiration", "light_energy", "carbon_cycle"],
            "machine_learning_basics": ["statistics", "linear_algebra", "optimization"],
        }
        return _graph.get(concept, [])

    # ------------------------------------------------------------------
    # LLM placeholder
    # ------------------------------------------------------------------

    @staticmethod
    def generate_with_llm(
        concept: str,
        difficulty: str = "hard",
        model: str = "gpt-4",
    ) -> Dict[str, Any]:
        """
        **Placeholder** — In production, call an LLM API to generate
        tricky adversarial questions dynamically.

        Returns a stub response.
        """
        return {
            "question": f"[LLM-generated adversarial question for '{concept}' — integration pending]",
            "options": [
                "Option A (generated)",
                "Option B (generated)",
                "Option C (generated)",
                "Option D (generated)",
            ],
            "answer": 0,
            "perturbation_type": "llm_generated",
            "model": model,
            "difficulty": difficulty,
            "note": "Requires LLM API key and integration.",
        }

    # ------------------------------------------------------------------
    # Vector-embedding placeholder
    # ------------------------------------------------------------------

    @staticmethod
    def embed_question(question_text: str) -> List[float]:
        """
        **Placeholder** — Return a mock embedding vector for
        future semantic-similarity adversarial generation.
        """
        import hashlib
        h = hashlib.sha256(question_text.encode()).hexdigest()
        # Deterministic pseudo-random 64-dim vector from hash
        return [int(h[i: i + 2], 16) / 255.0 for i in range(0, 128, 2)]
