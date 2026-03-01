"""
NeuroShield AI — Streamlit Dashboard
======================================
Interactive frontend for the Cognitive Robustness Engine.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Imports (after set_page_config)
# ---------------------------------------------------------------------------
from core.student_model import StudentModel
from core.question_engine import QuestionEngine
from core.robustness_score import RobustnessScorer
from core.adversarial_generator import AdversarialGenerator
from utils.visualization import (
    mastery_vs_adversarial_chart,
    robustness_gauge,
    performance_over_time,
    fragility_dataframe,
)

# ---------------------------------------------------------------------------
# Session-state initialization
# ---------------------------------------------------------------------------

def _init_state() -> None:
    """Initialize Streamlit session state on first load."""
    if "student_model" not in st.session_state:
        st.session_state.student_model = StudentModel("demo_student")
    if "question_engine" not in st.session_state:
        st.session_state.question_engine = QuestionEngine()
    if "scorer" not in st.session_state:
        st.session_state.scorer = RobustnessScorer(alpha=0.5, fragility_threshold=0.3)
    if "adv_gen" not in st.session_state:
        st.session_state.adv_gen = AdversarialGenerator()
    if "current_question" not in st.session_state:
        st.session_state.current_question = None
    if "answered" not in st.session_state:
        st.session_state.answered = False
    if "last_correct" not in st.session_state:
        st.session_state.last_correct = None
    if "question_count" not in st.session_state:
        st.session_state.question_count = 0
    if "mode" not in st.session_state:
        st.session_state.mode = "normal"  # or "adversarial"

_init_state()

# Aliases for convenience
sm: StudentModel = st.session_state.student_model
qe: QuestionEngine = st.session_state.question_engine
scorer: RobustnessScorer = st.session_state.scorer

# ---------------------------------------------------------------------------
# Sidebar — concept selection & controls
# ---------------------------------------------------------------------------

st.sidebar.image("https://img.icons8.com/fluency/96/brain.png", width=72)
st.sidebar.title("🛡️ NeuroShield AI")
st.sidebar.caption("Cognitive Robustness Engine for Education")

concepts = qe.get_available_concepts()
concept_names = {c: qe.get_concept_name(c) for c in concepts}

selected_concept = st.sidebar.selectbox(
    "Select Concept",
    concepts,
    format_func=lambda c: concept_names[c],
)

st.sidebar.divider()

mode = st.sidebar.radio(
    "Question Mode",
    ["Normal", "Adversarial", "Auto (Mixed)"],
    index=2,
    help="Auto mode serves 3 normal then 2 adversarial questions in rotation.",
)

st.sidebar.divider()

if st.sidebar.button("🔄 Reset Progress", width="stretch"):
    sm.reset(selected_concept)
    st.session_state.current_question = None
    st.session_state.answered = False
    st.session_state.question_count = 0
    st.rerun()

if st.sidebar.button("🗑️ Reset All", width="stretch"):
    sm.reset()
    st.session_state.current_question = None
    st.session_state.answered = False
    st.session_state.question_count = 0
    st.rerun()

# ---------------------------------------------------------------------------
# Determine question mode
# ---------------------------------------------------------------------------

def _determine_adversarial() -> bool:
    """Decide whether next question should be adversarial."""
    if mode == "Normal":
        return False
    if mode == "Adversarial":
        return True
    # Auto: first 3 normal, then 2 adversarial, repeat
    cycle_pos = st.session_state.question_count % 5
    return cycle_pos >= 3

# ---------------------------------------------------------------------------
# Serve a question
# ---------------------------------------------------------------------------

def _serve_question() -> None:
    is_adv = _determine_adversarial()
    if is_adv:
        q = qe.get_adversarial_question(selected_concept)
    else:
        q = qe.get_question(selected_concept)
    st.session_state.current_question = q
    st.session_state.answered = False
    st.session_state.last_correct = None
    st.session_state.mode = "adversarial" if is_adv else "normal"

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("🛡️ NeuroShield AI")
st.markdown(
    "**Cognitive Robustness Engine** — Detect fragile understanding through adversarial concept testing."
)

# Layout: question panel | dashboard
col_question, col_dashboard = st.columns([3, 2], gap="large")

# ================================
# LEFT COLUMN — Question Interface
# ================================

with col_question:
    st.subheader(f"📚 {concept_names[selected_concept]}")

    # --- Serve initial question ---
    if st.session_state.current_question is None:
        _serve_question()

    q = st.session_state.current_question
    if q is None:
        st.warning("No questions available for this concept.")
    else:
        # Badge
        if q.get("is_adversarial"):
            st.markdown("**:red[⚡ ADVERSARIAL QUESTION]**")
        else:
            st.markdown("**:green[📝 Normal Question]**")

        st.markdown(f"### {q['question']}")

        # Show explanation for adversarial (after answering)
        if not st.session_state.answered:
            # Answer buttons
            selected_option = st.radio(
                "Choose your answer:",
                options=range(len(q["options"])),
                format_func=lambda i: q["options"][i],
                key=f"radio_{q['id']}_{st.session_state.question_count}",
            )

            if st.button("✅ Submit Answer", width="stretch", type="primary"):
                correct = selected_option == q["answer"]
                is_adv = q.get("is_adversarial", False)
                sm.update(selected_concept, correct=correct, adversarial=is_adv)
                st.session_state.answered = True
                st.session_state.last_correct = correct
                st.session_state.question_count += 1
                st.rerun()
        else:
            # Show result
            if st.session_state.last_correct:
                st.success("✅ **Correct!**")
            else:
                st.error("❌ **Incorrect.**")
                st.markdown(f"**Correct answer:** {q['options'][q['answer']]}")

            # Show explanation for adversarial questions
            if q.get("is_adversarial") and q.get("explanation"):
                st.info(f"💡 **Explanation:** {q['explanation']}")

            if q.get("perturbation_type"):
                st.caption(f"Perturbation type: `{q['perturbation_type']}`")

            if st.button("➡️ Next Question", width="stretch", type="primary"):
                _serve_question()
                st.rerun()

# ================================
# RIGHT COLUMN — Dashboard
# ================================

with col_dashboard:
    st.subheader("📊 Robustness Dashboard")

    result = scorer.compute_crs(selected_concept, sm)

    # --- Metric cards ---
    m1, m2, m3 = st.columns(3)
    m1.metric("Mastery (CMS)", f"{result.cms:.0%}")
    m2.metric("Adversarial (ARS)", f"{result.ars:.0%}")
    m3.metric("Robustness (CRS)", f"{result.crs:.0%}")

    # --- Fragility warning ---
    if result.fragility_detected:
        st.error(
            f"⚠️ **FRAGILE KNOWLEDGE DETECTED** on *{concept_names[selected_concept]}*!\n\n"
            f"Your mastery appears strong ({result.cms:.0%}), but adversarial performance "
            f"is significantly lower ({result.ars:.0%}).  "
            f"**Gap: {result.fragility_gap:.0%}**  \n"
            f"This indicates surface-level memorization rather than deep understanding."
        )
    else:
        rec = sm.get_concept_record(selected_concept)
        if rec.total == 0 and rec.adversarial_total == 0:
            st.info("Answer some questions to see your robustness analysis.")
        elif rec.adversarial_total == 0:
            st.info("No adversarial questions answered yet — keep going to unlock full analysis.")
        else:
            st.success("✅ Concept appears **robust**. Keep it up!")

    st.divider()

    # --- Gauge ---
    gauge_fig = robustness_gauge(result.crs, concept_names[selected_concept])
    st.pyplot(gauge_fig)

    st.divider()

    # --- Bar chart: all concepts ---
    all_concepts_with_data = [c for c in concepts if sm.get_concept_record(c).total > 0]
    if all_concepts_with_data:
        st.markdown("#### All Concepts Overview")
        cms_vals = [sm.get_mastery(c) for c in all_concepts_with_data]
        ars_vals = [sm.get_adversarial_mastery(c) for c in all_concepts_with_data]
        labels = [concept_names[c] for c in all_concepts_with_data]
        bar_fig = mastery_vs_adversarial_chart(labels, cms_vals, ars_vals)
        st.pyplot(bar_fig)

    st.divider()

    # --- Performance over time ---
    history = sm.get_history(selected_concept)
    if history:
        st.markdown("#### Performance Over Time")
        time_fig = performance_over_time(history)
        st.pyplot(time_fig)

# ---------------------------------------------------------------------------
# Bottom section — Full summary table
# ---------------------------------------------------------------------------

st.divider()
st.subheader("📋 Full Robustness Report")

all_results = scorer.compute_all(sm, concepts)
results_dicts = [r.to_dict() for r in all_results.values()]
df = fragility_dataframe(results_dicts)
if not df.empty:
    st.dataframe(df, hide_index=True)
else:
    st.caption("No data yet — start answering questions!")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.markdown(
    """
    <div style="text-align: center; color: #888; font-size: 0.85em;">
        <b>NeuroShield AI</b> · Cognitive Robustness Engine for Education ·
        Prototype v1.0<br>
        CRS = α · CMS + (1 − α) · ARS &nbsp;|&nbsp; α = 0.5 &nbsp;|&nbsp;
        Fragility detected when CMS − ARS > 0.3
    </div>
    """,
    unsafe_allow_html=True,
)
