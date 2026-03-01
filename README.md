# 🛡️ NeuroShield AI — Cognitive Robustness Engine for Education

> **Detect fragile understanding through adversarial concept testing.**

Traditional learning systems measure accuracy, but accuracy alone does not guarantee conceptual robustness. A student may score 90% on standard questions yet fail when faced with tricky edge-cases, inversions, or context shifts — revealing *fragile knowledge*.

**NeuroShield AI** addresses this by computing a **Concept Robustness Score (CRS)** that blends normal mastery with adversarial performance, surfacing concepts where understanding is shallow.

---

## 🏗️ Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                   Frontend (Streamlit)                        │
│  ┌────────────┐  ┌────────────────┐  ┌───────────────────┐  │
│  │  Question   │  │  Robustness    │  │  Fragility        │  │
│  │  Interface  │  │  Visualisation │  │  Alerts           │  │
│  └─────┬──────┘  └───────┬────────┘  └────────┬──────────┘  │
│        │                 │                     │             │
└────────┼─────────────────┼─────────────────────┼─────────────┘
         │                 │                     │
         ▼                 ▼                     ▼
┌──────────────────────────────────────────────────────────────┐
│                    API / Core Engine                         │
│                                                              │
│  ┌──────────────┐  ┌───────────────────┐  ┌──────────────┐  │
│  │  Student      │  │  Question         │  │  Robustness  │  │
│  │  Model        │  │  Engine           │  │  Scorer      │  │
│  │              │  │                   │  │              │  │
│  │ • Answer log │  │ • Normal Q's      │  │ • CMS        │  │
│  │ • CMS / ARS  │  │ • Adversarial Q's │  │ • ARS        │  │
│  │ • State vec  │  │ • Concept routing │  │ • CRS        │  │
│  └──────┬───────┘  └────────┬──────────┘  │ • Fragility  │  │
│         │                   │             └──────┬───────┘  │
│         │    ┌──────────────┴────────┐           │          │
│         │    │  Adversarial          │           │          │
│         │    │  Generator            │           │          │
│         │    │                       │           │          │
│         │    │ • Concept Inversion   │           │          │
│         │    │ • Edge Case Gen.      │           │          │
│         │    │ • Context Shift       │           │          │
│         │    │ • (LLM placeholder)   │           │          │
│         │    └───────────────────────┘           │          │
└─────────┼───────────────────────────────────────┼──────────┘
          ▼                                       ▼
┌──────────────────────────────────────────────────────────────┐
│                      Data Layer                              │
│  ┌──────────────────────┐  ┌─────────────────────────────┐  │
│  │  questions.json       │  │  Student State (in-memory)  │  │
│  │  (question bank)      │  │  + JSON serialisation       │  │
│  └──────────────────────┘  └─────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

---

## 📐 Core Formulas

| Metric | Formula | Description |
|--------|---------|-------------|
| **CMS** | `correct / total` | Concept Mastery Score (normal questions) |
| **ARS** | `adv_correct / adv_total` | Adversarial Robustness Score |
| **CRS** | `α · CMS + (1 − α) · ARS` | Concept Robustness Score (α = 0.5) |
| **Fragility** | `CMS − ARS > 0.3` | Flagged when mastery far exceeds adversarial performance |

---

## 📂 Project Structure

```
neuroshield-ai/
│
├── README.md              ← You are here
├── requirements.txt       ← Python dependencies
├── app.py                 ← Streamlit dashboard entry point
│
├── core/
│   ├── __init__.py
│   ├── student_model.py          ← Student cognitive state tracker
│   ├── question_engine.py        ← Question loading & serving
│   ├── adversarial_generator.py  ← Adversarial perturbation engine
│   └── robustness_score.py       ← CRS computation & fragility detection
│
├── data/
│   └── questions.json     ← Question bank (normal + adversarial)
│
└── utils/
    ├── __init__.py
    └── visualization.py   ← Matplotlib chart helpers
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9+

### Setup

```bash
# Clone the repository
git clone https://github.com/your-username/neuroshield-ai.git
cd neuroshield-ai

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Running the Demo

```bash
streamlit run app.py
```

The dashboard opens at **http://localhost:8501**.

### Demo Flow

1. **Select a concept** from the sidebar (e.g., Newton's Laws).
2. **Answer normal questions** — watch your Mastery (CMS) rise.
3. The system automatically switches to **adversarial questions** (Auto mode).
4. If you answer adversarial questions incorrectly, the system detects **fragile understanding**.
5. The dashboard displays a **fragility warning** and updated CRS.

---

## 🖥️ Dashboard Features

| Feature | Description |
|---------|-------------|
| **Question Interface** | Normal & adversarial questions with instant feedback |
| **Metric Cards** | CMS, ARS, and CRS at a glance |
| **Fragility Alert** | Red warning when concept is detected as fragile |
| **Robustness Gauge** | Colour-coded semi-circular gauge for CRS |
| **Bar Chart** | Side-by-side CMS vs ARS across all concepts |
| **Performance Timeline** | Cumulative accuracy over time |
| **Summary Table** | Full report of all concepts |

---

## 📸 Example Output

### Fragility Detection
```
⚠️ FRAGILE KNOWLEDGE DETECTED on Newton's Laws of Motion!

Your mastery appears strong (80%), but adversarial performance
is significantly lower (20%).  Gap: 60%
This indicates surface-level memorization rather than deep understanding.
```

### Robustness Report
```
| Concept                  | CMS  | ARS  | CRS  | Fragile? |
|--------------------------|------|------|------|----------|
| Newton's Laws of Motion  | 0.80 | 0.20 | 0.50 | ⚠️ YES   |
| Photosynthesis           | 0.75 | 0.60 | 0.68 | ✅ No    |
| Machine Learning Basics  | 1.00 | 0.80 | 0.90 | ✅ No    |
```

---

## 🧩 Module Details

### 1. Student Model (`core/student_model.py`)
- Tracks per-concept answer history (normal + adversarial)
- Computes CMS and ARS on the fly
- Produces a **student state vector** z ∈ R^d
- Supports save/load for persistent state

### 2. Question Engine (`core/question_engine.py`)
- Loads questions from `data/questions.json`
- Serves random questions, avoiding repeats within a session
- Separate pools for normal and adversarial questions

### 3. Adversarial Generator (`core/adversarial_generator.py`)
- Rule-based perturbation: concept inversion, edge cases, context shifts
- Placeholder for LLM-based dynamic generation
- Basic concept knowledge graph for related-concept queries
- Vector embedding stub for future semantic adversarial search

### 4. Robustness Scorer (`core/robustness_score.py`)
- Implements the CRS formula with configurable α
- Detects fragility when CMS − ARS exceeds threshold
- Batch scoring across all concepts
- Summary report generation

### 5. Visualization (`utils/visualization.py`)
- Mastery vs Adversarial bar chart
- CRS gauge meter (colour-coded)
- Cumulative performance over time
- Fragility summary DataFrame

---

## 🔮 Future Extensions

| Feature | Status |
|---------|--------|
| LLM-powered adversarial question generation | 🔲 Placeholder |
| Vector embeddings for semantic similarity | 🔲 Placeholder |
| Persistent student state (SQLite) | 🔲 Placeholder |
| FastAPI backend for multi-user support | 🔲 Planned |
| Concept knowledge graph (NetworkX) | 🔲 Basic stub |
| Spaced repetition for fragile concepts | 🔲 Planned |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>NeuroShield AI</b> · Cognitive Robustness Engine for Education · Prototype v1.0
</p>
