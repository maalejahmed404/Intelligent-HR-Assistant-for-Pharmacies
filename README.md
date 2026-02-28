# PharmAssist RH — Intelligent HR Assistant for Pharmacies

> Built for the **Data2innov Challenge**

PharmAssist RH is a conversational and decision-making agent designed for the pharmaceutical sector. It acts as a specialized HR assistant that can predict client traffic, generate optimal staff schedules, answer legal compliance questions, and handle day-to-day HR operations like absence management — all through a simple chat interface.

---

## Why This Approach?

A naive chatbot (e.g. "just plug GPT into it") fails at this problem for two reasons:

1. **LLMs can't do math reliably.** Scheduling 7 employees across 12 shifts with legal constraints requires a constraint solver, not a language model.
2. **LLMs hallucinate law.** When an employee asks "can a student work alone at the counter?", the answer must come from the actual Convention Collective, not from the model's training data.

Our solution splits the work between **specialized agents**, each backed by the right tool for the job:

| Problem | Wrong Tool | Our Tool |
|---------|-----------|----------|
| "How many clients next Monday?" | GPT guessing | **River ML** (trained on 115K real transactions) |
| "Generate the weekly schedule" | GPT doing arithmetic | **Google OR-Tools** (constraint programming solver) |
| "Is night work pay 20% extra?" | GPT hallucinating | **ChromaDB RAG** (retrieval from actual legal text) |
| "Explain the results to me" | — | **LLM** (this is what it's actually good at) |

---

## Architecture

```
                         User (Pharmacy Manager)
                                │
                                ▼
                    ┌───────────────────────┐
                    │   Streamlit Chat UI   │
                    │   + Dashboard (Plotly) │
                    └───────────┬───────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Intent Detection    │
                    │   (keyword routing)   │
                    └───┬───────┬───────┬───┘
                        │       │       │
            ┌───────────▼┐ ┌───▼─────┐ ┌▼──────────────┐
            │ Forecasting│ │Schedule │ │  Compliance   │
            │   Agent    │ │  Agent  │ │    Agent      │
            │            │ │         │ │               │
            │ River ARF  │ │OR-Tools │ │ ChromaDB RAG  │
            │ (15 trees) │ │(CP-SAT) │ │ (multi-query  │
            │            │ │         │ │  + reranking) │
            └──────┬─────┘ └────┬────┘ └───────┬───────┘
                   │            │               │
                   └────────────┼───────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Manager Agent       │
                    │   LLM (gpt-5-nano)    │
                    │   Synthesizes results  │
                    │   into natural French  │
                    └───────────────────────┘
```

### Workflow Example: "Marie is sick, redo the schedule"

1. **Intent detection** → `absence_workflow`
2. **Forecast Agent** predicts client load per day (River ML)
3. **Scheduler Agent** generates a new schedule without Marie, weighted by predicted load (OR-Tools)
4. **Compliance Agent** checks the schedule against the Convention Collective (ChromaDB)
5. **Manager Agent** synthesizes everything into a clear response (LLM)

This takes about 200ms for the computation + LLM response time.

---

## Tech Stack

| Component | Technology | Role |
|-----------|-----------|------|
| Orchestration | **CrewAI** | Multi-agent framework (Agents, Tasks, Tools, Crew) |
| Forecasting | **River** (ARFRegressor) | Online ML — learns continuously, no GPU needed |
| Scheduling | **Google OR-Tools** | Constraint programming solver for shift assignment |
| Compliance | **ChromaDB** | Local vector DB for legal document retrieval (RAG) |
| LLM | **Lightning AI** (gpt-5-nano) | Natural language understanding and response generation |
| Frontend | **Streamlit** | Chat interface + interactive dashboard |

Everything is free and open-source. No cloud GPU, no paid API, no Docker required.

---

## Project Structure

```
pharmacy_agent/
├── app.py                         # Streamlit application
├── config.py                      # Configuration (loads from .env)
├── evaluate.py                    # Evaluation script → outputs evaluation_results.txt
├── generate_mock_data.py          # Synthetic data generator (2 years, 115K transactions)
├── requirements.txt               # Python dependencies
├── .env                           # API keys (not committed)
├── .gitignore
│
├── tools/
│   ├── agents.py                  # CrewAI agents + tools definitions
│   ├── forecasting.py             # River Adaptive Random Forest engine
│   ├── scheduling.py              # OR-Tools constraint solver
│   └── compliance.py              # ChromaDB RAG + multi-query + reranking
│
├── data/
│   └── employees.json             # 7 employees (3 pharmacists, 2 technicians, 1 student, 1 shelf stocker)
│
└── knowledge/
    └── convention_collective.txt  # 10 articles from the Pharmacy Convention Collective
```

---

## Setup

**Requirements:** Python 3.11+ and conda (or any virtual environment manager).

```bash
# Create environment
conda create -n pharma python=3.11 -y
conda activate pharma

# Install dependencies
pip install -r requirements.txt

# Configure API key
# Create a .env file with:
#   LLM_BASE_URL=https://lightning.ai/api/v1/
#   LLM_API_KEY=your_key_here
#   LLM_MODEL=openai/gpt-5-nano

# Generate synthetic data (115K transactions over 2 years)
python generate_mock_data.py

# Run evaluation
python evaluate.py

# Launch the app
streamlit run app.py
```

---

## How to Use

Open `http://localhost:8501` after running `streamlit run app.py`.

The interface has two panels:
- **Left:** Chat with the assistant
- **Right:** Dashboard with graphs, schedules, and legal sources

### Example Queries

| What you type | What happens |
|--------------|-------------|
| "Client forecast for this week" | Forecast agent runs → line chart + daily totals |
| "Generate the weekly schedule" | Forecast → Scheduler → Compliance check → full planning table |
| "Marie is sick, redo the schedule" | Detects absence → removes Marie → regenerates schedule |
| "Can a pharmacy student work alone at the counter?" | RAG retrieval from Convention Collective → cites Article 7 |
| "What's the night work pay rate?" | RAG → Article 5: 20% premium |
| "Who's on the team?" | Shows all 7 employees with roles and contracts |

---

## Evaluation Results

Run `python evaluate.py` to reproduce. Full output is saved to `evaluation_results.txt`.

### Forecasting (River Online ML)

| Metric | Our Model (ARF) | Baseline (Mean) | Improvement |
|--------|-----------------|-----------------|-------------|
| MAE | **±4.29 clients/hr** | ±9.20 | **53.4%** |
| RMSE | **6.37** | — | — |
| R² | **0.71** | -0.0006 | — |

- Model: Adaptive Random Forest (15 trees with drift detection)
- Features: 30+ engineered features including 4-week lag values, rolling daily averages, cyclic time encoding, and season×hour interactions
- Evaluation method: prequential (test-then-train) — no data leakage
- Seasonality correctly captured: Winter (306 clients/day) > Spring (300) > Summer (292)
- Weekly pattern captured: Monday (300) > Saturday (160)
- Hourly profile: bimodal peaks at 10:00 and 17:00, lunch dip at 12:00-13:00

### Scheduling (Google OR-Tools)

| Scenario | Result | Time |
|----------|--------|------|
| Normal week (7 employees) | ✅ Optimal schedule found | 21ms |
| High load Monday + Friday | ✅ More staff assigned to peak days | 17ms |
| 1 employee absent (Marie) | ✅ Marie excluded, schedule valid | 16ms |
| 2 employees absent | ✅ Reorganized successfully | 16ms |
| All 3 pharmacists absent | ✅ Correctly detected as impossible (legal violation) | 16ms |

Constraints enforced: at least 1 pharmacist per shift, fixed days off, absence handling, max weekly hours, coverage maximization weighted by predicted load.

### Compliance RAG (ChromaDB)

| Metric | Value |
|--------|-------|
| Technique | Multi-query retrieval + reranking (45% vector + 45% keyword + 10% article type bonus) |
| Knowledge base | 45 chunks (10 full articles + sub-paragraphs) |
| Test questions | 15 legal questions |
| **Accuracy** | **15/15 (100%)** |

Topics covered: student supervision, overtime limits, daily rest period, annual leave, pharmacist presence obligation, max daily hours, night work premium, public holidays, probation period, sick leave notification, weekly rest, pharmacy opening requirements, overtime pay tiers, May 1st rules, shelf stocker medication dispensing.

Compliance checking also detects schedule violations (e.g., a shift without a pharmacist triggers an Article 8 alert).

---

## Data Strategy

Since real pharmacy data is protected (medical confidentiality), we use a synthetic data generator that produces realistic transaction patterns matching what a real pharmacy management system (LGO) would export:

- **115,543 transactions** over 2 years (March 2023 → March 2025)
- Seasonal multipliers: ×1.50 winter (flu), ×1.20 spring (allergies), ×0.60 summer (holidays)
- Weekly pattern: ×1.35 Monday, ×0.70 Saturday, closed Sunday
- Hourly distribution: bimodal (peaks at 10:00 and 17:00)
- Random events: epidemics (~4% of days), public holidays (~2%)
- Sale types: prescriptions (55-72% depending on season) + over-the-counter

The CSV format matches standard LGO exports (SmartRx, WinPharm), so the system would work on real data without modification.

---

## Team Composition (Test Data)

| Name | Role | Contract | Hours | Days Off |
|------|------|----------|-------|----------|
| Dr. Sophie Martin | Pharmacist (Owner) | Full-time | 35h | Sun |
| Dr. Lucas Dupont | Pharmacist (Deputy) | Full-time | 35h | Sun, Wed |
| Dr. Nadia Khelifi | Pharmacist (Deputy) | Full-time | 35h | Sun, Sat |
| Marie Leroy | Pharmacy Technician | Full-time | 35h | Sun, Sat |
| Ahmed Benali | Pharmacy Technician | Full-time | 35h | Sun, Thu |
| Chloé Petit | 6th-year Student | Part-time | 20h | Sun, Mon, Tue |
| Julien Moreau | Shelf Stocker | Full-time | 35h | Sun, Wed |
