# Selector

Log-table → summary training data and EDA.

## Setup

**Virtual environment** (already created at `.venv` with dependencies installed):

```bash
# Activate (macOS/Linux)
source .venv/bin/activate

# Or on Windows
.venv\Scripts\activate
```

**Install / update dependencies:**

```bash
pip install -r requirements.txt
```

## Setup

```bash
./setup_env.sh   # creates .venv, installs deps (requirements-demo.txt)
```

## Run

- **Live Demo (dashboard in notebook):** Open `Live_Demo.ipynb`, select `.venv` kernel, **Run All**. Loads a random synthetic pair, runs pipeline, shows checkpoint viz (KPIs, diff, structural, protocol drift, anomalies, topology, MST, LLM digest). No Streamlit needed.
- **Analysis notebook:** Open `Analysis.ipynb` for step-by-step exploration.
- Use kernel `.venv`: **Select Kernel → Python 3.x (.venv)**. Or: `jupyter notebook` / `jupyter lab`.

## Graph Diff Dashboard

Interactive dashboard for the Network Graph Diff & Insights pipeline:

```bash
streamlit run dashboard.py
```

Opens in browser with: topology viz, diff breakdown, MST importance, clustering, anomaly detection, 100k benchmark.

## Data layout

- **Input:** `data/<source>/log_sample_*.json` (meta + log records)
- **Summaries:** `summaries/<source>/*_summary.json` (paired by filename stem)
