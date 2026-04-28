#!/usr/bin/env bash
# Network Graph Diff & Insights — one-shot environment setup
# Run: ./setup_env.sh  or  bash setup_env.sh
set -e
cd "$(dirname "$0")"

echo "=== Creating virtual environment (fresh) ==="
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate

echo "=== Installing dependencies (demo: fast) ==="
# Use requirements-demo.txt for quick install; use requirements.txt for full stack
pip install --upgrade pip
pip install -r requirements-demo.txt

echo "=== Verifying imports ==="
.venv/bin/python -c "
from pipeline import run_pipeline
from demo_viz import graph_to_plotly
import json
from pathlib import Path
SYNTH = Path('data 2/synthetic_training_pairs/synthetic_pairs')
pairs = list(SYNTH.glob('pair_*.json')) if SYNTH.exists() else []
path = pairs[0] if pairs else None
if path:
    with open(path) as f: d = json.load(f)
    r, g1, g2, nd, ed = run_pipeline(d['t1'], d['t2'], use_oid_key=False)
    print('OK: pipeline + viz | nodes:', g1.node_count, 'edges:', g1.edge_count)
else:
    print('OK: imports | (no data 2/ - add synthetic pairs to run)')
"

echo ""
echo "=== Done. Activate with: source .venv/bin/activate ==="
echo "=== Run notebook: jupyter notebook Live_Demo.ipynb ==="
