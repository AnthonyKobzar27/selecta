# Network Graph Diff & Insights — TODO

## Completed
- [x] Diff computation (nodes/edges add/remove/modify)
- [x] Aggregation by protocol domain
- [x] Structural metrics (components, bridges, articulation points)
- [x] Anomaly detection (bridge removal, cost spike, etc.)
- [x] Iterative Tarjan (100k scale)
- [x] MST importance scoring
- [x] Change-vector clustering
- [x] 100k benchmark
- [x] Interactive dashboard
- [x] Ollama integration (digest + detailed breakdown)

## In progress
- [ ] Test Ollama summarization end-to-end (needs `ollama run llama3.2:3b`)

## Next steps
- [ ] Refine LLM prompt for protocol-specific context
- [ ] Parse digest/detailed from LLM output more robustly
- [ ] Add LLM output to notebook pipeline
- [ ] Validate 90%+ compression + <60s with LLM step
