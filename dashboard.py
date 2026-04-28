"""
Interactive Graph Diff & Insights Dashboard
Run: streamlit run dashboard.py
"""
import json
from pathlib import Path
from collections import Counter, defaultdict

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import networkx as nx

from pipeline import (
    parse_snapshot, compute_diff, aggregate_diff,
    compute_structural_impact, detect_anomalies, compute_mst_importance,
    run_pipeline, cluster_change_vectors, build_change_vector,
    get_all_edges, build_undirected_adj, generate_synthetic,
    find_bridges, find_articulation_points,
)
from graph_centric_pipeline import run_graph_centric_pipeline
try:
    from ollama_summarize import summarize_with_ollama, check_ollama_running, list_available_models
except ImportError:
    summarize_with_ollama = None
    check_ollama_running = lambda: False
    list_available_models = lambda: []

# ----- Page config -----
st.set_page_config(
    page_title="Graph Diff & Insights",
    page_icon="🔀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----- Custom CSS -----
st.markdown("""
<style>
    .kpi-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #252b3b 100%);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        border: 1px solid #30363d;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .kpi-value { font-size: 1.8rem; font-weight: 700; color: #58a6ff; }
    .kpi-label { font-size: 0.85rem; color: #8b949e; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { 
        background: #161b22; border-radius: 8px; padding: 0.6rem 1.2rem;
        border: 1px solid #30363d;
    }
    .metric-row { display: flex; gap: 1rem; flex-wrap: wrap; }
    .section-header { 
        font-size: 1.3rem; font-weight: 600; color: #e6edf3; 
        margin: 1.5rem 0 0.8rem 0; padding-bottom: 0.5rem;
        border-bottom: 1px solid #30363d;
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem !important; }
</style>
""", unsafe_allow_html=True)

DATA_DIR = Path(__file__).parent / "data 2"
SYNTH_DIR = DATA_DIR / "synthetic_training_pairs" / "synthetic_pairs"

# ----- Data loading -----
@st.cache_data
def load_top_debug():
    with open(DATA_DIR / "top_debug_t1.json") as f:
        t1 = json.load(f)
    with open(DATA_DIR / "top_debug_t2.json") as f:
        t2 = json.load(f)
    return t1, t2

@st.cache_data
def load_synthetic_pair(pair_name: str):
    path = SYNTH_DIR / pair_name
    if not path.exists():
        return None, None
    with open(path) as f:
        data = json.load(f)
    return data.get("t1"), data.get("t2")

def get_pair_files():
    if not SYNTH_DIR.exists():
        return []
    return sorted([f.name for f in SYNTH_DIR.glob("pair_*.json")])

# ----- Network graph to Plotly -----
def graph_to_plotly(g, pos, mst_scores, bridges_set, aps_set, highlight_added=None, highlight_removed=None, highlight_modified=None):
    G = nx.Graph()
    for nid, node in g.nodes.items():
        G.add_node(nid, abr=node.abr, asbr=node.asbr)
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src != tgt:
            if src not in G: G.add_node(src, abr=False, asbr=False)
            if tgt not in G: G.add_node(tgt, abr=False, asbr=False)
            G.add_edge(src, tgt, cost=e.cost)
    if G.number_of_nodes() == 0:
        return go.Figure()
    if not pos:
        try:
            pos = nx.kamada_kawai_layout(G)
        except Exception:
            pos = nx.spring_layout(G, seed=42)
    highlight_added = highlight_added or set()
    highlight_removed = highlight_removed or set()
    highlight_modified = highlight_modified or set()
    mst_scores = mst_scores or {n: 0.5 for n in G.nodes}
    bridges_set = bridges_set or set()
    edge_trace = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        is_bridge = (u, v) in bridges_set or (v, u) in bridges_set
        edge_trace.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=2.5 if is_bridge else 1, color="#f85149" if is_bridge else "#30363d", dash="dash" if is_bridge else "solid"),
            hoverinfo="none",
            showlegend=False,
        ))
    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    colors = []
    sizes = []
    hover_text = []
    for n in G.nodes():
        score = mst_scores.get(n, 0)
        sizes.append(15 + score * 25)
        if n in highlight_added:
            colors.append("#3fb950")
        elif n in highlight_removed:
            colors.append("#f85149")
        elif n in highlight_modified:
            colors.append("#d29922")
        elif n in aps_set:
            colors.append("#f0883e")
        elif G.nodes[n].get("abr"):
            colors.append("#a371f7")
        elif G.nodes[n].get("asbr"):
            colors.append("#58a6ff")
        else:
            colors.append("#238636")
        role = []
        if G.nodes[n].get("abr"): role.append("ABR")
        if G.nodes[n].get("asbr"): role.append("ASBR")
        if n in aps_set: role.append("Articulation Point")
        hover_text.append(f"<b>{n}</b><br>MST importance: {score:.2f}<br>Roles: {', '.join(role) or 'Regular'}")
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="#e6edf3")),
        text=[n.split(".")[-1] if "." in n else n[:8] for n in G.nodes()],
        textposition="top center",
        textfont=dict(size=8),
        hovertext=hover_text,
        hoverinfo="text",
        showlegend=False,
    )
    fig = go.Figure(data=edge_trace + [node_trace])
    fig.update_layout(
        title="Network Topology",
        showlegend=False,
        hovermode="closest",
        margin=dict(b=20, l=20, r=20, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="rgba(13,17,23,1)",
        paper_bgcolor="rgba(13,17,23,1)",
        font=dict(color="#e6edf3"),
    )
    return fig

# ----- Sidebar -----
st.sidebar.header("📂 Data Source")
data_source = st.sidebar.radio(
    "Select dataset",
    ["top_debug (t1 vs t2)", "Synthetic pairs", "Upload JSON"],
    index=0,
)
use_oid_key = True
t1_raw, t2_raw = None, None

if data_source == "top_debug (t1 vs t2)":
    if DATA_DIR.exists():
        t1_raw, t2_raw = load_top_debug()
        use_oid_key = True
    else:
        st.sidebar.error("data 2/ not found")
elif data_source == "Synthetic pairs":
    pairs = get_pair_files()
    if pairs:
        sel = st.sidebar.selectbox("Pair", pairs, index=min(1, len(pairs) - 1))
        t1_raw, t2_raw = load_synthetic_pair(sel)
        use_oid_key = False
    else:
        st.sidebar.error("No synthetic pairs found")
elif data_source == "Upload JSON":
    up = st.sidebar.file_uploader("JSON with t1 and t2 snapshots", type="json", help="Expected: {\"t1\": [...], \"t2\": [...]}")
    if up:
        data = json.load(up)
        t1_raw = data.get("t1")
        t2_raw = data.get("t2")
        if t1_raw is None or t2_raw is None:
            st.sidebar.error("JSON must have 't1' and 't2' keys (arrays of node/edge objects)")
        else:
            use_oid_key = st.sidebar.checkbox("Use OID key (top_debug style)", value=False)

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Options")
n_clusters = st.sidebar.slider("Clustering: n_clusters", 2, 10, 5)
run_benchmark = st.sidebar.checkbox("Include 100k benchmark tab", value=False)

# ----- Main -----
if t1_raw is None or t2_raw is None:
    st.info("👈 Select a data source from the sidebar to begin.")
    st.stop()

with st.spinner("Running graph-centric pipeline (diff + graph model)..."):
    result, g1, g2, nd, ed = run_graph_centric_pipeline(t1_raw, t2_raw, use_oid_key=use_oid_key)

m = result["metadata"]
s = result["structural_impact"]
agg = result["aggregated_changes"]

# ----- Header -----
st.title("🔀 Graph Diff & Insights Dashboard")
st.caption("Significance-first: Diff → per-event scores → ranked for LLM → (optional passive GCN) → Structural → Anomalies")

# ----- KPI row -----
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Nodes (before → after)", f"{m['total_nodes_before']} → {m['total_nodes_after']}")
with col2:
    st.metric("Edges (before → after)", f"{m['total_edges_before']} → {m['total_edges_after']}")
with col3:
    st.metric("Compression", f"{m['diff_compression_ratio']*100:.1f}%")
with col4:
    st.metric("Execution", f"{m['execution_time_ms']} ms")
with col5:
    st.metric("Anomalies", len(result["flagged_anomalies"]))

# ----- Tabs -----
tabs_list = ["📊 Overview", "🕸️ Topology", "📈 Diff & Structural",
             "⭐ MST & Critical Nodes", "🎯 Clustering", "⚠️ Anomalies",
             "📝 LLM Digest", "🚀 Benchmark" if run_benchmark else "🚀 Benchmark (off)"]
tabs = st.tabs(tabs_list)
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = tabs[0], tabs[1], tabs[2], tabs[3], tabs[4], tabs[5], tabs[6], tabs[7]

with tab1:
    st.subheader("Overview")
    sig = result.get("significance")
    if sig:
        with st.expander("Significance (model-ranked events)", expanded=True):
            st.caption(sig.get("note", ""))
            st.json(sig.get("scorer", {}))
            rnk = sig.get("ranked_for_llm") or []
            if rnk:
                st.dataframe(pd.DataFrame(rnk), use_container_width=True)
    gm = result.get("graph_model")
    if gm:
        with st.expander("Passive GCN (optional)", expanded=False):
            st.json(gm)
    mh = result.get("model_hints")
    if mh:
        with st.expander("model_hints (v1)", expanded=False):
            st.json(mh)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Diff breakdown**")
        diff_data = {
            "Category": ["Node Modified", "Edge Modified", "Node Added", "Node Removed", "Edge Added", "Edge Removed"],
            "Count": [len(nd.modified), len(ed.modified), len(nd.added), len(nd.removed), len(ed.added), len(ed.removed)]
        }
        fig_diff = px.bar(pd.DataFrame(diff_data), x="Category", y="Count", color="Count",
                          color_continuous_scale="Blues")
        fig_diff.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3"))
        st.plotly_chart(fig_diff, use_container_width=True)
    with c2:
        st.markdown("**Structural metrics (before vs after)**")
        struct_data = pd.DataFrame({
            "Metric": ["Components", "Bridges", "Artic. Points", "Density×100"],
            "t1": [s["components_before"], s["bridge_edges_before"], s["articulation_points_before"], s["density_before"]*100],
            "t2": [s["components_after"], s["bridge_edges_after"], s["articulation_points_after"], s["density_after"]*100]
        })
        fig_struct = px.bar(struct_data, x="Metric", y=["t1", "t2"], barmode="group",
                            color_discrete_sequence=["#58a6ff", "#a371f7"])
        fig_struct.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3"))
        st.plotly_chart(fig_struct, use_container_width=True)
    st.markdown("**Facts**")
    facts = []
    if nd.added: facts.append(f"nodes_added:{len(nd.added)}")
    if nd.removed: facts.append(f"nodes_removed:{len(nd.removed)}")
    if nd.modified: facts.append(f"node_properties_changed:{len(nd.modified)}")
    if ed.added: facts.append(f"edges_added:{len(ed.added)}")
    if ed.removed: facts.append(f"edges_removed:{len(ed.removed)}")
    if ed.modified: facts.append(f"edge_properties_changed:{len(ed.modified)}")
    st.code(" ".join(facts) if facts else "No changes")

with tab2:
    st.subheader("Interactive Network Topology")
    adj = build_undirected_adj(g1)
    bridges_list = find_bridges(adj)
    # Map to node names if using IP-based adj
    def to_node(x):
        return g1.ip_to_node.get(x, x) if hasattr(g1, 'ip_to_node') else x
    bridges_set = {(to_node(a), to_node(b)) for a, b in bridges_list} | {(to_node(b), to_node(a)) for a, b in bridges_list}
    aps_set = {to_node(x) for x in find_articulation_points(adj)}
    mst_scores = result.get("mst_node_importance")
    if mst_scores:
        top_nodes = {x["node"]: x["score"] for x in mst_scores.get("top_critical", [])}
    else:
        G_nx = nx.Graph()
        for e in get_all_edges(g1):
            G_nx.add_edge(e.source, e.target, cost=e.cost)
        mst = nx.minimum_spanning_tree(G_nx, weight="cost") if G_nx.number_of_edges() else G_nx
        deg = dict(mst.degree()) if mst.number_of_edges() else {}
        mx = max(deg.values()) if deg else 1
        top_nodes = {n: deg.get(n, 0) / mx for n in G_nx.nodes()}
    added_nodes = {n.id for n in nd.added}
    removed_nodes = {n.id for n in nd.removed}
    modified_nodes = {pc.entity_id for pc in nd.modified}
    fig = graph_to_plotly(g1, None, top_nodes, bridges_set, aps_set,
                          highlight_removed=removed_nodes)
    fig2 = graph_to_plotly(g2, None, top_nodes, bridges_set, aps_set,
                           highlight_added=added_nodes, highlight_modified=modified_nodes)
    view = st.radio("View", ["t1 (before)", "t2 (after)", "Side by side"], horizontal=True)
    if view == "t1 (before)":
        st.plotly_chart(fig, use_container_width=True)
    elif view == "t2 (after)":
        st.plotly_chart(fig2, use_container_width=True)
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.plotly_chart(fig2, use_container_width=True)
    st.caption("🟢 Regular | 🟣 ABR | 🔵 ASBR | 🟠 Articulation Point | 🔴 Removed | 🟡 Modified | — Bridge edge")

with tab3:
    st.subheader("Diff & Structural")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Protocol domains**")
        pd_df = pd.DataFrame([
            {"Protocol": p, **v} for p, v in agg.get("protocol_domains", {}).items()
        ])
        if not pd_df.empty:
            st.dataframe(pd_df, use_container_width=True)
        else:
            st.info("No protocol changes")
    with c2:
        st.markdown("**Cost drift**")
        cc = agg.get("config_drift", {}).get("cost_changes", {})
        if cc:
            st.json(cc)
        else:
            st.info("No cost changes")
    st.markdown("**Area edge churn**")
    aec = agg.get("config_drift", {}).get("area_edge_churn", {})
    if aec:
        st.dataframe(pd.DataFrame(aec).T, use_container_width=True)
    else:
        st.info("No area churn")

with tab4:
    st.subheader("MST Node Importance")
    mst = result.get("mst_node_importance")
    if mst:
        top = mst.get("top_critical", [])
        num_crit = mst.get("num_critical_ge_05", 0)
        st.metric("Critical nodes (score ≥ 0.5)", num_crit)
        if top:
            df = pd.DataFrame(top)
            st.dataframe(df, use_container_width=True)
            fig_mst = px.bar(df, x="node", y="score", color="score", color_continuous_scale="Oranges")
            fig_mst.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3"))
            st.plotly_chart(fig_mst, use_container_width=True)
    else:
        st.info("MST importance not computed (graph > 50k nodes)")

with tab5:
    st.subheader("Change Vector Clustering")
    all_outputs = [result]
    pair_files_list = get_pair_files()[:20]
    progress = st.progress(0) if pair_files_list else None
    for i, pf in enumerate(pair_files_list):
        t1, t2 = load_synthetic_pair(pf)
        if t1 and t2:
            out, _, _, _, _ = run_pipeline(t1, t2, use_oid_key=False)
            all_outputs.append(out)
        if progress:
            progress.progress((i + 1) / len(pair_files_list))
    if progress:
        progress.empty()
    clustering = cluster_change_vectors(all_outputs, n_clusters=n_clusters)
    if "error" in clustering:
        st.warning(clustering["error"])
    else:
        st.metric("Vectors clustered", clustering["n_vectors"])
        clusters = clustering.get("clusters", [])
        if clusters:
            df_cl = pd.DataFrame([{"Cluster": c["cluster_id"], "Size": c["size"], "Pattern": c["pattern_label"],
                                  "Top anomalies": str(c["dominant_anomalies"][:2])} for c in clusters])
            st.dataframe(df_cl, use_container_width=True)
            fig_cl = px.bar(df_cl, x="Cluster", y="Size", color="Pattern",
                            color_discrete_sequence=px.colors.qualitative.Set2)
            fig_cl.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf3"))
            st.plotly_chart(fig_cl, use_container_width=True)

with tab6:
    st.subheader("Anomaly Detection")
    anomalies = result["flagged_anomalies"]
    if anomalies:
        for i, a in enumerate(anomalies):
            with st.expander(f"⚠️ {a['type']} ({a.get('confidence', 'N/A')})", expanded=(i == 0)):
                st.json(a)
    else:
        st.success("No anomalies detected")

with tab7:
    st.subheader("LLM Digest (Ollama)")
    if summarize_with_ollama is None:
        st.warning("Run: pip install ollama")
    elif not check_ollama_running():
        st.warning("Ollama not running. Install: https://ollama.com — then run `ollama run llama3.2:3b`")
        st.code("curl http://localhost:11434/api/tags  # verify", language="bash")
    else:
        st.success("Ollama is running")
        available = list_available_models()
        if not available:
            st.warning("No models pulled yet. Download one first:")
            st.code("ollama pull llama3.2:3b   # ~2GB, fast\nollama pull mistral      # alternative\nollama list              # see what you have", language="bash")
        else:
            model = st.selectbox("Model", available, index=0)
            if st.button("Generate digest"):
                with st.spinner("Generating digest..."):
                    llm_out = summarize_with_ollama(result, model=model)
                if llm_out.get("error"):
                    st.error(llm_out["error"])
                else:
                    st.markdown("**Digest (5-8 sentences)**")
                    st.markdown(llm_out.get("digest", ""))
                    st.markdown("---")
                    st.markdown("**Detailed breakdown**")
                    st.markdown(llm_out.get("detailed", llm_out.get("raw", "")))

with tab8:
    if run_benchmark:
        st.subheader("100k Scale Benchmark")
        scale = st.selectbox("Scale", [10_000, 50_000, 100_000], index=0)
        if st.button("Run benchmark"):
            with st.spinner("Generating synthetic data & running pipeline..."):
                t1_synth, t2_synth = generate_synthetic(n_nodes=scale, avg_degree=4, n_changes=min(5000, scale//2))
                import time
                t0 = time.perf_counter()
                bench_result, _, _, _, _ = run_graph_centric_pipeline(t1_synth, t2_synth, use_oid_key=True)
                elapsed = (time.perf_counter() - t0) * 1000
            st.metric("Execution time", f"{elapsed:.0f} ms")
            st.metric("Target", "< 60,000 ms")
            st.success("PASS" if elapsed < 60000 else "FAIL")
            st.json(bench_result["metadata"])
    else:
        st.info("Enable 'Include 100k benchmark tab' in the sidebar to run benchmarks.")
