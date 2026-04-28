"""Plotly topology viz for Live Demo notebook."""
from __future__ import annotations

def show_fig(fig):
    """Display Plotly fig via HTML — bypasses nbformat MIME requirement."""
    from IPython.display import HTML, display
    display(HTML(fig.to_html(full_html=False, include_plotlyjs="cdn")))

def show_figs_side_by_side(fig1, fig2, title1="t1 (before)", title2="t2 (after)"):
    """Display two Plotly figs side by side — bypasses nbformat."""
    from IPython.display import HTML, display
    fig1 = fig1.update_layout(title=title1)
    fig2 = fig2.update_layout(title=title2)
    h1 = fig1.to_html(full_html=False, include_plotlyjs="cdn")
    h2 = fig2.to_html(full_html=False, include_plotlyjs=False)
    display(HTML(f'<div style="display:flex;gap:1rem;flex-wrap:wrap;"><div style="flex:1;min-width:400px;">{h1}</div><div style="flex:1;min-width:400px;">{h2}</div></div>'))

def graph_to_plotly(g, pos=None, mst_scores=None, bridges_set=None, aps_set=None,
                    highlight_added=None, highlight_removed=None, highlight_modified=None):
    import networkx as nx
    import plotly.graph_objects as go
    from pipeline import get_all_edges
    G = nx.Graph()
    for nid, node in g.nodes.items():
        G.add_node(nid, abr=node.abr, asbr=node.asbr)
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src != tgt:
            if src not in G:
                G.add_node(src, abr=False, asbr=False)
            if tgt not in G:
                G.add_node(tgt, abr=False, asbr=False)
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
    aps_set = aps_set or set()
    edge_trace = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        is_bridge = (u, v) in bridges_set or (v, u) in bridges_set
        edge_trace.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=2.5 if is_bridge else 1, color="#f85149" if is_bridge else "#30363d",
                      dash="dash" if is_bridge else "solid"),
            hoverinfo="none", showlegend=False,
        ))
    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    colors, sizes, hover_text = [], [], []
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
        if G.nodes[n].get("abr"):
            role.append("ABR")
        if G.nodes[n].get("asbr"):
            role.append("ASBR")
        if n in aps_set:
            role.append("Articulation Point")
        hover_text.append(f"<b>{n}</b><br>MST: {score:.2f}<br>{', '.join(role) or 'Regular'}")
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="#e6edf3")),
        text=[n.split(".")[-1] if "." in n else str(n)[:8] for n in G.nodes()],
        textposition="top center", textfont=dict(size=8),
        hovertext=hover_text, hoverinfo="text", showlegend=False,
    )
    fig = go.Figure(data=edge_trace + [node_trace])
    fig.update_layout(
        title="Network Topology",
        showlegend=False, hovermode="closest",
        margin=dict(b=20, l=20, r=20, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="rgba(13,17,23,1)", paper_bgcolor="rgba(13,17,23,1)",
        font=dict(color="#e6edf3"),
    )
    return fig
