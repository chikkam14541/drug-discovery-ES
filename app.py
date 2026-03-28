"""
Supply Chain GA Optimizer — Streamlit UI
=========================================
Run:  streamlit run app.py
"""

import sys
import os
import time
import math
import random
import copy
import threading
from typing import List, Dict, Optional

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd

# ── local imports ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from models import Supplier, Warehouse, Customer, SupplyChainNetwork, AllocationPlan
from genetic_algorithm import SupplyChainGA, GAConfig, Chromosome, FitnessEvaluator
from scenarios import ALL_SCENARIOS


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & GLOBAL STYLES
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Supply Chain GA Optimizer",
    page_icon="⛓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0b0f1a;
    --surface:   #111827;
    --border:    #1e2d45;
    --accent:    #f97316;
    --accent2:   #fb923c;
    --green:     #22d3a5;
    --red:       #f43f5e;
    --yellow:    #fbbf24;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --mono:      'Space Mono', monospace;
    --sans:      'Syne', sans-serif;
}

/* ── App background ── */
.stApp, .main {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text) !important;
    font-family: var(--sans) !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Selectbox / inputs ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: #0b0f1a !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    font-family: var(--mono) !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.6rem 1.6rem !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: var(--accent2) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(249,115,22,0.35) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: var(--mono) !important;
}
[data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: var(--mono) !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricDelta"] {
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border: none !important;
    padding: 0.6rem 1.2rem !important;
    transition: color 0.15s;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* ── DataFrames ── */
.stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}
.stDataFrame thead th {
    background: var(--surface) !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
.stDataFrame tbody td {
    font-family: var(--mono) !important;
    font-size: 0.82rem !important;
    color: var(--text) !important;
    background: var(--bg) !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--accent), var(--accent2)) !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Custom card ── */
.sc-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}
.sc-card-title {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 0.4rem;
}
.sc-hero {
    font-family: var(--sans);
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text);
    line-height: 1.1;
}
.sc-hero span { color: var(--accent); }
.sc-sub {
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.5rem;
}

/* ── Badge ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.badge-green  { background: rgba(34,211,165,0.15); color: #22d3a5; border: 1px solid rgba(34,211,165,0.3); }
.badge-orange { background: rgba(249,115,22,0.15); color: #f97316; border: 1px solid rgba(249,115,22,0.3); }
.badge-red    { background: rgba(244,63,94,0.15);  color: #f43f5e; border: 1px solid rgba(244,63,94,0.3);  }
.badge-blue   { background: rgba(96,165,250,0.15); color: #60a5fa; border: 1px solid rgba(96,165,250,0.3); }

/* ── Slider ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--accent) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
    color: var(--text) !important;
}

/* ── Alert / info boxes ── */
.stAlert {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTLY THEME
# ══════════════════════════════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0d1321",
    font=dict(family="Space Mono, monospace", color="#94a3b8", size=11),
    xaxis=dict(gridcolor="#1e2d45", linecolor="#1e2d45", zerolinecolor="#1e2d45"),
    yaxis=dict(gridcolor="#1e2d45", linecolor="#1e2d45", zerolinecolor="#1e2d45"),
    margin=dict(l=50, r=20, t=40, b=40),
    legend=dict(
        bgcolor="rgba(17,24,39,0.8)",
        bordercolor="#1e2d45",
        borderwidth=1,
        font=dict(size=10),
    ),
)

COLOR_SUPPLIER  = "#f97316"   # orange
COLOR_WAREHOUSE = "#60a5fa"   # blue
COLOR_CUSTOMER  = "#22d3a5"   # teal
COLOR_FLOW_IN   = "#f9731680"
COLOR_FLOW_OUT  = "#22d3a580"
ACCENT          = "#f97316"

# Service level coloring thresholds — fraction of the per-customer requirement.
# sl >= required                   → green (met)
# sl >= required * WARNING_SL_FACTOR → yellow (close, warn)
# sl <  required * WARNING_SL_FACTOR → red (failing)
WARNING_SL_FACTOR: float = 0.80


# ══════════════════════════════════════════════════════════════════════════════
#  STATE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "result":          None,
        "network":         None,
        "running":         False,
        "progress":        0.0,
        "gen_log":         [],
        "custom_suppliers":  [],
        "custom_warehouses": [],
        "custom_customers":  [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ══════════════════════════════════════════════════════════════════════════════
#  CHART BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def build_network_chart(network: SupplyChainNetwork, plan: Optional[AllocationPlan] = None) -> go.Figure:
    fig = go.Figure()

    # ── Flow lines (if plan provided) ──────────────────────────────────────
    if plan:
        # Supplier → Warehouse flows
        for sup in network.suppliers:
            for wh in network.warehouses:
                qty = plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0)
                if qty < 1.0:
                    continue
                opacity = min(0.85, 0.15 + qty / (network.total_supply_capacity() or 1) * 2)
                fig.add_trace(go.Scatter(
                    x=[sup.location[0], wh.location[0]],
                    y=[sup.location[1], wh.location[1]],
                    mode="lines",
                    line=dict(color=f"rgba(249,115,22,{opacity:.2f})", width=max(1, qty / 120)),
                    hoverinfo="skip",
                    showlegend=False,
                ))
        # Warehouse → Customer flows
        for wh in network.warehouses:
            if wh.id not in plan.open_warehouses:
                continue
            for cust in network.customers:
                qty = plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0)
                if qty < 1.0:
                    continue
                opacity = min(0.85, 0.15 + qty / (network.total_demand() or 1) * 2)
                fig.add_trace(go.Scatter(
                    x=[wh.location[0], cust.location[0]],
                    y=[wh.location[1], cust.location[1]],
                    mode="lines",
                    line=dict(color=f"rgba(34,211,165,{opacity:.2f})", width=max(1, qty / 80)),
                    hoverinfo="skip",
                    showlegend=False,
                ))

    # ── Suppliers ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=[s.location[0] for s in network.suppliers],
        y=[s.location[1] for s in network.suppliers],
        mode="markers+text",
        marker=dict(
            symbol="diamond",
            size=16,
            color=COLOR_SUPPLIER,
            line=dict(color="#7c3612", width=1.5),
        ),
        text=[s.id for s in network.suppliers],
        textposition="top center",
        textfont=dict(size=10, color=COLOR_SUPPLIER),
        name="Suppliers",
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Capacity: %{customdata[1]:,} units<br>"
            "Unit cost: $%{customdata[2]}<br>"
            "Lead time: %{customdata[3]} days<br>"
            "Reliability: %{customdata[4]:.0%}<extra></extra>"
        ),
        customdata=[[s.name, s.capacity, s.unit_cost, s.lead_time, s.reliability]
                    for s in network.suppliers],
    ))

    # ── Warehouses ────────────────────────────────────────────────────────
    open_ids = plan.open_warehouses if plan else [w.id for w in network.warehouses]
    for wh in network.warehouses:
        is_open = wh.id in open_ids
        fig.add_trace(go.Scatter(
            x=[wh.location[0]],
            y=[wh.location[1]],
            mode="markers+text",
            marker=dict(
                symbol="square",
                size=18 if is_open else 12,
                color=COLOR_WAREHOUSE if is_open else "#334155",
                line=dict(
                    color=COLOR_WAREHOUSE if is_open else "#475569",
                    width=2 if is_open else 1,
                ),
            ),
            text=[wh.id],
            textposition="bottom center",
            textfont=dict(size=10, color=COLOR_WAREHOUSE if is_open else "#475569"),
            name=f"Warehouse ({('Open' if is_open else 'Closed')})",
            showlegend=False,
            hovertemplate=(
                f"<b>{wh.name}</b><br>"
                f"Status: {'🟢 Open' if is_open else '🔴 Closed'}<br>"
                f"Capacity: {wh.capacity:,} units<br>"
                f"Fixed cost: ${wh.fixed_cost:,.0f}<br>"
                f"Handling: ${wh.handling_cost}/unit<extra></extra>"
            ),
        ))

    # ── Customers ─────────────────────────────────────────────────────────
    sl_map = {}
    if plan:
        for cust in network.customers:
            received = sum(plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0)
                           for wh in network.warehouses)
            sl_map[cust.id] = min(1.0, received / cust.demand) if cust.demand > 0 else 1.0

    cust_colors = []
    for c in network.customers:
        sl = sl_map.get(c.id, None)
        if sl is None:
            cust_colors.append(COLOR_CUSTOMER)
        elif sl >= c.service_level:
            cust_colors.append(COLOR_CUSTOMER)
        elif sl >= c.service_level * WARNING_SL_FACTOR:
            cust_colors.append("#fbbf24")
        else:
            cust_colors.append("#f43f5e")

    fig.add_trace(go.Scatter(
        x=[c.location[0] for c in network.customers],
        y=[c.location[1] for c in network.customers],
        mode="markers+text",
        marker=dict(
            symbol="circle",
            size=13,
            color=cust_colors,
            line=dict(color="#0b0f1a", width=1),
        ),
        text=[c.id for c in network.customers],
        textposition="top right",
        textfont=dict(size=9, color="#94a3b8"),
        name="Customers",
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Demand: %{customdata[1]:,} units<br>"
            "Service level req: %{customdata[2]:.0%}<extra></extra>"
        ),
        customdata=[[c.name, c.demand, c.service_level] for c in network.customers],
    ))

    # ── Legend placeholders ───────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
        marker=dict(symbol="square", size=10, color=COLOR_WAREHOUSE),
        name="Warehouse (Open)"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
        marker=dict(symbol="square", size=10, color="#334155"),
        name="Warehouse (Closed)"))

    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=500,
        title=dict(text="Supply Chain Network", font=dict(size=14, color="#e2e8f0"), x=0.01),
        hovermode="closest",
        xaxis=dict(**PLOTLY_LAYOUT["xaxis"], title="X Coordinate", range=[-5, 108]),
        yaxis=dict(**PLOTLY_LAYOUT["yaxis"], title="Y Coordinate", range=[-5, 108]),
    )
    fig.update_layout(**layout)
    return fig


def build_convergence_chart(history) -> go.Figure:
    gens   = [h.generation for h in history]
    best   = [h.best_fitness for h in history]
    avg    = [h.avg_fitness for h in history]
    worst  = [h.worst_fitness for h in history]
    div    = [h.diversity for h in history]
    mut    = [h.mutation_rate for h in history]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Fitness Convergence", "Population Diversity",
                        "Mutation Rate", "Open Warehouses"),
        vertical_spacing=0.18,
        horizontal_spacing=0.12,
    )

    # Convergence
    fig.add_trace(go.Scatter(x=gens, y=worst, name="Worst",
        line=dict(color="#334155", width=1), fill=None, showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=gens, y=avg, name="Avg",
        line=dict(color="#60a5fa", width=1.5, dash="dot"), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=gens, y=worst, fill="tonexty",
        fillcolor="rgba(51,65,85,0.2)", line=dict(width=0),
        showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=gens, y=best, name="Best",
        line=dict(color=ACCENT, width=2.5), showlegend=True), row=1, col=1)

    # Diversity
    fig.add_trace(go.Scatter(x=gens, y=div, name="Diversity",
        line=dict(color="#a78bfa", width=1.5),
        fill="tozeroy", fillcolor="rgba(167,139,250,0.1)",
        showlegend=False), row=1, col=2)

    # Mutation rate
    fig.add_trace(go.Scatter(x=gens, y=mut, name="Mutation Rate",
        line=dict(color="#fbbf24", width=1.5),
        fill="tozeroy", fillcolor="rgba(251,191,36,0.1)",
        showlegend=False), row=2, col=1)

    # Open warehouses
    open_wh = [h.open_warehouses for h in history]
    fig.add_trace(go.Scatter(x=gens, y=open_wh, name="Open WH",
        line=dict(color=COLOR_WAREHOUSE, width=1.5),
        mode="lines+markers", marker=dict(size=3),
        showlegend=False), row=2, col=2)

    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=480,
        title=dict(text="GA Optimization Progress", font=dict(size=14, color="#e2e8f0"), x=0.01),
    )
    fig.update_layout(**layout)

    for ax in ["xaxis", "xaxis2", "xaxis3", "xaxis4",
               "yaxis", "yaxis2", "yaxis3", "yaxis4"]:
        fig.update_layout(**{ax: dict(
            gridcolor="#1e2d45", linecolor="#1e2d45",
            zerolinecolor="#1e2d45", color="#64748b",
        )})

    for ann in fig.layout.annotations:
        ann.font.color = "#94a3b8"
        ann.font.size = 11

    return fig


def build_cost_pie(breakdown: dict) -> go.Figure:
    labels = ["Procurement", "Inbound Transport", "Outbound Transport", "Warehouse Fixed", "Handling"]
    keys   = ["procurement", "inbound_transport", "outbound_transport", "warehouse_fixed", "handling"]
    values = [breakdown[k] for k in keys]
    colors = [ACCENT, "#60a5fa", "#22d3a5", "#a78bfa", "#fbbf24"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0b0f1a", width=2)),
        textfont=dict(family="Space Mono", size=10),
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{percent}<extra></extra>",
    ))
    fig.add_annotation(
        text=f"${breakdown['total']:,.0f}",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color="#e2e8f0", family="Space Mono"),
    )
    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=340,
        title=dict(text="Cost Breakdown", font=dict(size=13, color="#e2e8f0"), x=0.01),
        showlegend=True,
        legend=dict(
            orientation="v", x=1.02, y=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=9),
        ),
    )
    fig.update_layout(**layout)
    return fig


def build_service_level_chart(service_levels: dict, customers) -> go.Figure:
    cust_ids = list(service_levels.keys())
    sls = [service_levels[c] * 100 for c in cust_ids]
    reqs = {c.id: c.service_level * 100 for c in customers}
    # Fall back to 90 % if a customer id is somehow missing
    req_vals = [reqs.get(c, 90.0) for c in cust_ids]

    colors = [
        "#22d3a5" if sl >= req
        else ("#fbbf24" if sl >= req * WARNING_SL_FACTOR else "#f43f5e")
        for sl, req in zip(sls, req_vals)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cust_ids, y=sls,
        marker=dict(color=colors, line=dict(color="#0b0f1a", width=1)),
        name="Achieved",
        hovertemplate="<b>%{x}</b><br>Service Level: %{y:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=cust_ids, y=req_vals,
        mode="lines+markers",
        line=dict(color="#f43f5e", width=1.5, dash="dash"),
        marker=dict(symbol="line-ew", size=8, color="#f43f5e"),
        name="Required",
    ))

    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=300,
        title=dict(text="Customer Service Levels", font=dict(size=13, color="#e2e8f0"), x=0.01),
        yaxis=dict(**PLOTLY_LAYOUT["yaxis"], title="Fill Rate (%)", range=[0, 105]),
        xaxis=dict(**PLOTLY_LAYOUT["xaxis"], title="Customer"),
        barmode="group",
    )
    fig.update_layout(**layout)
    return fig


def build_flow_sankey(network: SupplyChainNetwork, plan: AllocationPlan) -> go.Figure:
    nodes = (
        [s.id for s in network.suppliers] +
        [w.id for w in network.warehouses] +
        [c.id for c in network.customers]
    )
    node_idx = {n: i for i, n in enumerate(nodes)}
    n_s = len(network.suppliers)
    n_w = len(network.warehouses)

    node_colors = (
        [COLOR_SUPPLIER]  * len(network.suppliers) +
        [COLOR_WAREHOUSE] * len(network.warehouses) +
        [COLOR_CUSTOMER]  * len(network.customers)
    )

    sources, targets, values, link_colors = [], [], [], []

    for sup in network.suppliers:
        for wh in network.warehouses:
            qty = plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0)
            if qty > 0.5:
                sources.append(node_idx[sup.id])
                targets.append(node_idx[wh.id])
                values.append(round(qty, 1))
                link_colors.append("rgba(249,115,22,0.35)")

    for wh in network.warehouses:
        for cust in network.customers:
            qty = plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0)
            if qty > 0.5:
                sources.append(node_idx[wh.id])
                targets.append(node_idx[cust.id])
                values.append(round(qty, 1))
                link_colors.append("rgba(34,211,165,0.35)")

    fig = go.Figure(go.Sankey(
        node=dict(
            label=nodes,
            color=node_colors,
            pad=20,
            thickness=18,
            line=dict(color="#0b0f1a", width=0.5),
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=link_colors,
            hovertemplate="%{source.label} → %{target.label}: %{value:.0f} units<extra></extra>",
        ),
        arrangement="snap",
    ))
    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=420,
        title=dict(text="Material Flow (Sankey Diagram)", font=dict(size=13, color="#e2e8f0"), x=0.01),
        font=dict(family="Space Mono", size=10, color="#94a3b8"),
    )
    fig.update_layout(**layout)
    return fig


def build_allocation_heatmap(network: SupplyChainNetwork, plan: AllocationPlan) -> go.Figure:
    wh_ids  = [w.id for w in network.warehouses]
    cust_ids = [c.id for c in network.customers]
    z = [
        [plan.warehouse_alloc.get(wh, {}).get(cust, 0) for cust in cust_ids]
        for wh in wh_ids
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=cust_ids,
        y=wh_ids,
        colorscale=[
            [0.0, "#0b0f1a"],
            [0.01, "#1e2d45"],
            [0.3, "#7c3612"],
            [0.7, ACCENT],
            [1.0, "#fb923c"],
        ],
        hovertemplate="<b>%{y} → %{x}</b><br>%{z:.1f} units<extra></extra>",
        colorbar=dict(
            tickfont=dict(family="Space Mono", size=9, color="#64748b"),
            outlinewidth=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    ))
    layout = dict(PLOTLY_LAYOUT)
    layout.update(
        height=300,
        title=dict(text="Warehouse → Customer Allocation (units)", font=dict(size=13, color="#e2e8f0"), x=0.01),
        xaxis=dict(**PLOTLY_LAYOUT["xaxis"], title="Customer"),
        yaxis=dict(**PLOTLY_LAYOUT["yaxis"], title="Warehouse"),
    )
    fig.update_layout(**layout)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> dict:
    st.sidebar.markdown("""
    <div style='padding: 0.5rem 0 1.2rem 0;'>
      <div style='font-family: Syne, sans-serif; font-size: 1.15rem; font-weight: 800;
                  color: #e2e8f0; letter-spacing: -0.01em;'>
        ⛓ SC<span style='color:#f97316;'>GA</span> Optimizer
      </div>
      <div style='font-family: Space Mono; font-size: 0.65rem; color: #475569;
                  text-transform: uppercase; letter-spacing: 0.1em; margin-top: 2px;'>
        Genetic Algorithm Engine v1.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**📦 SCENARIO**")

    scenario_descriptions = {
        "small":         "2 suppliers · 3 warehouses · 4 customers",
        "medium":        "4 suppliers · 6 warehouses · 8 customers",
        "large":         "6 suppliers · 10 warehouses · 15 customers",
        "disruption":    "Supply disruption stress test",
        "cost_vs_speed": "Cost vs speed trade-off",
        "custom":        "Build your own network",
    }

    scenario = st.sidebar.selectbox(
        "Scenario",
        options=list(scenario_descriptions.keys()),
        format_func=lambda x: x.replace("_", " ").title(),
    )
    st.sidebar.caption(scenario_descriptions[scenario])

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🧬 GA PARAMETERS**")

    pop_size = st.sidebar.slider("Population Size", 20, 200, 80, 10)
    max_gens = st.sidebar.slider("Max Generations", 20, 500, 150, 10)
    cx_rate  = st.sidebar.slider("Crossover Rate", 0.5, 1.0, 0.85, 0.05)
    mut_rate = st.sidebar.slider("Mutation Rate",  0.05, 0.5, 0.15, 0.01)
    elite    = st.sidebar.slider("Elite Count",    1, 20, 5, 1)
    tourn_k  = st.sidebar.slider("Tournament Size", 2, 15, 5, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**⚙️ ADVANCED**")

    adaptive = st.sidebar.toggle("Adaptive Mutation", value=True)
    stag_thr = st.sidebar.slider("Stagnation Threshold", 5, 50, 20, 5,
                                  disabled=not adaptive)
    mut_max   = st.sidebar.slider("Mutation Rate Cap",   0.2, 1.0, 0.50, 0.05,
                                   disabled=not adaptive)
    mut_boost = st.sidebar.slider("Mutation Boost ×",    1.0, 3.0, 1.30, 0.05,
                                   disabled=not adaptive)
    mut_decay = st.sidebar.slider("Mutation Decay /gen", 0.90, 1.00, 0.99, 0.005,
                                   disabled=not adaptive, format="%.3f")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🔬 OPERATOR PARAMS**")
    blend_alpha  = st.sidebar.slider("BLX-α (crossover range)", 0.0, 1.0, 0.30, 0.05)
    cx_blend_p   = st.sidebar.slider("BLX-α vs Arithmetic prob", 0.0, 1.0, 0.50, 0.05)
    mut_std      = st.sidebar.slider("Mutation Std Dev", 0.01, 0.50, 0.10, 0.01)
    wh_init_prob = st.sidebar.slider("Warehouse Init Open Prob", 0.1, 1.0, 0.70, 0.05)
    callback_int = st.sidebar.slider("Live Update Interval (gens)", 1, 20, 5, 1)

    st.sidebar.markdown("---")
    seed_val = st.sidebar.number_input("Random Seed (0 = random)", 0, 99999, 42)
    seed     = int(seed_val) if seed_val > 0 else None

    st.sidebar.markdown("---")
    st.sidebar.markdown("**💰 PENALTY WEIGHTS**")
    pen_demand = st.sidebar.number_input("Unmet Demand Penalty",   100, 100000, 1000, 100)
    pen_cap    = st.sidebar.number_input("Capacity Viol. Penalty", 100, 100000, 500,  100)
    pen_lead   = st.sidebar.number_input("Lead Time Penalty",       10,  10000, 50,   10)
    target_lt  = st.sidebar.slider("Target Lead Time (days)", 1, 30, 5)

    return dict(
        scenario=scenario,
        population_size=pop_size,
        max_generations=max_gens,
        crossover_rate=cx_rate,
        mutation_rate=mut_rate,
        elite_count=elite,
        tournament_size=tourn_k,
        adaptive_mutation=adaptive,
        stagnation_threshold=stag_thr,
        mutation_max=mut_max,
        mutation_boost=mut_boost,
        mutation_decay=mut_decay,
        blend_alpha=blend_alpha,
        crossover_blend_prob=cx_blend_p,
        mutation_std=mut_std,
        warehouse_init_prob=wh_init_prob,
        callback_interval=callback_int,
        seed=seed,
        penalty_unmet_demand=float(pen_demand),
        penalty_capacity_violation=float(pen_cap),
        penalty_lead_time=float(pen_lead),
        target_lead_time=target_lt,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM NETWORK BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def render_custom_builder():
    st.markdown("### 🔧 Custom Network Builder")
    st.caption("Define your own suppliers, warehouses, and customers.")

    tab_s, tab_w, tab_c = st.tabs(["Suppliers", "Warehouses", "Customers"])

    with tab_s:
        st.markdown("#### Add Supplier")
        c1, c2, c3, c4, c5 = st.columns(5)
        s_id  = c1.text_input("ID",          "S1",    key="ns_id")
        s_cap = c2.number_input("Capacity",  100, 10000, 500, key="ns_cap")
        s_cst = c3.number_input("Unit Cost", 1.0, 100.0, 8.0, key="ns_cost", format="%.1f")
        s_lt  = c4.number_input("Lead Time (days)", 1, 30, 2, key="ns_lt")
        s_rel = c5.slider("Reliability", 0.5, 1.0, 0.95, key="ns_rel")
        cx, cy = st.columns(2)
        sx = cx.number_input("X Coord", 0.0, 100.0, 10.0, key="ns_x")
        sy = cy.number_input("Y Coord", 0.0, 100.0, 10.0, key="ns_y")

        if st.button("➕ Add Supplier"):
            dup = any(s.id == s_id for s in st.session_state.custom_suppliers)
            if dup:
                st.error(f"Supplier ID '{s_id}' already exists.")
            else:
                st.session_state.custom_suppliers.append(
                    Supplier(s_id, s_id, (sx, sy), s_cap, s_cst, s_lt, s_rel)
                )
                st.success(f"Supplier {s_id} added!")

        if st.session_state.custom_suppliers:
            df = pd.DataFrame([{
                "ID": s.id, "Capacity": s.capacity,
                "Unit Cost": s.unit_cost, "Lead Time": s.lead_time,
                "Reliability": s.reliability, "X": s.location[0], "Y": s.location[1],
            } for s in st.session_state.custom_suppliers])
            st.dataframe(df, width='stretch', hide_index=True)
            if st.button("🗑 Clear Suppliers"):
                st.session_state.custom_suppliers = []

    with tab_w:
        st.markdown("#### Add Warehouse")
        c1, c2, c3, c4 = st.columns(4)
        w_id  = c1.text_input("ID",           "W1",   key="nw_id")
        w_cap = c2.number_input("Capacity",   100, 10000, 500,  key="nw_cap")
        w_fix = c3.number_input("Fixed Cost", 100, 50000, 2000, key="nw_fix")
        w_hdl = c4.number_input("Handling/unit", 0.1, 10.0, 1.0, key="nw_hdl", format="%.1f")
        cx, cy = st.columns(2)
        wx = cx.number_input("X Coord", 0.0, 100.0, 50.0, key="nw_x")
        wy = cy.number_input("Y Coord", 0.0, 100.0, 50.0, key="nw_y")

        if st.button("➕ Add Warehouse"):
            dup = any(w.id == w_id for w in st.session_state.custom_warehouses)
            if dup:
                st.error(f"Warehouse ID '{w_id}' already exists.")
            else:
                st.session_state.custom_warehouses.append(
                    Warehouse(w_id, w_id, (wx, wy), w_cap, w_fix, w_hdl)
                )
                st.success(f"Warehouse {w_id} added!")

        if st.session_state.custom_warehouses:
            df = pd.DataFrame([{
                "ID": w.id, "Capacity": w.capacity,
                "Fixed Cost": w.fixed_cost, "Handling": w.handling_cost,
                "X": w.location[0], "Y": w.location[1],
            } for w in st.session_state.custom_warehouses])
            st.dataframe(df, width='stretch', hide_index=True)
            if st.button("🗑 Clear Warehouses"):
                st.session_state.custom_warehouses = []

    with tab_c:
        st.markdown("#### Add Customer")
        c1, c2, c3 = st.columns(3)
        cu_id  = c1.text_input("ID",      "C1",   key="nc_id")
        cu_dem = c2.number_input("Demand", 10, 5000, 200, key="nc_dem")
        cu_sl  = c3.slider("Service Level Req.", 0.5, 1.0, 0.90, key="nc_sl")
        cx, cy = st.columns(2)
        cux = cx.number_input("X Coord", 0.0, 100.0, 90.0, key="nc_x")
        cuy = cy.number_input("Y Coord", 0.0, 100.0, 90.0, key="nc_y")

        if st.button("➕ Add Customer"):
            dup = any(c.id == cu_id for c in st.session_state.custom_customers)
            if dup:
                st.error(f"Customer ID '{cu_id}' already exists.")
            else:
                st.session_state.custom_customers.append(
                    Customer(cu_id, cu_id, (cux, cuy), cu_dem, 0.0, cu_sl)
                )
                st.success(f"Customer {cu_id} added!")

        if st.session_state.custom_customers:
            df = pd.DataFrame([{
                "ID": c.id, "Demand": c.demand,
                "Service Level": c.service_level,
                "X": c.location[0], "Y": c.location[1],
            } for c in st.session_state.custom_customers])
            st.dataframe(df, width='stretch', hide_index=True)
            if st.button("🗑 Clear Customers"):
                st.session_state.custom_customers = []

    return (
        st.session_state.custom_suppliers,
        st.session_state.custom_warehouses,
        st.session_state.custom_customers,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def render_results(result):
    plan    = result.best_plan
    network = result.network
    bd      = result.cost_breakdown()
    sls     = result.service_levels()

    # ── KPI row ────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Cost",       f"${bd['total']:,.0f}")
    k2.metric("Generations",      len(result.history))
    k3.metric("Open Warehouses",  len(plan.open_warehouses))
    avg_sl = sum(sls.values()) / len(sls) if sls else 0
    k4.metric("Avg Service Level", f"{avg_sl:.1%}")
    k5.metric("Runtime", f"{result.elapsed_seconds:.2f}s")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Network map + Cost pie ──────────────────────────────────────
    col_map, col_pie = st.columns([3, 2])
    with col_map:
        st.plotly_chart(build_network_chart(network, plan),
                        width='stretch', config={"displayModeBar": False},
                        key="res_network_map")
    with col_pie:
        st.plotly_chart(build_cost_pie(bd),
                        width='stretch', config={"displayModeBar": False},
                        key="res_cost_pie")

    # ── Row 2: Convergence ─────────────────────────────────────────────────
    st.plotly_chart(build_convergence_chart(result.history),
                    width='stretch', config={"displayModeBar": False},
                    key="res_convergence")

    # ── Row 3: Service levels + Sankey ────────────────────────────────────
    col_sl, col_sk = st.columns([2, 3])
    with col_sl:
        st.plotly_chart(build_service_level_chart(sls, network.customers),
                        width='stretch', config={"displayModeBar": False},
                        key="res_service_levels")
    with col_sk:
        st.plotly_chart(build_flow_sankey(network, plan),
                        width='stretch', config={"displayModeBar": False},
                        key="res_sankey")

    # ── Row 4: Allocation heatmap ──────────────────────────────────────────
    st.plotly_chart(build_allocation_heatmap(network, plan),
                    width='stretch', config={"displayModeBar": False},
                    key="res_heatmap")

    # ── Detailed tables ───────────────────────────────────────────────────
    with st.expander("📋 Full Allocation Tables", expanded=False):
        st.markdown("**Supplier → Warehouse (units shipped)**")
        sw_data = {}
        for sup in network.suppliers:
            sw_data[sup.id] = {
                wh.id: round(plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0), 1)
                for wh in network.warehouses
            }
        st.dataframe(pd.DataFrame(sw_data).T, width='stretch')

        st.markdown("**Warehouse → Customer (units shipped)**")
        wc_data = {}
        for wh in network.warehouses:
            wc_data[wh.id] = {
                cust.id: round(plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0), 1)
                for cust in network.customers
            }
        st.dataframe(pd.DataFrame(wc_data).T, width='stretch')

    with st.expander("📊 Generation History", expanded=False):
        hist_df = pd.DataFrame([{
            "Gen":        h.generation,
            "Best":       round(h.best_fitness, 1),
            "Avg":        round(h.avg_fitness, 1),
            "Worst":      round(h.worst_fitness, 1),
            "Diversity":  round(h.diversity, 1),
            "Mutation":   round(h.mutation_rate, 4),
            "Open WH":    h.open_warehouses,
        } for h in result.history])
        st.dataframe(hist_df, width='stretch', hide_index=True,
                     height=300)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    params = render_sidebar()

    # ── Hero header ────────────────────────────────────────────────────────
    st.markdown("""
    <div style='padding: 1.5rem 0 0.5rem 0;'>
      <div class='sc-hero'>Supply Chain <span>Optimizer</span></div>
      <div class='sc-sub'>Genetic Algorithm · Multi-Echelon Network · Cost & Service Level Optimization</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # ── Resolve network ────────────────────────────────────────────────────
    scenario = params["scenario"]
    network  = None

    if scenario == "custom":
        sups, whs, custs = render_custom_builder()
        if sups and whs and custs:
            network = SupplyChainNetwork(sups, whs, custs)
            network.build_routes()
        else:
            st.info("Add at least one supplier, warehouse, and customer to run optimization.")
            return
    else:
        network = ALL_SCENARIOS[scenario]()

    st.session_state.network = network

    # ── Network preview ────────────────────────────────────────────────────
    if scenario != "custom":
        with st.expander("🗺 Network Preview", expanded=False):
            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.plotly_chart(
                    build_network_chart(network),
                    width='stretch',
                    config={"displayModeBar": False},
                    key="preview_network_map",
                )
            with col_b:
                st.markdown(f"""
                <div class='sc-card'>
                  <div class='sc-card-title'>Network Stats</div>
                  <table style='width:100%;font-family:Space Mono;font-size:0.8rem;'>
                    <tr><td style='color:#64748b;padding:3px 0'>Suppliers</td>
                        <td style='color:#f97316;text-align:right;'><b>{len(network.suppliers)}</b></td></tr>
                    <tr><td style='color:#64748b;padding:3px 0'>Warehouses</td>
                        <td style='color:#60a5fa;text-align:right;'><b>{len(network.warehouses)}</b></td></tr>
                    <tr><td style='color:#64748b;padding:3px 0'>Customers</td>
                        <td style='color:#22d3a5;text-align:right;'><b>{len(network.customers)}</b></td></tr>
                    <tr><td style='color:#64748b;padding:3px 0'>Routes</td>
                        <td style='color:#e2e8f0;text-align:right;'><b>{len(network.routes)}</b></td></tr>
                    <tr style='border-top:1px solid #1e2d45;'></tr>
                    <tr><td style='color:#64748b;padding:6px 0 3px 0'>Total Demand</td>
                        <td style='color:#e2e8f0;text-align:right;'><b>{network.total_demand():,.0f} units</b></td></tr>
                    <tr><td style='color:#64748b;padding:3px 0'>Supply Cap</td>
                        <td style='color:#e2e8f0;text-align:right;'><b>{network.total_supply_capacity():,.0f} units</b></td></tr>
                    <tr><td style='color:#64748b;padding:3px 0'>WH Capacity</td>
                        <td style='color:#e2e8f0;text-align:right;'><b>{network.total_warehouse_capacity():,.0f} units</b></td></tr>
                  </table>
                </div>
                """, unsafe_allow_html=True)

                # Supplier table
                sup_df = pd.DataFrame([{
                    "ID": s.id, "Capacity": s.capacity,
                    "Unit Cost": f"${s.unit_cost}", "Lead Time": f"{s.lead_time}d",
                    "Reliability": f"{s.reliability:.0%}",
                } for s in network.suppliers])
                st.dataframe(sup_df, width='stretch', hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Run button ─────────────────────────────────────────────────────────
    col_run, col_info = st.columns([2, 5])
    with col_run:
        run_clicked = st.button("🚀 RUN OPTIMIZATION", width='stretch')
    with col_info:
        st.markdown(f"""
        <div style='font-family:Space Mono;font-size:0.75rem;color:#64748b;
                    padding:0.6rem 0;line-height:1.8;'>
          Pop: <span style='color:#f97316'>{params['population_size']}</span> &nbsp;·&nbsp;
          Gens: <span style='color:#f97316'>{params['max_generations']}</span> &nbsp;·&nbsp;
          CX: <span style='color:#f97316'>{params['crossover_rate']}</span> &nbsp;·&nbsp;
          Mut: <span style='color:#f97316'>{params['mutation_rate']}</span> &nbsp;·&nbsp;
          Elite: <span style='color:#f97316'>{params['elite_count']}</span> &nbsp;·&nbsp;
          Adaptive: <span style='color:#{"22d3a5" if params["adaptive_mutation"] else "f43f5e"}'>
          {"ON" if params["adaptive_mutation"] else "OFF"}</span>
        </div>
        """, unsafe_allow_html=True)

    # ── Run GA ─────────────────────────────────────────────────────────────
    if run_clicked:
        cfg = GAConfig(
            population_size            = params["population_size"],
            max_generations            = params["max_generations"],
            crossover_rate             = params["crossover_rate"],
            crossover_blend_prob       = params["crossover_blend_prob"],
            blend_alpha                = params["blend_alpha"],
            mutation_rate              = params["mutation_rate"],
            mutation_std               = params["mutation_std"],
            mutation_max               = params["mutation_max"],
            mutation_boost             = params["mutation_boost"],
            mutation_decay             = params["mutation_decay"],
            elite_count                = params["elite_count"],
            tournament_size            = params["tournament_size"],
            adaptive_mutation          = params["adaptive_mutation"],
            stagnation_threshold       = params["stagnation_threshold"],
            warehouse_init_prob        = params["warehouse_init_prob"],
            callback_interval          = params["callback_interval"],
            seed                       = params["seed"],
            penalty_unmet_demand       = params["penalty_unmet_demand"],
            penalty_capacity_violation = params["penalty_capacity_violation"],
            penalty_lead_time          = params["penalty_lead_time"],
            target_lead_time           = params["target_lead_time"],
            verbose                    = False,
        )

        # ── Live progress UI ──────────────────────────────────────────────
        progress_bar = st.progress(0.0, text="Initializing population...")
        status_box   = st.empty()
        live_chart   = st.empty()
        start_time   = time.time()
        history_live: list = []

        def on_generation(gen: int, stats, best_chrom):
            """Callback fired by SupplyChainGA.run() every cfg.callback_interval gens."""
            history_live.append(stats)
            pct     = (gen + 1) / cfg.max_generations
            elapsed = time.time() - start_time
            progress_bar.progress(pct, text=f"Generation {gen + 1} / {cfg.max_generations}")
            status_box.markdown(
                f"<div style='display:flex;gap:2rem;font-family:Space Mono;"
                f"font-size:0.78rem;padding:0.5rem 0;'>"
                f"<span>Gen: <b style='color:#f97316'>{gen + 1}</b></span>"
                f"<span>Best: <b style='color:#22d3a5'>${best_chrom.fitness:,.1f}</b></span>"
                f"<span>Open WH: <b style='color:#60a5fa'>{stats.open_warehouses}</b></span>"
                f"<span>Mut: <b style='color:#fbbf24'>{stats.mutation_rate:.3f}</b></span>"
                f"<span>Elapsed: <b style='color:#94a3b8'>{elapsed:.1f}s</b></span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if len(history_live) > 2:
                live_chart.plotly_chart(
                    build_convergence_chart(history_live),
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"live_convergence_{gen}",
                )

        # ── Single authoritative GA run ───────────────────────────────────
        result = SupplyChainGA(network, cfg).run(progress_callback=on_generation)
        st.session_state.result = result

        progress_bar.progress(1.0, text="✅ Optimization complete!")
        status_box.empty()
        live_chart.empty()
        st.success(
            f"Optimization complete in {result.elapsed_seconds:.2f}s"
            f" — best fitness: ${result.best_fitness:,.1f}"
        )

    # ── Results ────────────────────────────────────────────────────────────
    if st.session_state.result is not None:
        st.markdown("---")
        st.markdown("### 📊 Optimization Results")
        render_results(st.session_state.result)


if __name__ == "__main__":
    main()