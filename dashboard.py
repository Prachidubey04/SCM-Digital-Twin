import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
import time
from pathlib import Path

# Resolve paths from this script, not from the terminal's working directory.
PROJECT_DIR = Path(__file__).resolve().parent
CLEANED_DATA_DIR = PROJECT_DIR / "data" / "cleaned"
DATA_DIR = CLEANED_DATA_DIR if CLEANED_DATA_DIR.exists() else PROJECT_DIR / "data"

# Ensure project root is in sys.path
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from models.digital_twin import DigitalTwin
from models.rl_environment import SupplyChainEnv

try:
    from stable_baselines3 import PPO
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

# Page Configuration
st.set_page_config(
    page_title="Supply Chain Digital Twin | Operations Control Center",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Industrial Control Room CSS Styling
st.markdown("""
<style>
    /* Dark Operations Room Base Theme */
    .stApp {
        background-color: #080e1a;
        color: #e2e8f0;
        font-family: 'JetBrains Mono', 'Segoe UI', -apple-system, sans-serif;
    }

    /* Control Tower Header */
    .control-header {
        background: linear-gradient(135deg, #091224 0%, #132238 50%, #0b1728 100%);
        padding: 18px 24px;
        border-radius: 10px;
        border: 1px solid #1e2e4a;
        border-left: 6px solid #00f2fe;
        margin-bottom: 16px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.6);
    }
    .control-header h1 {
        color: #00f2fe;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .control-header p {
        color: #94a3b8;
        font-size: 0.92rem;
        margin: 4px 0 0 0;
    }

    /* Status Badges */
    .status-badge-ready {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(6, 78, 59, 0.65);
        color: #34d399;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #059669;
    }
    .status-badge-rl {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(120, 53, 15, 0.65);
        color: #fcd34d;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #d97706;
    }
    .status-dot-green {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
    }
    .status-dot-amber {
        width: 8px;
        height: 8px;
        background-color: #f59e0b;
        border-radius: 50%;
        display: inline-block;
    }

    /* Operational Metric Cards */
    .op-card {
        background: #0d1627;
        border: 1px solid #1a2842;
        border-radius: 8px;
        padding: 12px 14px;
        text-align: left;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4);
    }
    .op-label {
        color: #64748b;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .op-value {
        color: #f8fafc;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 3px;
    }
    .op-subtext {
        color: #475569;
        font-size: 0.70rem;
        margin-top: 2px;
    }

    /* Alert Banner */
    .alert-banner-critical {
        background-color: rgba(153, 27, 27, 0.25);
        border: 1px solid #991b1b;
        border-left: 4px solid #ef4444;
        border-radius: 6px;
        padding: 8px 12px;
        color: #fca5a5;
        font-size: 0.82rem;
        margin-bottom: 12px;
    }
    .alert-banner-warning {
        background-color: rgba(180, 83, 9, 0.25);
        border: 1px solid #b45309;
        border-left: 4px solid #f59e0b;
        border-radius: 6px;
        padding: 8px 12px;
        color: #fde68a;
        font-size: 0.82rem;
        margin-bottom: 12px;
    }
    .alert-banner-info {
        background-color: rgba(14, 116, 144, 0.25);
        border: 1px solid #0e7490;
        border-left: 4px solid #06b6d4;
        border-radius: 6px;
        padding: 8px 12px;
        color: #a5f3fc;
        font-size: 0.82rem;
        margin-bottom: 12px;
    }
    .alert-banner-success {
        background-color: rgba(6, 78, 59, 0.25);
        border: 1px solid #065f46;
        border-left: 4px solid #10b981;
        border-radius: 6px;
        padding: 8px 12px;
        color: #a7f3d0;
        font-size: 0.82rem;
        margin-bottom: 12px;
    }

    /* Event Timeline Container */
    .event-log-container {
        background: #050b16;
        border: 1px solid #1a2842;
        border-radius: 8px;
        padding: 10px 14px;
        height: 290px;
        overflow-y: auto;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.78rem;
    }
    .event-line {
        padding: 5px 0;
        border-bottom: 1px dashed #162238;
        color: #94a3b8;
    }
    .event-day {
        color: #00f2fe;
        font-weight: 700;
    }

    /* Physical Flow Stage Cards */
    .flow-stage {
        background: #0b1424;
        border: 1px solid #1b2944;
        border-radius: 8px;
        padding: 14px;
        text-align: center;
        height: 100%;
    }
    .flow-stage-title {
        font-size: 0.80rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #00f2fe;
        letter-spacing: 0.5px;
    }
    .flow-stage-stat {
        font-size: 1.25rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 6px 0;
    }
    .flow-stage-desc {
        font-size: 0.72rem;
        color: #64748b;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0a1120;
        border-right: 1px solid #1a2842;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ppo_agent():
    """Load the trained PPO model if present on disk."""
    model_path = "models/ppo_supply_chain.zip"
    if os.path.exists(model_path) and SB3_AVAILABLE:
        try:
            return PPO.load("models/ppo_supply_chain")
        except Exception:
            return None
    return None


# Initialize Session State
if 'env' not in st.session_state:
    # Resolve the absolute path to the cleaned data folder relative to this script
    st.session_state.env = DigitalTwin(
        data_dir=str(DATA_DIR),
        simulation_days=30,
        initial_inventory_mode="days_of_demand",
        inventory_days=7
    )
    st.session_state.env.reset()

if 'sim_days' not in st.session_state:
    st.session_state.sim_days = 30

if 'is_playing' not in st.session_state:
    st.session_state.is_playing = False

if 'sim_speed' not in st.session_state:
    st.session_state.sim_speed = 0.5

if 'policy_mode' not in st.session_state:
    st.session_state.policy_mode = "Baseline Heuristic"

if 'last_action_info' not in st.session_state:
    st.session_state.last_action_info = {
        "action": 0,
        "scope": 0,
        "intensity": 0.0,
        "reward": 0.0,
        "policy": "Baseline Heuristic"
    }


def reinit_env(days: int = 30):
    """Reset the digital twin simulator to Day 0."""
    st.session_state.sim_days = days
    st.session_state.env = DigitalTwin(
        data_dir=str(DATA_DIR),
        simulation_days=days,
        initial_inventory_mode="days_of_demand",
        inventory_days=7
    )
    st.session_state.env.reset()
    st.session_state.is_playing = False
    st.session_state.last_action_info = {
        "action": 0,
        "scope": 0,
        "intensity": 0.0,
        "reward": 0.0,
        "policy": st.session_state.policy_mode
    }


def execute_step():
    """Execute a single simulation step based on the selected policy."""
    env = st.session_state.env
    if env.current_day >= st.session_state.sim_days:
        return

    ppo_model = load_ppo_agent()
    policy = st.session_state.policy_mode

    if policy == "Trained PPO Agent (Experimental)" and ppo_model is not None:
        # Construct RL observation wrapper
        rl_env = SupplyChainEnv(
            data_dir=str(DATA_DIR),
            simulation_days=st.session_state.sim_days
        )
        rl_env.sim = env
        obs_vec = rl_env._get_obs()

        action, _ = ppo_model.predict(obs_vec, deterministic=True)
        action_val = int(action)

        if action_val == 0:
            scope = 0
            intensity = 0.0
        else:
            group = (action_val - 1) // 3
            scope = {0: 1, 1: 3, 2: 5}[group]
            intensity = {0: 0.5, 1: 1.0, 2: 1.5}[(action_val - 1) % 3]

        action_payload = {"scope": scope, "intensity": intensity}
        obs_dict, reward, done, sim_info = env.step(action=action_payload)

        st.session_state.last_action_info = {
            "action": action_val,
            "scope": scope,
            "intensity": intensity,
            "reward": reward,
            "policy": "Trained PPO Agent"
        }
    else:
        # Standard Baseline Heuristic
        obs_dict, reward, done, sim_info = env.step(action=None)
        st.session_state.last_action_info = {
            "action": 0,
            "scope": 0,
            "intensity": 0.0,
            "reward": reward,
            "policy": "Baseline Heuristic"
        }

    # Save to simulation results CSV
    os.makedirs("results", exist_ok=True)
    df_res = pd.DataFrame(env.daily_history)
    df_res.to_csv("results/simulation_results.csv", index=False)


# =============================================================================
# HEADER SECTION
# =============================================================================
ppo_model = load_ppo_agent()
rl_status_label = "PPO AGENT LOADED (Experimental)" if ppo_model else "RL LAYER READY (Untrained)"
rl_status_dot = "status-dot-green" if ppo_model else "status-dot-amber"

st.markdown(f"""
<div class="control-header">
    <h1>🏭 Supply Chain Digital Twin Control Center</h1>
    <p>Data-Driven Supply Chain Simulation, Operational Monitoring & Decision Support</p>
    <div style="display: flex; gap: 12px; margin-top: 10px; flex-wrap: wrap;">
        <div class="status-badge-ready">
            <span class="status-dot-green"></span>
            Simulator Engine: READY (30-day Discrete Digital Twin)
        </div>
        <div class="status-badge-rl">
            <span class="{rl_status_dot}"></span>
            Decision Support: {rl_status_label}
        </div>
        <div class="status-badge-ready" style="background-color: rgba(30, 58, 138, 0.6); color: #93c5fd; border-color: #1d4ed8;">
            Policy Active: {st.session_state.policy_mode}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR: OPERATIONAL CONTROL PANEL
# =============================================================================
st.sidebar.markdown("### 🕹️ Simulation Controls")

# Policy Selector
available_policies = ["Baseline Heuristic"]
if ppo_model is not None:
    available_policies.append("Trained PPO Agent (Experimental)")

selected_policy = st.sidebar.selectbox(
    "Replenishment Policy",
    available_policies,
    index=0 if st.session_state.policy_mode == "Baseline Heuristic" else 1
)
if selected_policy != st.session_state.policy_mode:
    st.session_state.policy_mode = selected_policy

# Horizon Selector
sim_days_selected = st.sidebar.number_input(
    "Simulation Horizon (Days)",
    min_value=5,
    max_value=90,
    value=st.session_state.sim_days,
    step=5
)
if sim_days_selected != st.session_state.sim_days:
    reinit_env(sim_days_selected)

sim_speed_selected = st.sidebar.select_slider(
    "Step Delay (Playback)",
    options=[0.1, 0.25, 0.5, 1.0, 1.5],
    value=st.session_state.sim_speed,
    format_func=lambda x: f"{x}s / day"
)
st.session_state.sim_speed = sim_speed_selected

st.sidebar.markdown("---")
col_b1, col_b2 = st.sidebar.columns(2)
run_all_btn = col_b1.button("▶️ Run Horizon", use_container_width=True)
step_btn = col_b2.button("⏩ Step Day", use_container_width=True)

col_b3, col_b4 = st.sidebar.columns(2)
play_btn = col_b3.button("⏯️ Play", use_container_width=True)
pause_btn = col_b4.button("⏸️ Pause", use_container_width=True)

reset_btn = st.sidebar.button("🔄 Reset Simulator to Day 0", use_container_width=True)

if reset_btn:
    reinit_env(st.session_state.sim_days)
    st.sidebar.info("Simulator reset to Day 0.")
    st.rerun()

if run_all_btn:
    st.session_state.is_playing = False
    while st.session_state.env.current_day < st.session_state.sim_days:
        execute_step()
    st.sidebar.success(f"Executed horizon to Day {st.session_state.sim_days}!")
    st.rerun()

if step_btn:
    st.session_state.is_playing = False
    if st.session_state.env.current_day < st.session_state.sim_days:
        execute_step()
        st.rerun()
    else:
        st.sidebar.warning("End of simulation horizon reached.")

if play_btn:
    st.session_state.is_playing = True

if pause_btn:
    st.session_state.is_playing = False

# Auto-play loop
if st.session_state.is_playing and st.session_state.env.current_day < st.session_state.sim_days:
    execute_step()
    time.sleep(st.session_state.sim_speed)
    st.rerun()

# Extract Simulator State
env = st.session_state.env
current_day = env.current_day
history_df = pd.DataFrame(env.daily_history) if env.daily_history else pd.DataFrame()
current_inventory = env.wh_mgr.get_total_inventory()
active_shipments_count = len(env.trans_mgr.active_shipments)
total_cost = env.cum_transport_cost + env.cum_warehouse_cost
service_level = env.calculate_service_level(env.cum_fulfilled, env.cum_demand)

# Status calculation
sim_status_str = "IDLE (Day 0)"
if 0 < current_day < st.session_state.sim_days:
    sim_status_str = f"RUNNING (Day {current_day} of {st.session_state.sim_days})"
elif current_day >= st.session_state.sim_days:
    sim_status_str = f"COMPLETED (Day {st.session_state.sim_days}/{st.session_state.sim_days})"

# TIMELINE PROGRESS BAR
progress_pct = float(current_day) / float(st.session_state.sim_days)
st.progress(progress_pct, text=f"Simulation Clock: Day {current_day} of {st.session_state.sim_days} discrete days ({progress_pct*100:.1f}%) | Status: {sim_status_str}")

# OPERATIONAL ALERT INDICATORS (Derived from actual simulator state)
last_snap = history_df.iloc[-1] if not history_df.empty else {}
daily_unfulfilled = last_snap.get('daily_unfulfilled', 0.0)
daily_production = last_snap.get('daily_production', 0.0)

alert_cols = st.columns([1, 1])

with alert_cols[0]:
    if daily_unfulfilled > 0:
        st.markdown(f"""
        <div class="alert-banner-critical">
            ⚠️ <b>CRITICAL SHORTAGE DETECTED</b>: {daily_unfulfilled:,.0f} unfulfilled units today due to stock depletion.
        </div>
        """, unsafe_allow_html=True)
    elif current_day > 0:
        st.markdown("""
        <div class="alert-banner-success">
            ✅ <b>DEMAND FULFILLMENT OPTIMAL</b>: All requested customer demand fulfilled today with zero shortage.
        </div>
        """, unsafe_allow_html=True)

with alert_cols[1]:
    if current_inventory < 2_000_000 and current_day > 0:
        st.markdown(f"""
        <div class="alert-banner-warning">
            ⚠️ <b>LOW INVENTORY WARNING</b>: Total inventory ({current_inventory:,.0f} units) is below safe buffer threshold!
        </div>
        """, unsafe_allow_html=True)
    elif current_inventory > 4_500_000:
        st.markdown(f"""
        <div class="alert-banner-info">
            ℹ️ <b>HIGH INVENTORY PRESSURE</b>: Total stock ({current_inventory:,.0f} units) is accumulating high holding costs.
        </div>
        """, unsafe_allow_html=True)
    elif active_shipments_count > 15:
        st.markdown(f"""
        <div class="alert-banner-warning">
            🚚 <b>FREIGHT CONGESTION</b>: High number of active shipments in transit ({active_shipments_count} loads en route).
        </div>
        """, unsafe_allow_html=True)
    elif current_day > 0:
        st.markdown("""
        <div class="alert-banner-success">
            📦 <b>LOGISTICS NOMINAL</b>: Freight in-transit pipelines operating smoothly.
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
# MAIN NAVIGATION TABS
# =============================================================================
tab_ops, tab_flow, tab_rl, tab_decision, tab_analytics = st.tabs([
    "🎛️ Operations Control Center",
    "🌐 Physical Supply Chain Flow",
    "🤖 RL Decision & Evaluation Layer",
    "⚡ Decision Support & What-If Sandbox",
    "📊 Historical Analytics & Trajectory"
])

# -----------------------------------------------------------------------------
# TAB 1: OPERATIONS CONTROL CENTER
# -----------------------------------------------------------------------------
with tab_ops:
    st.markdown("### 📡 Live Operational State")

    k1, k2, k3, k4, k5 = st.columns(5)
    k6, k7, k8, k9, k10 = st.columns(5)

    k1.markdown(f"""
    <div class="op-card">
        <div class="op-label">Simulation Clock</div>
        <div class="op-value">Day {current_day} <span style="font-size: 0.8rem; color: #64748b;">/ {st.session_state.sim_days}</span></div>
        <div class="op-subtext">{sim_status_str}</div>
    </div>
    """, unsafe_allow_html=True)

    k2.markdown(f"""
    <div class="op-card">
        <div class="op-label">Customer Demand</div>
        <div class="op-value">{env.cum_demand:,.0f}</div>
        <div class="op-subtext">Cumulative requested units</div>
    </div>
    """, unsafe_allow_html=True)

    k3.markdown(f"""
    <div class="op-card">
        <div class="op-label">Demand Fulfilled</div>
        <div class="op-value" style="color: #10b981;">{env.cum_fulfilled:,.0f}</div>
        <div class="op-subtext">Delivered to customers</div>
    </div>
    """, unsafe_allow_html=True)

    k4.markdown(f"""
    <div class="op-card">
        <div class="op-label">Unfulfilled / Shortage</div>
        <div class="op-value" style="color: #ef4444;">{env.cum_unfulfilled:,.0f}</div>
        <div class="op-subtext">Lost sales / unmet demand</div>
    </div>
    """, unsafe_allow_html=True)

    sl_col = "#10b981" if service_level >= 80 else ("#f59e0b" if service_level >= 50 else "#ef4444")
    k5.markdown(f"""
    <div class="op-card">
        <div class="op-label">Service Level</div>
        <div class="op-value" style="color: {sl_col};">{service_level:.2f}%</div>
        <div class="op-subtext">Fulfilled / Demand</div>
    </div>
    """, unsafe_allow_html=True)

    k6.markdown(f"""
    <div class="op-card">
        <div class="op-label">Warehouse Inventory</div>
        <div class="op-value">{current_inventory:,.0f}</div>
        <div class="op-subtext">Finished goods on hand</div>
    </div>
    """, unsafe_allow_html=True)

    k7.markdown(f"""
    <div class="op-card">
        <div class="op-label">Daily Production</div>
        <div class="op-value">{daily_production:,.0f}</div>
        <div class="op-subtext">Units manufactured today</div>
    </div>
    """, unsafe_allow_html=True)

    k8.markdown(f"""
    <div class="op-card">
        <div class="op-label">In-Transit Freight</div>
        <div class="op-value" style="color: #f59e0b;">{active_shipments_count}</div>
        <div class="op-subtext">Active shipments en route</div>
    </div>
    """, unsafe_allow_html=True)

    k9.markdown(f"""
    <div class="op-card">
        <div class="op-label">Shipments Dispatched</div>
        <div class="op-value">{env.cum_shipments_count}</div>
        <div class="op-subtext">Total loads created</div>
    </div>
    """, unsafe_allow_html=True)

    k10.markdown(f"""
    <div class="op-card">
        <div class="op-label">Total Supply Chain Cost</div>
        <div class="op-value" style="color: #00f2fe;">${total_cost:,.2f}</div>
        <div class="op-subtext">Freight + Warehouse Holding</div>
    </div>
    """, unsafe_allow_html=True)

    # LIVE FLOW + TIMELINE SECTION
    col_vis1, col_vis2 = st.columns([1.5, 1])

    with col_vis1:
        st.markdown("#### 🌐 Real-Time Physical Supply Chain Flow")
        flow_qty = max(env.cum_fulfilled, 1000.0)
        fig_sankey = go.Figure(data=[go.Sankey(
            node=dict(
                pad=18,
                thickness=18,
                line=dict(color="#1a2842", width=1),
                label=[
                    f"19 Plants ({daily_production:,.0f} prod/day)",
                    "11 Origin Ports",
                    f"Multimodal Freight ({active_shipments_count} active)",
                    f"Warehouses ({current_inventory:,.0f} units)",
                    f"Customers ({env.cum_fulfilled:,.0f} fulfilled)"
                ],
                color=["#00f2fe", "#38bdf8", "#f59e0b", "#10b981", "#ec4899"]
            ),
            link=dict(
                source=[0, 1, 2, 3],
                target=[1, 2, 3, 4],
                value=[flow_qty, flow_qty, flow_qty, flow_qty],
                color="rgba(0, 242, 254, 0.22)"
            )
        )])
        fig_sankey.update_layout(
            paper_bgcolor="#080e1a",
            plot_bgcolor="#080e1a",
            font=dict(size=11, color="#f8fafc"),
            height=290,
            margin=dict(l=10, r=10, t=15, b=15)
        )
        st.plotly_chart(fig_sankey, use_container_width=True)

    with col_vis2:
        st.markdown("#### 📜 Live Event Timeline (Real Simulator Events)")
        events = env.events_log[-16:] if env.events_log else []
        timeline_html = '<div class="event-log-container">'
        if not events:
            timeline_html += '<div class="event-line">Simulator ready at Day 0. Use <b>▶️ Run Horizon</b> or <b>⏩ Step Day</b> to start.</div>'
        else:
            for ev in reversed(events):
                event_txt = ev["event"]
                # Color code tag
                if "produced" in event_txt or "Production" in event_txt:
                    tag = '<span style="color: #38bdf8; font-weight: 600;">[PROD]</span>'
                elif "arrived" in event_txt or "Arrived" in event_txt:
                    tag = '<span style="color: #10b981; font-weight: 600;">[ARRV]</span>'
                elif "Dispatched" in event_txt or "Shipment" in event_txt:
                    tag = '<span style="color: #f59e0b; font-weight: 600;">[SHIP]</span>'
                elif "Shortage" in event_txt:
                    tag = '<span style="color: #ef4444; font-weight: 600;">[SHORT]</span>'
                elif "Fulfilled" in event_txt:
                    tag = '<span style="color: #34d399; font-weight: 600;">[FULF]</span>'
                else:
                    tag = '<span style="color: #94a3b8; font-weight: 600;">[INFO]</span>'
                timeline_html += f'<div class="event-line"><span class="event-day">Day {ev["day"]:02d}</span> {tag} {event_txt}</div>'
        timeline_html += '</div>'
        st.markdown(timeline_html, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TAB 2: PHYSICAL SUPPLY CHAIN FLOW & ENTITIES
# -----------------------------------------------------------------------------
with tab_flow:
    st.markdown("### 🌐 Physical Supply Chain Architecture & Real CSV Entity Data")
    st.markdown("Actual entities loaded directly from the 7 logistics dataset files.")

    # Top Pipeline Cards
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    with sc1:
        st.markdown(f"""
        <div class="flow-stage">
            <div class="flow-stage-title">1. Plants</div>
            <div class="flow-stage-stat">{len(env.plant_mgr.plants)} Facilities</div>
            <div class="flow-stage-desc">WhCapacities.csv<br>Total Capacity: ~52.3k/day</div>
        </div>
        """, unsafe_allow_html=True)
    with sc2:
        # Count distinct port entries from the PlantPorts DataFrame.
        plant_ports_df = getattr(env.plant_mgr, "plant_ports", None)
        if isinstance(plant_ports_df, pd.DataFrame) and "Ports" in plant_ports_df.columns:
            port_values = plant_ports_df["Ports"].dropna().astype(str).str.strip()
            # Some dataset versions store multiple comma-separated ports per row.
            parsed_ports = set()
            for cell in port_values:
                parsed_ports.update(p.strip() for p in cell.split(",") if p.strip())
            num_ports = len(parsed_ports)
        else:
            # Fall back to the ports attached to plant entities, if available.
            parsed_ports = set()
            for plant_data in getattr(env.plant_mgr, "plants", {}).values():
                parsed_ports.update(plant_data.get("ports", []))
            num_ports = len(parsed_ports)

        st.markdown(f"""
        <div class="flow-stage">
            <div class="flow-stage-title">2. Origin Ports</div>
            <div class="flow-stage-stat">{num_ports} Gateways</div>
            <div class="flow-stage-desc">PlantPorts.csv<br>Distinct configured ports</div>
        </div>
        """, unsafe_allow_html=True)
    with sc3:
        num_rates = len(env.trans_mgr.freight_df) if getattr(env.trans_mgr, "freight_df", None) is not None else 0
        st.markdown(f"""
        <div class="flow-stage">
            <div class="flow-stage-title">3. Freight Carriers</div>
            <div class="flow-stage-stat">{num_rates:,} Lanes</div>
            <div class="flow-stage-desc">FreightRates.csv<br>Multimodal Logistics</div>
        </div>
        """, unsafe_allow_html=True)
    with sc4:
        st.markdown(f"""
        <div class="flow-stage">
            <div class="flow-stage-title">4. Warehouses</div>
            <div class="flow-stage-stat">{len(env.wh_mgr.wh_costs)} Locations</div>
            <div class="flow-stage-desc">WhCosts.csv<br>Stock: {current_inventory:,.0f} units</div>
        </div>
        """, unsafe_allow_html=True)
    with sc5:
        num_orders = len(env.cust_mgr.order_df) if env.cust_mgr.order_df is not None else 0
        st.markdown(f"""
        <div class="flow-stage">
            <div class="flow-stage-title">5. Customers</div>
            <div class="flow-stage-stat">{num_orders:,} Orders</div>
            <div class="flow-stage-desc">OrderList.csv<br>Demand: {env.cum_demand:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Entity Drilldown Inspector
    st.markdown("#### 🔍 Real Entity State Inspector")
    col_ent1, col_ent2 = st.columns(2)
    selected_entity_type = col_ent1.selectbox(
        "Select Entity Class to Inspect",
        ["Production Plants (WhCapacities)", "Central Warehouses (WhCosts)", "Active In-Transit Shipments", "Freight Rates Engine (FreightRates)"]
    )

    if selected_entity_type == "Production Plants (WhCapacities)":
        plant_keys = sorted(list(env.plant_mgr.plants.keys()))
        sel_plant = col_ent2.selectbox("Select Plant", plant_keys)
        p_data = env.plant_mgr.plants.get(sel_plant, {})

        c_p1, c_p2, c_p3 = st.columns(3)
        c_p1.metric("Daily Production Capacity", f"{p_data.get('daily_capacity', 0):,.0f} units")
        c_p2.metric("Used Today", f"{p_data.get('used_capacity_today', 0):,.0f} units")
        c_p3.metric("Associated Origin Ports", ", ".join(p_data.get('ports', [])))

        st.write(f"**Manufacturable Product IDs ({len(p_data.get('products', []))} assigned)**:")
        st.code(", ".join(str(p) for p in sorted(list(p_data.get('products', [])))[:25]) + " ...")

    elif selected_entity_type == "Central Warehouses (WhCosts)":
        wh_keys = sorted(list(env.wh_mgr.wh_costs.keys()))
        sel_wh = col_ent2.selectbox("Select Warehouse Facility", wh_keys)
        wh_rate = env.wh_mgr.wh_costs.get(sel_wh, 0.0)

        # Inventory at this warehouse
        wh_stock = {prod: qty for (p, prod), qty in env.wh_mgr.inventory.items() if p == sel_wh}
        total_wh_qty = sum(wh_stock.values())

        c_w1, c_w2 = st.columns(2)
        c_w1.metric("Unit Holding Cost Rate", f"${wh_rate:.4f} / unit / day")
        c_w2.metric("Total Warehouse Stock", f"{total_wh_qty:,.0f} units")

        if wh_stock:
            df_wh = pd.DataFrame([{"Product_ID": p, "Stock_Units": q} for p, q in wh_stock.items()])
            st.dataframe(df_wh.sort_values(by="Stock_Units", ascending=False).head(15), use_container_width=True)

    elif selected_entity_type == "Active In-Transit Shipments":
        active_ships = env.trans_mgr.active_shipments
        if not active_ships:
            st.info("No shipments are currently en route.")
        else:
            ship_rows = []
            for s in active_ships:
                ship_rows.append({
                    "Shipment ID": s.shipment_id,
                    "Origin Plant": s.plant_code,
                    "Product ID": s.product_id,
                    "Quantity": f"{s.quantity:,.0f}",
                    "Carrier": s.carrier,
                    "Origin Port": s.orig_port,
                    "Dest Port": s.dest_port,
                    "Dispatch Day": s.dispatch_day,
                    "Arrival Day": s.arrival_day,
                    "ETA (Days Left)": max(0, s.arrival_day - current_day),
                    "Freight Cost ($)": f"${s.transport_cost:,.2f}"
                })
            st.dataframe(pd.DataFrame(ship_rows), use_container_width=True)

    else:
        st.markdown("#### Sample Freight Rate Routes (`FreightRates.csv`)")
        if getattr(env.trans_mgr, "freight_df", None) is not None:
            st.dataframe(env.trans_mgr.freight_df.head(15), use_container_width=True)
        else:
            st.warning("Freight-rate data is not available in TransportationManager.")

# -----------------------------------------------------------------------------
# TAB 3: RL DECISION & EVALUATION LAYER
# -----------------------------------------------------------------------------
with tab_rl:
    st.markdown("### 🤖 Reinforcement Learning Architecture & Evaluation Layer")
    st.caption("PPO Agent trained to optimize replenishment decisions under capacity constraints.")

    # Status notice
    st.info("💡 **Experimental Status**: The PPO agent is actively integrated for evaluation. While the agent drastically cuts shipment overhead (590 → 59) and saves ~$820,000 in supply-chain cost, service level is heavily constrained by fixed plant capacity and order lead times. Baseline heuristic remains available for production benchmarking.")

    # Architecture Overview
    col_rl1, col_rl2, col_rl3 = st.columns(3)
    col_rl1.metric("Observation Space", "Box(15,) Normalized [0, 1]")
    col_rl2.metric("Action Space", "Discrete(10) Target Policy")
    col_rl3.metric("Algorithm", "PPO (MlpPolicy - SB3)")

    st.markdown("---")

    # Current Live Action Info
    last_act = st.session_state.last_action_info
    st.markdown("#### 🎯 Latest Decision Execution")
    ca1, ca2, ca3, ca4 = st.columns(4)
    ca1.metric("Active Policy", last_act.get("policy", "Baseline"))
    ca2.metric("Selected Action ID", f"Action {last_act.get('action', 0)}")
    
    scope_val = last_act.get("scope", 0)
    intensity_val = last_act.get("intensity", 0.0)
    action_desc = "Hold production (No replenishment)" if scope_val == 0 else f"Top-{scope_val} risk targets @ {intensity_val:.1f}x intensity"
    ca3.metric("Decoded Strategy", action_desc)
    ca4.metric("Step RL Reward", f"{last_act.get('reward', 0.0):.2f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Side-by-side Comparative Benchmark Report
    st.markdown("#### ⚖️ Verified Benchmark: Baseline Heuristic vs. Trained PPO Agent")
    benchmark_data = [
        {"Performance Metric": "Total RL Reward", "Baseline Heuristic": "-400.84", "Trained PPO Agent": "-393.20", "Operational Impact": "+7.64 Reward Improvement"},
        {"Performance Metric": "Service Level (%)", "Baseline Heuristic": "23.35%", "Trained PPO Agent": "23.34%", "Operational Impact": "Parity (-0.01% difference)"},
        {"Performance Metric": "Total Demand Fulfilled", "Baseline Heuristic": "6,889,980.73", "Trained PPO Agent": "6,888,782.73", "Operational Impact": "Nearly identical throughput"},
        {"Performance Metric": "Total Shortage / Unfulfilled", "Baseline Heuristic": "22,623,334.27", "Trained PPO Agent": "22,624,532.27", "Operational Impact": "Bottlenecked by plant capacity"},
        {"Performance Metric": "Average Inventory (Units)", "Baseline Heuristic": "3,091,481.65", "Trained PPO Agent": "3,042,438.11", "Operational Impact": "-49,043 units (Leaner inventory)"},
        {"Performance Metric": "Total Supply Chain Cost ($)", "Baseline Heuristic": "$48,726,025.26", "Trained PPO Agent": "$47,905,120.12", "Operational Impact": "-$820,905.14 Cost Savings"},
        {"Performance Metric": "Total Dispatched Shipments", "Baseline Heuristic": "590 shipments", "Trained PPO Agent": "59 shipments", "Operational Impact": "90% Reduction in freight runs"}
    ]
    st.dataframe(pd.DataFrame(benchmark_data), use_container_width=True)

    # Action Space Mapping Table & State Dimensions
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("#### 📋 Discrete(10) Action Space Decoder")
        action_map_data = [
            {"Action": 0, "Target Scope": "None (0)", "Intensity": "0.0x", "Business Decision": "Hold replenishment; preserve capacity"},
            {"Action": 1, "Target Scope": "Top-1 Risk", "Intensity": "0.5x", "Business Decision": "Conservative replenishment of highest-risk item"},
            {"Action": 2, "Target Scope": "Top-1 Risk", "Intensity": "1.0x", "Business Decision": "Full replenishment of highest-risk item"},
            {"Action": 3, "Target Scope": "Top-1 Risk", "Intensity": "1.5x", "Business Decision": "Aggressive replenishment of highest-risk item"},
            {"Action": 4, "Target Scope": "Top-3 Risks", "Intensity": "0.5x", "Business Decision": "Conservative multi-item risk buffer"},
            {"Action": 5, "Target Scope": "Top-3 Risks", "Intensity": "1.0x", "Business Decision": "Standard target coverage for top-3 bottleneck items"},
            {"Action": 6, "Target Scope": "Top-3 Risks", "Intensity": "1.5x", "Business Decision": "Aggressive replenishment for top-3 bottleneck items"},
            {"Action": 7, "Target Scope": "Top-5 Risks", "Intensity": "0.5x", "Business Decision": "Broad conservative buffer across 5 risk positions"},
            {"Action": 8, "Target Scope": "Top-5 Risks", "Intensity": "1.0x", "Business Decision": "Full strategic replenishment across top-5 risk positions"},
            {"Action": 9, "Target Scope": "Top-5 Risks", "Intensity": "1.5x", "Business Decision": "Maximum intensity multi-product surge production"}
        ]
        st.dataframe(pd.DataFrame(action_map_data), use_container_width=True)

    with col_d2:
        st.markdown("#### 🧠 15-Dimensional State Space Specification")
        state_spec_data = [
            {"Dim": "01", "Signal": "Time Progress", "Range": "[0, 1]", "Operational Meaning": "Simulation clock progress (day / T)"},
            {"Dim": "02", "Signal": "Remaining Horizon", "Range": "[0, 1]", "Operational Meaning": "Days left to plan ((T - day) / T)"},
            {"Dim": "03", "Signal": "Inventory Signal", "Range": "[0, 1]", "Operational Meaning": "Total warehouse stock vs reference"},
            {"Dim": "04", "Signal": "Daily Demand Signal", "Range": "[0, 1]", "Operational Meaning": "Today's customer orders magnitude"},
            {"Dim": "05", "Signal": "Recent Demand Trend", "Range": "[0, 1]", "Operational Meaning": "3-day moving average demand pressure"},
            {"Dim": "06", "Signal": "Shortage Ratio", "Range": "[0, 1]", "Operational Meaning": "Unfulfilled / Total Demand today"},
            {"Dim": "07", "Signal": "Inventory Coverage", "Range": "[0, 1]", "Operational Meaning": "Days of inventory buffer on hand"},
            {"Dim": "08", "Signal": "Incoming Today", "Range": "[0, 1]", "Operational Meaning": "Arriving freight entering warehouses"},
            {"Dim": "09", "Signal": "Active Shipments", "Range": "[0, 1]", "Operational Meaning": "En-route transportation load pressure"},
            {"Dim": "10", "Signal": "Near-term Pipeline", "Range": "[0, 1]", "Operational Meaning": "Shipments arriving within 3 days"},
            {"Dim": "11", "Signal": "Production Level", "Range": "[0, 1]", "Operational Meaning": "Total plant output today"},
            {"Dim": "12", "Signal": "Capacity Utilization", "Range": "[0, 1]", "Operational Meaning": "Plant capacity used / total capacity"},
            {"Dim": "13", "Signal": "Low-Stock Positions", "Range": "[0, 1]", "Operational Meaning": "Ratio of SKUs below reorder threshold"},
            {"Dim": "14", "Signal": "Critical-Stock Ratio", "Range": "[0, 1]", "Operational Meaning": "Ratio of SKUs with severe stockout risk"},
            {"Dim": "15", "Signal": "Cumulative Service Level", "Range": "[0, 1]", "Operational Meaning": "Overall fulfillment rate to date"}
        ]
        st.dataframe(pd.DataFrame(state_spec_data), use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: DECISION SUPPORT & WHAT-IF SANDBOX
# -----------------------------------------------------------------------------
with tab_decision:
    st.markdown("### ⚡ Operational Decision Support & What-If Scenario Sandbox")
    st.markdown("Test how operational policy levers and buffer parameters impact service level and supply chain costs.")

    wcol1, wcol2 = st.columns(2)
    with wcol1:
        scen_days = st.slider("Simulation Horizon (Days)", min_value=10, max_value=60, value=30, step=5)
        scen_inv_days = st.slider("Target Initial Inventory Coverage (Days)", min_value=1, max_value=21, value=7, step=1)
        scen_policy = st.selectbox("Scenario Policy", ["Baseline Heuristic", "PPO Top-3 Strategic (Action 5)"])

    with wcol2:
        scen_reorder = st.number_input("Reorder Threshold (Units)", min_value=100.0, max_value=2000.0, value=500.0, step=100.0)
        scen_batch = st.number_input("Replenishment Batch Size (Units)", min_value=500.0, max_value=5000.0, value=1000.0, step=250.0)

    if st.button("🚀 Run Scenario Comparison", use_container_width=True):
        with st.spinner("Executing Digital Twin scenario simulation..."):
            sim_scen = DigitalTwin(
                data_dir=str(DATA_DIR),
                simulation_days=scen_days,
                initial_inventory_mode="days_of_demand",
                inventory_days=scen_inv_days,
                reorder_threshold=scen_reorder,
                replenishment_batch_size=scen_batch
            )
            sim_scen.reset()

            action_arg = None
            if scen_policy == "PPO Top-3 Strategic (Action 5)":
                action_arg = {"scope": 3, "intensity": 1.0}

            while sim_scen.current_day < scen_days:
                sim_scen.step(action=action_arg)

            scen_res = sim_scen.get_summary()

            st.success("Scenario simulation completed successfully!")

            # Side by side comparison with current state
            curr_summary = env.get_summary()

            st.markdown("#### 📊 Scenario vs. Current Baseline")
            comp_table = [
                {
                    "Metric": "Service Level (%)",
                    "Current Live Simulation": f"{curr_summary['Service Level (%)']:.2f}%",
                    "Scenario Run": f"{scen_res['Service Level (%)']:.2f}%",
                    "Delta": f"{scen_res['Service Level (%)'] - curr_summary['Service Level (%)']:+.2f}%"
                },
                {
                    "Metric": "Total Fulfilled (Units)",
                    "Current Live Simulation": f"{curr_summary['Total Fulfilled']:,.0f}",
                    "Scenario Run": f"{scen_res['Total Fulfilled']:,.0f}",
                    "Delta": f"{scen_res['Total Fulfilled'] - curr_summary['Total Fulfilled']:+,.0f}"
                },
                {
                    "Metric": "Total Shortage (Units)",
                    "Current Live Simulation": f"{curr_summary['Total Unfulfilled']:,.0f}",
                    "Scenario Run": f"{scen_res['Total Unfulfilled']:,.0f}",
                    "Delta": f"{scen_res['Total Unfulfilled'] - curr_summary['Total Unfulfilled']:+,.0f}"
                },
                {
                    "Metric": "Average Inventory (Units)",
                    "Current Live Simulation": f"{curr_summary['Average Inventory (Units)']:,.0f}",
                    "Scenario Run": f"{scen_res['Average Inventory (Units)']:,.0f}",
                    "Delta": f"{scen_res['Average Inventory (Units)'] - curr_summary['Average Inventory (Units)']:+,.0f}"
                },
                {
                    "Metric": "Total Supply Chain Cost ($)",
                    "Current Live Simulation": f"${curr_summary['Total Cost ($)']:,.2f}",
                    "Scenario Run": f"${scen_res['Total Cost ($)']:,.2f}",
                    "Delta": f"${scen_res['Total Cost ($)'] - curr_summary['Total Cost ($)']:+,.2f}"
                },
                {
                    "Metric": "Shipments Dispatched",
                    "Current Live Simulation": f"{curr_summary['Number of Shipments']}",
                    "Scenario Run": f"{scen_res['Number of Shipments']}",
                    "Delta": f"{scen_res['Number of Shipments'] - curr_summary['Number of Shipments']:+d}"
                }
            ]
            st.dataframe(pd.DataFrame(comp_table), use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 5: HISTORICAL ANALYTICS & TRAJECTORY
# -----------------------------------------------------------------------------
with tab_analytics:
    st.markdown("### 📊 Performance Analytics & Historical Trajectory")

    if history_df.empty:
        st.info("No simulation history available yet. Run the simulation to view trajectory curves.")
    else:
        gc1, gc2 = st.columns(2)
        gc3, gc4 = st.columns(2)

        # 1. Inventory Trajectory
        fig_inv = px.line(
            history_df,
            x='day',
            y='total_inventory',
            title="Warehouse Inventory Trajectory (Units)",
            color_discrete_sequence=['#00f2fe']
        )
        fig_inv.update_layout(
            paper_bgcolor="#080e1a",
            plot_bgcolor="#040814",
            font_color="#f8fafc",
            height=300,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        gc1.plotly_chart(fig_inv, use_container_width=True)

        # 2. Daily Demand vs Fulfilled
        fig_dem = go.Figure()
        fig_dem.add_trace(go.Bar(
            x=history_df['day'],
            y=history_df['daily_demand'],
            name="Requested Demand",
            marker_color="#f59e0b"
        ))
        fig_dem.add_trace(go.Bar(
            x=history_df['day'],
            y=history_df['daily_fulfilled'],
            name="Fulfilled Demand",
            marker_color="#10b981"
        ))
        fig_dem.update_layout(
            title="Daily Customer Demand vs. Fulfilled Demand",
            barmode='group',
            paper_bgcolor="#080e1a",
            plot_bgcolor="#040814",
            font_color="#f8fafc",
            height=300,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        gc2.plotly_chart(fig_dem, use_container_width=True)

        # 3. Daily Unfulfilled Shortage
        fig_short = px.area(
            history_df,
            x='day',
            y='daily_unfulfilled',
            title="Daily Unfulfilled Shortage (Units)",
            color_discrete_sequence=['#ef4444']
        )
        fig_short.update_layout(
            paper_bgcolor="#080e1a",
            plot_bgcolor="#040814",
            font_color="#f8fafc",
            height=300,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        gc3.plotly_chart(fig_short, use_container_width=True)

        # 4. Cumulative Cost Buildup
        fig_cost = go.Figure()
        fig_cost.add_trace(go.Scatter(
            x=history_df['day'],
            y=history_df['cum_warehouse_cost'],
            name="Holding Cost",
            stackgroup='one',
            fillcolor="rgba(16, 185, 129, 0.4)",
            line=dict(color="#10b981")
        ))
        fig_cost.add_trace(go.Scatter(
            x=history_df['day'],
            y=history_df['cum_transport_cost'],
            name="Transportation Freight Cost",
            stackgroup='one',
            fillcolor="rgba(0, 242, 254, 0.4)",
            line=dict(color="#00f2fe")
        ))
        fig_cost.update_layout(
            title="Cumulative Operational Cost Breakdown ($)",
            paper_bgcolor="#080e1a",
            plot_bgcolor="#040814",
            font_color="#f8fafc",
            height=300,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        gc4.plotly_chart(fig_cost, use_container_width=True)

        st.markdown("#### 📋 Current Aggregated Operational Summary")
        st.json(env.get_summary())
