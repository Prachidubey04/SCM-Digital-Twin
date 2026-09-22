import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
import time

# Ensure project root is in sys.path
sys.path.append(os.path.abspath("."))

from models.digital_twin import DigitalTwin

# Page Configuration
st.set_page_config(
    page_title="Supply Chain Operations Control Center | Digital Twin Simulator",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Industrial Control Room CSS Styling
st.markdown("""
<style>
    /* Dark Industrial Theme Base */
    .stApp {
        background-color: #080e1a;
        color: #e2e8f0;
        font-family: 'JetBrains Mono', 'Inter', -apple-system, sans-serif;
    }
    
    /* Control Tower Header */
    .control-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        padding: 18px 24px;
        border-radius: 12px;
        border: 1px solid #1e293b;
        border-left: 6px solid #00f2fe;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    .control-header h1 {
        color: #00f2fe;
        font-size: 2.0rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .control-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 4px 0 0 0;
    }
    
    /* System Status Bar */
    .status-bar {
        display: flex;
        gap: 16px;
        align-items: center;
        margin-top: 10px;
        flex-wrap: wrap;
    }
    .status-badge-ready {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(6, 78, 59, 0.6);
        color: #34d399;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #059669;
    }
    .status-badge-rl {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(120, 53, 15, 0.6);
        color: #fcd34d;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #d97706;
    }
    .status-dot-green {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
    }
    .status-dot-amber {
        width: 8px;
        height: 8px;
        background-color: #f59e0b;
        border-radius: 50%;
    }

    /* Live Operational Metric Cards */
    .op-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 14px 16px;
        text-align: left;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    .op-label {
        color: #64748b;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .op-value {
        color: #f8fafc;
        font-size: 1.5rem;
        font-weight: 800;
        margin-top: 4px;
    }
    .op-subtext {
        color: #475569;
        font-size: 0.72rem;
        margin-top: 2px;
    }

    /* Operational Alert Banner */
    .alert-banner {
        background-color: rgba(153, 27, 27, 0.2);
        border: 1px solid #991b1b;
        border-left: 4px solid #ef4444;
        border-radius: 6px;
        padding: 10px 14px;
        color: #fca5a5;
        font-size: 0.85rem;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Timeline Box */
    .event-log-container {
        background: #040814;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 12px;
        height: 320px;
        overflow-y: auto;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.8rem;
    }
    .event-line {
        padding: 4px 0;
        border-bottom: 1px dashed #1e293b;
        color: #94a3b8;
    }
    .event-day {
        color: #00f2fe;
        font-weight: 700;
    }

    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization for Live Simulator Instance
if 'env' not in st.session_state:
    st.session_state.env = DigitalTwin(data_dir=".", simulation_days=30, initial_inventory_mode="days_of_demand", inventory_days=7)
    st.session_state.env.reset()
if 'sim_days' not in st.session_state:
    st.session_state.sim_days = 30
if 'is_playing' not in st.session_state:
    st.session_state.is_playing = False
if 'sim_speed' not in st.session_state:
    st.session_state.sim_speed = 0.5

def reinit_env(days: int):
    st.session_state.sim_days = days
    st.session_state.env = DigitalTwin(data_dir=".", simulation_days=days, initial_inventory_mode="days_of_demand", inventory_days=7)
    st.session_state.env.reset()
    st.session_state.is_playing = False

# CONTROL TOWER HEADER
st.markdown("""
<div class="control-header">
    <h1>🎛️ Supply Chain Digital Twin Control Center</h1>
    <p>Live Supply-Chain Simulation, Operational Monitoring & Decision Support</p>
    <div class="status-bar">
        <div class="status-badge-ready">
            <div class="status-dot-green"></div>
            Digital Twin Environment: READY (exposes reset() & step(action))
        </div>
        <div class="status-badge-rl">
            <div class="status-dot-amber"></div>
            RL Decision Agent: NOT YET TRAINED (Baseline Heuristic Active)
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# SIDEBAR: OPERATIONAL CONTROL PANEL
st.sidebar.markdown("### 🕹️ Simulation Control Panel")

sim_days_selected = st.sidebar.number_input("Simulation Timeline (Days)", min_value=5, max_value=90, value=st.session_state.sim_days, step=5)
if sim_days_selected != st.session_state.sim_days:
    reinit_env(sim_days_selected)

sim_speed_selected = st.sidebar.select_slider("Simulation Step Speed", options=[0.1, 0.3, 0.5, 1.0, 2.0], value=st.session_state.sim_speed, format_func=lambda x: f"{x}s / step")
st.session_state.sim_speed = sim_speed_selected

col_c1, col_c2 = st.sidebar.columns(2)
run_all_btn = col_c1.button("▶️ Run All", use_container_width=True)
step_btn = col_c2.button("⏩ Step Day", use_container_width=True)

col_c3, col_c4 = st.sidebar.columns(2)
play_btn = col_c3.button("⏯️ Play", use_container_width=True)
pause_btn = col_c4.button("⏸️ Pause", use_container_width=True)

reset_btn = st.sidebar.button("🔄 Reset Simulator to Day 0", use_container_width=True)

if reset_btn:
    reinit_env(st.session_state.sim_days)
    st.sidebar.info("Simulator reset to Day 0.")

if run_all_btn:
    reinit_env(st.session_state.sim_days)
    while st.session_state.env.current_day < st.session_state.sim_days:
        st.session_state.env.step(action=None)
    os.makedirs("results", exist_ok=True)
    df_res = pd.DataFrame(st.session_state.env.daily_history)
    df_res.to_csv("results/simulation_results.csv", index=False)
    st.sidebar.success(f"Executed 30-day simulation!")

if step_btn:
    if st.session_state.env.current_day < st.session_state.sim_days:
        st.session_state.env.step(action=None)
        os.makedirs("results", exist_ok=True)
        df_res = pd.DataFrame(st.session_state.env.daily_history)
        df_res.to_csv("results/simulation_results.csv", index=False)
    else:
        st.sidebar.warning("End of simulation horizon reached.")

if play_btn:
    st.session_state.is_playing = True

if pause_btn:
    st.session_state.is_playing = False

# Auto-play loop logic
if st.session_state.is_playing and st.session_state.env.current_day < st.session_state.sim_days:
    st.session_state.env.step(action=None)
    os.makedirs("results", exist_ok=True)
    df_res = pd.DataFrame(st.session_state.env.daily_history)
    df_res.to_csv("results/simulation_results.csv", index=False)
    time.sleep(st.session_state.sim_speed)
    st.rerun()

# Extract Live Simulator Engine State
env = st.session_state.env
current_day = env.current_day
obs = env._get_observation()
history_df = pd.DataFrame(env.daily_history) if env.daily_history else pd.DataFrame()

# TIMELINE PROGRESS BAR
progress_pct = float(current_day) / float(st.session_state.sim_days)
st.progress(progress_pct, text=f"Simulation Clock: Day {current_day} of {st.session_state.sim_days} discrete days ({progress_pct*100:.0f}%)")

# LIVE OPERATIONAL ALERTS BANNER
if history_df is not None and not history_df.empty:
    last_snap = history_df.iloc[-1]
    if last_snap.get('daily_unfulfilled', 0) > 0:
        st.markdown(f"""
        <div class="alert-banner">
            ⚠️ <b>CRITICAL SUPPLY SHORTAGE ALERT (Day {current_day})</b>: Unfulfilled customer demand of {last_snap['daily_unfulfilled']:,.0f} units recorded today due to warehouse inventory depletion!
        </div>
        """, unsafe_allow_html=True)

# MAIN INTERFACE TABS
tab_ops, tab_world, tab_logistics, tab_decision, tab_analytics = st.tabs([
    "🎛️ Operations Control Center",
    "🌐 Physical Network & Entity Inspector",
    "📦 Active Freight & Logistics",
    "⚡ Scenario & Decision Support",
    "📊 System Analytics & KPIs"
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
        <div class="op-label">Clock Day</div>
        <div class="op-value">Day {current_day}</div>
        <div class="op-subtext">Discrete time step</div>
    </div>
    """, unsafe_allow_html=True)

    k2.markdown(f"""
    <div class="op-card">
        <div class="op-label">Cum. Customer Demand</div>
        <div class="op-value">{env.cum_demand:,.0f}</div>
        <div class="op-subtext">Total requested units</div>
    </div>
    """, unsafe_allow_html=True)

    k3.markdown(f"""
    <div class="op-card">
        <div class="op-label">Cum. Fulfilled</div>
        <div class="op-value" style="color: #10b981;">{env.cum_fulfilled:,.0f}</div>
        <div class="op-subtext">Delivered to customers</div>
    </div>
    """, unsafe_allow_html=True)

    k4.markdown(f"""
    <div class="op-card">
        <div class="op-label">Cum. Shortage</div>
        <div class="op-value" style="color: #ef4444;">{env.cum_unfulfilled:,.0f}</div>
        <div class="op-subtext">Unfulfilled demand</div>
    </div>
    """, unsafe_allow_html=True)

    sl_val = env.calculate_service_level(env.cum_fulfilled, env.cum_demand)
    sl_col = "#10b981" if sl_val >= 85 else ("#f59e0b" if sl_val >= 50 else "#ef4444")
    k5.markdown(f"""
    <div class="op-card">
        <div class="op-label">Service Level</div>
        <div class="op-value" style="color: {sl_col};">{sl_val:.2f}%</div>
        <div class="op-subtext">(Fulfilled / Demand)</div>
    </div>
    """, unsafe_allow_html=True)

    k6.markdown(f"""
    <div class="op-card">
        <div class="op-label">Warehouse Stock</div>
        <div class="op-value">{env.wh_mgr.get_total_inventory():,.0f}</div>
        <div class="op-subtext">Current finished goods</div>
    </div>
    """, unsafe_allow_html=True)

    daily_prod = history_df['daily_production'].iloc[-1] if not history_df.empty and 'daily_production' in history_df.columns else 0.0
    k7.markdown(f"""
    <div class="op-card">
        <div class="op-label">Today's Production</div>
        <div class="op-value">{daily_prod:,.0f}</div>
        <div class="op-subtext">Plant output today</div>
    </div>
    """, unsafe_allow_html=True)

    k8.markdown(f"""
    <div class="op-card">
        <div class="op-label">Active In-Transit</div>
        <div class="op-value" style="color: #f59e0b;">{len(env.trans_mgr.active_shipments)}</div>
        <div class="op-subtext">Freight loads en route</div>
    </div>
    """, unsafe_allow_html=True)

    k9.markdown(f"""
    <div class="op-card">
        <div class="op-label">Total Dispatched</div>
        <div class="op-value">{env.cum_shipments_count}</div>
        <div class="op-subtext">Shipments created</div>
    </div>
    """, unsafe_allow_html=True)

    tot_cost = env.cum_transport_cost + env.cum_warehouse_cost
    k10.markdown(f"""
    <div class="op-card">
        <div class="op-label">Cum. Total Cost</div>
        <div class="op-value" style="color: #00f2fe;">${tot_cost:,.2f}</div>
        <div class="op-subtext">Freight + Holding</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # LIVE NETWORK FLOW & TIMELINE
    col_f1, col_f2 = st.columns([1.6, 1])

    with col_f1:
        st.markdown("#### 🌐 Real-Time Supply Chain Physical Flow")
        flow_val = env.cum_fulfilled if env.cum_fulfilled > 0 else 100.0
        fig_sankey = go.Figure(data=[go.Sankey(
            node=dict(
                pad=20,
                thickness=20,
                line=dict(color="#334155", width=1),
                label=["Plants (Suppliers)", "Origin Ports", "Freight Carriers", "Warehouses", "Customers"],
                color=["#38bdf8", "#818cf8", "#f59e0b", "#10b981", "#ec4899"]
            ),
            link=dict(
                source=[0, 1, 2, 3],
                target=[1, 2, 3, 4],
                value=[flow_val, flow_val, flow_val, flow_val],
                color="rgba(0, 242, 254, 0.25)"
            )
        )])
        fig_sankey.update_layout(
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            font=dict(size=12, color="#f8fafc"),
            height=300,
            margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_sankey, use_container_width=True)

    with col_f2:
        st.markdown("#### 📜 Live Event Log")
        events = env.events_log[-12:] if env.events_log else []
        timeline_html = '<div class="event-log-container">'
        if not events:
            timeline_html += '<div class="event-line">Simulation initialized at Day 0. Click <b>▶️ Run All</b> or <b>⏩ Step Day</b> to simulate.</div>'
        else:
            for ev in reversed(events):
                timeline_html += f'<div class="event-line"><span class="event-day">Day {ev["day"]}</span>: {ev["event"]}</div>'
        timeline_html += '</div>'
        st.markdown(timeline_html, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TAB 2: PHYSICAL NETWORK & ENTITY INSPECTOR
# -----------------------------------------------------------------------------
with tab_world:
    st.markdown("### 🔍 Interactive Entity State Inspector")
    
    col_sel1, col_sel2 = st.columns(2)
    selected_entity_type = col_sel1.selectbox("Select Network Entity Class", ["Plant / Supplier", "Warehouse", "Active In-Transit Shipment"])
    
    if selected_entity_type == "Plant / Supplier":
        plant_codes = sorted(list(env.plant_mgr.plants.keys()))
        sel_plant = col_sel2.selectbox("Select Plant", plant_codes) if plant_codes else "PLANT01"
        
        p_info = env.plant_mgr.plants.get(sel_plant, {})
        st.markdown(f"#### Plant Inspector: `{sel_plant}`")
        
        pi1, pi2, pi3 = st.columns(3)
        pi1.write(f"**Daily Capacity (`WhCapacities.csv`)**: {p_info.get('daily_capacity', 0):,.0f} units")
        pi2.write(f"**Capacity Used Today**: {p_info.get('used_capacity_today', 0):,.0f} units")
        pi3.write(f"**Ports Connected (`PlantPorts.csv`)**: {', '.join(p_info.get('ports', []))}")
        
        st.write(f"**Products Supported (`ProductsPerPlant.csv`)**: {len(p_info.get('products', []))} products assigned")
        if p_info.get('products'):
            st.json(list(p_info.get('products'))[:10])

    elif selected_entity_type == "Warehouse":
        plant_codes = sorted(list(env.plant_mgr.plants.keys()))
        sel_wh = col_sel2.selectbox("Select Warehouse Location", plant_codes) if plant_codes else "PLANT01"
        
        wh_cost = env.wh_mgr.wh_costs.get(sel_wh, 0.5)
        st.markdown(f"#### Warehouse Inspector: `{sel_wh}`")
        st.write(f"**Unit Holding Cost (`WhCosts.csv`)**: ${wh_cost:.4f} / unit / day")
        
        # Calculate warehouse inventory for this plant across products
        wh_inventory_items = {prod: qty for (p, prod), qty in env.wh_mgr.inventory.items() if p == sel_wh}
        st.write(f"**Total Warehouse Inventory Balance**: {sum(wh_inventory_items.values()):,.0f} units")
        
        if wh_inventory_items:
            df_wh_items = pd.DataFrame([{"Product_ID": prod, "Inventory_Units": qty} for prod, qty in wh_inventory_items.items()])
            st.dataframe(df_wh_items.head(15), use_container_width=True)

    else:
        st.markdown("#### Active Freight Shipments Inspector")
        active_ships = env.trans_mgr.active_shipments
        if not active_ships:
            st.info("No shipments currently in transit.")
        else:
            ship_data = []
            for s in active_ships:
                ship_data.append({
                    "Shipment ID": s.shipment_id,
                    "Plant Origin": s.plant_code,
                    "Product ID": s.product_id,
                    "Quantity": s.quantity,
                    "Weight (kg)": s.weight,
                    "Carrier": s.carrier,
                    "Dispatch Day": s.dispatch_day,
                    "Arrival Day": s.arrival_day,
                    "ETA (Days Left)": max(0, s.arrival_day - current_day),
                    "Freight Cost ($)": s.transport_cost
                })
            df_ships = pd.DataFrame(ship_data)
            st.dataframe(df_ships, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: ACTIVE FREIGHT & LOGISTICS
# -----------------------------------------------------------------------------
with tab_logistics:
    st.markdown("### 🚚 Freight Logistics & Transport Monitoring")
    
    col_l1, col_l2 = st.columns(2)
    
    with col_l1:
        st.markdown("#### Freight Rates Engine (`FreightRates.csv`)")
        if env.trans_mgr.freight_rates_df is not None:
            st.dataframe(env.trans_mgr.freight_rates_df.head(10), use_container_width=True)
            
    with col_l2:
        st.markdown("#### Plant-Port Mappings (`PlantPorts.csv`)")
        pp_list = []
        for p, ports in env.trans_mgr.plant_ports.items():
            pp_list.append({"Plant_Code": p, "Assigned_Ports": ", ".join(ports)})
        st.dataframe(pd.DataFrame(pp_list), use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: SCENARIO & DECISION SUPPORT
# -----------------------------------------------------------------------------
with tab_decision:
    st.markdown("### ⚡ Operational Decision Support & What-If Scenario Analysis")
    
    st.markdown("""
    Evaluate how replenishment policy parameters affect service level and total supply chain cost.
    """)
    
    dc1, dc2 = st.columns(2)
    with dc1:
        dec_inv_days = st.slider("Target Initial Inventory Days", min_value=1, max_value=30, value=7)
        dec_reorder = st.number_input("Reorder Threshold (Units)", min_value=100.0, max_value=5000.0, value=500.0, step=100.0)
        
    with dc2:
        dec_batch = st.number_input("Replenishment Batch Size (Units)", min_value=500.0, max_value=10000.0, value=1000.0, step=500.0)
        dec_sim_days = st.slider("Scenario Days", min_value=10, max_value=60, value=30)
        
    if st.button("🚀 Run Scenario Comparison", use_container_width=True):
        with st.spinner("Executing scenario simulation..."):
            sim_env = DigitalTwin(
                data_dir=".",
                simulation_days=dec_sim_days,
                initial_inventory_mode="days_of_demand",
                inventory_days=dec_inv_days,
                reorder_threshold=dec_reorder,
                replenishment_batch_size=dec_batch
            )
            sim_env.reset()
            while sim_env.current_day < dec_sim_days:
                sim_env.step(action=None)
                
            scen_summary = sim_env.get_summary()
            
            st.success("Scenario Execution Complete!")
            
            res_c1, res_c2, res_c3, res_c4 = st.columns(4)
            res_c1.metric("Total Demand", f"{scen_summary['Total Demand']:,.0f}")
            res_c2.metric("Fulfilled", f"{scen_summary['Total Fulfilled']:,.0f}")
            res_c3.metric("Service Level", f"{scen_summary['Service Level (%)']:.2f}%")
            res_c4.metric("Total Cost", f"${scen_summary['Total Cost ($)']:,.2f}")

# -----------------------------------------------------------------------------
# TAB 5: SYSTEM ANALYTICS & KPIS
# -----------------------------------------------------------------------------
with tab_analytics:
    st.markdown("### 📊 Performance Analytics & Historical Trajectory")
    
    if not history_df.empty:
        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
        
        # Chart 1: Inventory Over Time
        fig_inv = px.line(
            history_df, x='day', y='total_inventory',
            title="Warehouse Inventory Trajectory (Units)",
            color_discrete_sequence=['#00f2fe']
        )
        fig_inv.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#040814", font_color="#f8fafc")
        c1.plotly_chart(fig_inv, use_container_width=True)

        # Chart 2: Demand vs Fulfilled
        fig_dem = go.Figure()
        fig_dem.add_trace(go.Bar(x=history_df['day'], y=history_df['daily_demand'], name="Demand", marker_color="#f59e0b"))
        fig_dem.add_trace(go.Bar(x=history_df['day'], y=history_df['daily_fulfilled'], name="Fulfilled", marker_color="#10b981"))
        fig_dem.update_layout(
            title="Daily Customer Demand vs. Fulfilled Demand",
            barmode='group',
            paper_bgcolor="#0f172a", plot_bgcolor="#040814", font_color="#f8fafc"
        )
        c2.plotly_chart(fig_dem, use_container_width=True)

        # Chart 3: Unfulfilled Shortage
        fig_short = px.area(
            history_df, x='day', y='daily_unfulfilled',
            title="Daily Unfulfilled Demand / Shortage Backlog (Units)",
            color_discrete_sequence=['#ef4444']
        )
        fig_short.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#040814", font_color="#f8fafc")
        c3.plotly_chart(fig_short, use_container_width=True)

        # Chart 4: Cumulative Costs
        fig_cost = go.Figure()
        fig_cost.add_trace(go.Scatter(x=history_df['day'], y=history_df['cum_warehouse_cost'], name="Warehouse Holding Cost", stackgroup='one', fillcolor="rgba(16, 185, 129, 0.4)", line=dict(color="#10b981")))
        fig_cost.add_trace(go.Scatter(x=history_df['day'], y=history_df['cum_transport_cost'], name="Freight Transport Cost", stackgroup='one', fillcolor="rgba(0, 242, 254, 0.4)", line=dict(color="#00f2fe")))
        fig_cost.update_layout(
            title="Cumulative Cost Breakdown ($)",
            paper_bgcolor="#0f172a", plot_bgcolor="#040814", font_color="#f8fafc"
        )
        tc_summary = env.get_summary()
        c4.plotly_chart(fig_cost, use_container_width=True)
        
        st.markdown("#### Verified 30-Day Aggregates Table")
        st.json(tc_summary)
