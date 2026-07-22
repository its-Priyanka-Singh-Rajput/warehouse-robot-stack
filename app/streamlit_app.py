"""Streamlit dashboard for the autonomous warehouse robot stack.

Triggers full nav -> detect -> pick trials in a headless PyBullet scene and
shows, for a selected trial: the occupancy grid with the A*-planned path and
the robot's actual executed trajectory, the camera frame captured at the
shelf with the YOLO detection box drawn on it, and a run log with real
success/failure and timing across every trial that has been run.
"""
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.trial_runner import run_batch, save_run_log, summarize
from src.viz import render_grid_and_path

st.set_page_config(page_title="Warehouse Robot Stack", layout="wide")

st.title("Autonomous Warehouse Robot Stack")
st.caption("SLAM-style navigation (occupancy grid + A*) -> YOLOv8 detection -> "
           "scripted pick, closed into one simulated robot run.")

if "results" not in st.session_state:
    st.session_state.results = []

with st.sidebar:
    st.header("Run controls")
    n_trials = st.slider("Number of trials", min_value=1, max_value=25, value=10)
    seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
    run_clicked = st.button("Run warehouse trials", type="primary")
    st.markdown("---")
    st.markdown(
        "Each trial: random start cell + random shelf target -> A* plan -> "
        "PyBullet robot follows path -> camera frame captured at the shelf -> "
        "YOLOv8n detection -> scripted grasp + lift attempt."
    )

if run_clicked:
    with st.spinner(f"Running {n_trials} trial(s) end to end..."):
        results = run_batch(n_trials, seed=int(seed), gui=False, save_frames=True)
        save_run_log(results)
        st.session_state.results = results

results = st.session_state.results

if not results:
    st.info("Set the number of trials in the sidebar and click **Run warehouse trials** "
            "to execute a real batch of navigate -> detect -> pick runs.")
    st.stop()

summary = summarize(results)

st.subheader("Aggregate results (real, from this run)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trials", summary["n_trials"])
c2.metric("Nav success rate", f"{summary['nav_success_rate'] * 100:.0f}%")
c3.metric("Detect success rate", f"{summary['detect_success_rate'] * 100:.0f}%")
c4.metric("Pick success rate", f"{summary['pick_success_rate'] * 100:.0f}%")
c5.metric("Avg trial time", f"{summary['avg_total_time_s']:.1f}s")
st.caption(
    f"{summary['trials_with_blocked_straight_line']} of {summary['n_trials']} trials had a "
    "straight line from start to target crossing a shelf -- A* had to route around it."
)

st.markdown("---")
st.subheader("Inspect a trial")

trial_ids = [r.log.trial_id for r in results]
selected_id = st.selectbox("Trial", trial_ids, format_func=lambda i: f"Trial {i}")
selected = next(r for r in results if r.log.trial_id == selected_id)
log = selected.log

col_map, col_frame = st.columns(2)

with col_map:
    st.markdown("**Occupancy grid: planned path vs. actual trajectory**")
    fig = render_grid_and_path(
        selected.grid, selected.path_cells, selected.trajectory_xy,
        log.start_cell, log.target_cell,
        title=f"Trial {log.trial_id}: {'NAV OK' if log.nav_success else 'NAV FAIL'}",
    )
    st.pyplot(fig, clear_figure=True)

with col_frame:
    st.markdown("**Captured shelf frame with detection**")
    if selected.frame_annotated is not None:
        st.image(selected.frame_annotated,
                  caption=f"detect_success={log.detect_success}, "
                          f"confidence={log.detect_confidence:.2f}")
    else:
        st.warning("No frame captured for this trial.")
    st.markdown(
        f"- Nav: **{'success' if log.nav_success else 'FAIL'}** "
        f"({log.nav_reason}, {log.nav_time_s}s, path {log.path_length_m}m "
        f"vs straight-line {log.straight_line_length_m}m)\n"
        f"- Detect: **{'success' if log.detect_success else 'FAIL'}** "
        f"({log.detect_time_s}s)\n"
        f"- Pick: **{'success' if log.pick_success else 'FAIL'}** "
        f"({log.pick_reason}, {log.pick_time_s}s, reach {log.pick_reach_m}m)"
    )

st.markdown("---")
st.subheader("Run log")
df = pd.DataFrame([asdict(r.log) for r in results])
st.dataframe(df, use_container_width=True)
