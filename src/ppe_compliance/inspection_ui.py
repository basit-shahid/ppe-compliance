"""Streamlit inspection summary for completed analyses."""
from pathlib import Path

import streamlit as st

from .reporting import inspection


def show_inspection(run: Path, data: dict):
    try:
        metrics, headers, rows = inspection(run, data)
    except (OSError, ValueError, KeyError):
        st.warning("The saved event log could not be read. Open the original reports below.")
        return
    photo = "workers" in data
    st.subheader("Inspection summary")
    if photo:
        labels = ["Workers", "PPE detected", "Review required", "Potential violations"]
    else:
        labels = ["Frames analyzed", "Tracks", "Flagged episodes", "Processing seconds"]
    with st.container(key="inspection_metrics"):
        for column, label in zip(st.columns(4), labels):
            column.metric(label, metrics[label])

    if "Analyzed FPS after startup" in metrics:
        st.caption(f"After the first result: {metrics['Analyzed FPS after startup']:.2f} analyzed FPS · "
                   f"People detected in {data['worker_frame_intervals']} of {data['processed_frames'] - 1} frames.")
    total = metrics["Workers" if photo else "Worker observations"]
    if total:
        statuses = ["PPE detected", "Review required", "Potential violations"]
        bars = "".join(f'<span style="flex:{metrics[label]}"></span>' for label in statuses)
        st.markdown(f'<div class="inspection-bar" aria-hidden="true">{bars}</div>', unsafe_allow_html=True)
        if not photo:
            st.caption(f"{total:,} worker observations across analyzed frames. A track can appear in multiple frames.")
        legend = "".join(f'<span class="{style}">{label} · {metrics[label]:,}</span>'
                         for label, style in zip(statuses, ["", "review", "violation"]))
        st.markdown(f'<div class="legend">{legend}</div>', unsafe_allow_html=True)
        st.markdown(f'**Helmet flags**  {metrics["Helmet flags"]}　 ·　 **Vest flags**  {metrics["Vest flags"]}')
        if not photo:
            st.caption("Equipment flags use evidence at the start of each alert. Track IDs apply only to this run.")
    else:
        st.info("No workers detected in the analyzed input. Check visibility before drawing conclusions.")
    late = metrics.get("Frames too late for tracking", 0)
    if late:
        st.caption(f"Frames too late for tracking: {late}. Workers in those frames require review.")
    if not photo and metrics["Flagged episodes"] == "Unavailable":
        st.caption("Episode details require a tracking log. The report includes observation totals.")
    elif not photo and not rows:
        st.caption("No flagged episodes. The CSV contains column headers only. Excel includes the inspection totals.")
    elif not photo and rows:
        with st.expander(f"Alert timeline · {len(rows)} {'episode' if len(rows) == 1 else 'episodes'}"):
            st.dataframe([dict(zip(headers, row)) for row in rows[:20]], hide_index=True, width="stretch")
            if len(rows) > 20:
                st.caption("Showing the first 20 episodes. Download the full timeline below.")
    if photo and not rows:
        st.caption("The CSV contains column headers only. Excel includes the inspection totals.")
    formats = [("CSV", "csv", "text/csv"),
               ("Excel", "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")]
    for column, (label, extension, mime) in zip(st.columns(2), formats):
        path = run / f"inspection.{extension}"
        try:
            column.download_button(f"Download {label}", path.read_bytes(), mime=mime,
                                   file_name=f"inspection-{run.name}.{extension}",
                                   width="stretch", on_click="ignore")
        except OSError:
            column.caption(f"{label} unavailable. Run the inspection again to regenerate it.")
