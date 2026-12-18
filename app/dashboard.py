"""Streamlit review dashboard for one pipeline run.

    streamlit run app/dashboard.py

Reads runs/<name>/summary.json, events.db/csv, annotated.mp4, screenshots/ and
crops/. Grounding alerts are reviewed as pending -> confirmed or dismissed.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gopetrol.config import load_config, resolve_path  # noqa: E402
from gopetrol.storage.events import REVIEW_STATUSES, ensure_schema, update_review  # noqa: E402
from gopetrol.vlm import VLMError, build_verifier, pick_evidence  # noqa: E402

st.set_page_config(page_title="Petroleum Station SOP Monitor SOP Monitor", layout="wide")

st.sidebar.header("Run")
run_dir = st.sidebar.text_input("Run directory", "runs/demo")
run = resolve_path(run_dir)

summary_path = run / "summary.json"
csv_path = run / "events.csv"
db_path = run / "events.db"
video_path = run / "annotated.mp4"

if not summary_path.is_file():
    st.warning(f"No run found at {run}. Run scripts/run_video.py first.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))

st.title("Petroleum Station SOP Monitor SOP Monitor")
st.caption(f"site: {summary.get('site_id')} | detector: {summary.get('detector')}")

review_enabled = db_path.is_file()
if review_enabled:
    ensure_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM alerts ORDER BY timestamp", conn)
    source = str(db_path)
else:
    df = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    for column, default in (
        ("id", pd.Series(range(1, len(df) + 1))),
        ("review_status", "pending"),
        ("review_note", ""),
        ("crop", ""),
        ("clamp_crop", ""),
    ):
        if column not in df.columns:
            df[column] = default
    source = str(csv_path) if csv_path.is_file() else "no log"

total = len(df)
pending = int((df["review_status"] == "pending").sum()) if total else 0
confirmed = int((df["review_status"] == "confirmed").sum()) if total else 0
dismissed = int((df["review_status"] == "dismissed").sum()) if total else 0
critical_confirmed = (
    int(((df["severity"] == "critical") & (df["review_status"] == "confirmed")).sum())
    if total
    else 0
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Alerts", total)
c2.metric("Pending review", pending)
c3.metric("Confirmed", confirmed)
c4.metric("Dismissed", dismissed)
c5.metric("Confirmed critical", critical_confirmed)
st.caption(f"review source: {source}")

left, right = st.columns([3, 2])
with left:
    if video_path.is_file():
        st.video(str(video_path))
    else:
        st.info("No annotated video for this run.")
with right:
    st.subheader("Alerts by rule")
    by_rule = summary.get("alerts_by_rule") or {}
    if by_rule:
        st.bar_chart(pd.Series(by_rule, name="alerts"))
    else:
        st.write("None")

st.subheader("Review queue")
if not review_enabled:
    st.info("Review changes need `events.db`. This run only has a CSV log.")
elif df.empty:
    st.write("No alerts logged.")
else:
    f1, f2, f3 = st.columns(3)
    default_status = ["pending"] if pending else list(REVIEW_STATUSES)
    status_filter = f1.multiselect("Status", list(REVIEW_STATUSES), default=default_status)
    rule_filter = f2.multiselect(
        "Rule",
        sorted(df["rule_id"].dropna().unique().tolist()),
        default=sorted(df["rule_id"].dropna().unique().tolist()),
    )
    severity_filter = f3.multiselect(
        "Severity",
        sorted(df["severity"].dropna().unique().tolist()),
        default=sorted(df["severity"].dropna().unique().tolist()),
    )
    filtered = df[
        df["review_status"].isin(status_filter)
        & df["rule_id"].isin(rule_filter)
        & df["severity"].isin(severity_filter)
    ].copy()

    if filtered.empty:
        st.success("Nothing matches these filters.")
    else:
        display_columns = [
            "id",
            "timestamp",
            "rule_id",
            "severity",
            "confidence",
            "review_status",
            "review_note",
        ]
        editable = filtered[display_columns].copy()
        edited = st.data_editor(
            editable,
            width="stretch",
            hide_index=True,
            key="review_editor",
            disabled=["id", "timestamp", "rule_id", "severity", "confidence"],
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "timestamp": st.column_config.NumberColumn("Time (s)", format="%.2f"),
                "rule_id": "Rule",
                "severity": "Severity",
                "confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
                "review_status": st.column_config.SelectboxColumn(
                    "Review",
                    options=list(REVIEW_STATUSES),
                    required=True,
                ),
                "review_note": st.column_config.TextColumn("Note"),
            },
        )
        if st.button("Save review changes", type="primary"):
            original = filtered.set_index("id")
            changed = 0
            for _, row in edited.iterrows():
                alert_id = int(row["id"])
                before = original.loc[alert_id]
                status = str(row["review_status"])
                note = str(row["review_note"] or "")
                before_note = str(before["review_note"] or "")
                if status != before["review_status"] or note != before_note:
                    update_review(db_path, alert_id, status, note)
                    changed += 1
            if changed:
                st.success(f"Saved {changed} review change(s).")
                st.rerun()
            else:
                st.info("No changes to save.")

        st.markdown("**Evidence for selected alert**")
        options = filtered["id"].tolist()
        selected_id = st.selectbox(
            "Alert",
            options,
            format_func=lambda value: (
                f"#{int(value)} | {filtered.loc[filtered['id'] == value, 'timestamp'].iloc[0]:.1f}s | "
                f"{filtered.loc[filtered['id'] == value, 'rule_id'].iloc[0]}"
            ),
        )
        selected = filtered[filtered["id"] == selected_id].iloc[0]
        evidence = st.columns(3)
        for column, label, field in (
            (evidence[0], "Full frame", "screenshot"),
            (evidence[1], "Tanker context", "crop"),
            (evidence[2], "Clamp close-up", "clamp_crop"),
        ):
            path_value = selected.get(field, "")
            if isinstance(path_value, str) and path_value and Path(path_value).is_file():
                column.image(path_value, caption=label, width="stretch")
            else:
                column.info(f"No {label.lower()} for this alert.")
        with st.expander("Alert state"):
            try:
                st.json(json.loads(selected.get("states") or "{}"))
            except json.JSONDecodeError:
                st.code(str(selected.get("states")))

        st.markdown("**VLM second opinion**")
        try:
            verifier = build_verifier(load_config().get("vlm", {}))
        except VLMError as exc:
            verifier = None
            st.warning(str(exc))
        if verifier is None:
            st.caption(
                "VLM verifier is disabled. Set `vlm.enabled: true` and point "
                "`vlm.endpoint` at an OpenAI-compatible vision model."
            )
        else:
            evidence_path = pick_evidence(selected.to_dict())
            if evidence_path is None:
                st.info("No evidence crop is available for this alert.")
            else:
                alert_key = f"{run.resolve()}:{int(selected_id)}"
                if st.button("Ask VLM if the clamp is connected", key=f"vlm_run:{alert_key}"):
                    try:
                        with st.spinner("Checking the evidence crop..."):
                            verdict = verifier.verify(evidence_path)
                        st.session_state[f"vlm_verdict:{alert_key}"] = verdict
                    except VLMError as exc:
                        st.error(str(exc))
                verdict = st.session_state.get(f"vlm_verdict:{alert_key}")
                if verdict is not None:
                    st.write(verdict.summary())
                    st.caption(
                        f"model: {verdict.model or 'unknown'} | "
                        f"latency: {verdict.latency_s:.1f}s | "
                        f"suggested review: {verdict.suggested_review}"
                    )
                    if verdict.suggested_review != "pending":
                        if st.button("Apply VLM suggestion", key=f"vlm_apply:{alert_key}"):
                            note = str(selected.get("review_note") or "").strip()
                            note = f"{note}\n{verdict.summary()}".strip()
                            update_review(
                                db_path,
                                int(selected_id),
                                verdict.suggested_review,
                                note,
                            )
                            st.rerun()

st.subheader("Violation log")
if df.empty:
    st.write("No violations logged.")
else:
    st.dataframe(
        df[
            [
                "id",
                "timestamp",
                "site_id",
                "rule_id",
                "rule_name",
                "severity",
                "confidence",
                "review_status",
                "review_note",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download reviewed CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"{summary.get('site_id', 'site')}_reviewed_violations.csv",
        mime="text/csv",
    )

