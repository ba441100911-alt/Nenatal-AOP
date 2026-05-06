"""
NeoSense AI — AI-Powered Early Warning System for NICU
=======================================================
Single-horizon (60s) prediction, corrected AOP/PB detection,
SpO2 clinical classification, multi-patient live simulation.

Run with:  streamlit run app.py
"""

import time
from collections import deque
from datetime import datetime
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from clinical_logic import (
    EventTracker,
    classify_risk,
    classify_spo2,
    detect_event,
    get_recommendation,
    risk_color,
)
from setup import setup_if_needed

# =====================================================================
# CONSTANTS
# =====================================================================
WINDOW_SIZE = 120  # seconds — enough for PB sliding window

PATIENT_REGISTRY = [
    {
        "id": "NEO-001", "name": "Baby Al-Farsi",
        "gestational_age": 28, "birth_weight": 1050,
        "sex": "Male", "days_of_life": 3,
        "diagnoses": "RDS, Apnea of Prematurity",
    },
    {
        "id": "NEO-002", "name": "Baby Rahman",
        "gestational_age": 31, "birth_weight": 1420,
        "sex": "Female", "days_of_life": 7,
        "diagnoses": "Apnea of Prematurity",
    },
    {
        "id": "NEO-003", "name": "Baby Khalid",
        "gestational_age": 26, "birth_weight": 820,
        "sex": "Male", "days_of_life": 12,
        "diagnoses": "BPD, Apnea of Prematurity, IVH Grade II",
    },
    {
        "id": "NEO-004", "name": "Baby Nasser",
        "gestational_age": 30, "birth_weight": 1280,
        "sex": "Female", "days_of_life": 5,
        "diagnoses": "Apnea of Prematurity, NEC Stage I",
    },
]


# =====================================================================
# CSS THEME
# =====================================================================
CLINICAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
    :root {
        --neo-surface: #ffffff; --neo-border: #e2e6ed;
        --neo-text-primary: #1a1f36; --neo-text-secondary: #5a6178;
        --neo-text-muted: #8892a8; --neo-accent: #1b6ef3;
        --neo-accent-light: #e8f0fe; --neo-green: #0d9b6a;
        --neo-green-bg: #e6f7f1; --neo-amber: #d97b0e;
        --neo-amber-bg: #fef4e6; --neo-red: #d1344b;
        --neo-red-bg: #fde8eb; --neo-radius: 8px;
        --neo-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
    }
    html, body, [class*="st-"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    .block-container { padding-top: 1.5rem !important; }
    header[data-testid="stHeader"] { background: transparent !important; }

    .neo-card {
        background: var(--neo-surface); border: 1px solid var(--neo-border);
        border-radius: var(--neo-radius); padding: 20px 24px;
        box-shadow: var(--neo-shadow); margin-bottom: 12px;
    }
    .neo-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 16px 0; border-bottom: 2px solid var(--neo-border); margin-bottom: 20px;
    }
    .neo-header-title { font-size: 28px; font-weight: 700; color: var(--neo-text-primary); letter-spacing: -0.5px; }
    .neo-header-subtitle { font-size: 13px; color: var(--neo-text-secondary); margin-top: 2px; }
    .neo-header-badge {
        display: inline-block; background: var(--neo-accent); color: white;
        font-size: 10px; font-weight: 600; padding: 3px 8px; border-radius: 4px;
        letter-spacing: 0.5px; text-transform: uppercase; margin-left: 10px; vertical-align: middle;
    }
    .neo-patient-bar {
        background: var(--neo-accent-light); border: 1px solid #c4d8f5;
        border-radius: var(--neo-radius); padding: 14px 20px;
        display: flex; flex-wrap: wrap; gap: 24px; align-items: center; margin-bottom: 16px;
    }
    .neo-patient-field { display: flex; flex-direction: column; }
    .neo-patient-label { font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; color: var(--neo-text-muted); }
    .neo-patient-value { font-size: 15px; font-weight: 600; color: var(--neo-text-primary); margin-top: 1px; }
    .neo-section-title {
        font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px;
        color: var(--neo-text-secondary); margin-bottom: 12px; padding-bottom: 8px;
        border-bottom: 1px solid var(--neo-border);
    }
    .neo-vital { text-align: center; padding: 16px 12px; }
    .neo-vital-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px; color: var(--neo-text-muted); }
    .neo-vital-value { font-family: 'IBM Plex Mono', monospace; font-size: 36px; font-weight: 500; color: var(--neo-text-primary); line-height: 1.1; margin: 4px 0; }
    .neo-vital-unit { font-size: 12px; color: var(--neo-text-secondary); }
    .neo-spo2-tag { display: inline-block; font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 4px; letter-spacing: 0.3px; margin-top: 6px; }
    .neo-risk-card { border-radius: var(--neo-radius); padding: 20px; text-align: center; color: white; box-shadow: var(--neo-shadow); }
    .neo-risk-prob { font-family: 'IBM Plex Mono', monospace; font-size: 40px; font-weight: 600; margin: 8px 0 4px; }
    .neo-risk-level { font-size: 14px; font-weight: 500; opacity: 0.9; }
    .neo-event-badge { display: inline-block; padding: 6px 16px; border-radius: 20px; font-size: 13px; font-weight: 600; letter-spacing: 0.3px; }
    .neo-event-aop { background: var(--neo-red-bg); color: var(--neo-red); border: 1px solid var(--neo-red); }
    .neo-event-pb { background: var(--neo-amber-bg); color: var(--neo-amber); border: 1px solid var(--neo-amber); }
    .neo-event-none { background: var(--neo-green-bg); color: var(--neo-green); border: 1px solid var(--neo-green); }
    .neo-rec-emergency { background: var(--neo-red-bg); border-left: 4px solid var(--neo-red); }
    .neo-rec-urgent { background: #fff3e6; border-left: 4px solid var(--neo-amber); }
    .neo-rec-caution { background: var(--neo-amber-bg); border-left: 4px solid #e6ac00; }
    .neo-rec-routine { background: var(--neo-green-bg); border-left: 4px solid var(--neo-green); }
    .neo-rec-info { background: var(--neo-accent-light); border-left: 4px solid var(--neo-accent); }
    .neo-rec-panel { border-radius: var(--neo-radius); padding: 16px 20px; }
    .neo-rec-title { font-size: 15px; font-weight: 600; color: var(--neo-text-primary); margin-bottom: 8px; }
    .neo-rec-action { font-size: 13px; color: var(--neo-text-secondary); padding: 3px 0 3px 16px; position: relative; }
    .neo-rec-action::before { content: ''; position: absolute; left: 0; top: 11px; width: 6px; height: 6px; border-radius: 50%; background: var(--neo-text-muted); }
    .neo-metric { text-align: center; padding: 14px; }
    .neo-metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 28px; font-weight: 600; color: var(--neo-text-primary); }
    .neo-metric-label { font-size: 11px; font-weight: 500; color: var(--neo-text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }
    .neo-live-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--neo-green); margin-right: 6px; animation: neo-pulse 1.5s ease-in-out infinite; }
    @keyframes neo-pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
    .neo-phase-tag { display: inline-block; font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 4px; letter-spacing: 0.3px; }
    .neo-phase-normal { background: var(--neo-green-bg); color: var(--neo-green); }
    .neo-phase-deterioration { background: var(--neo-amber-bg); color: var(--neo-amber); }
    .neo-phase-apnea { background: var(--neo-red-bg); color: var(--neo-red); }
    .neo-phase-recovery { background: var(--neo-accent-light); color: var(--neo-accent); }
    .neo-phase-stable { background: #f0f0f0; color: var(--neo-text-secondary); }
    .neo-phase-periodic_breathing { background: #ede8fe; color: #6c5ce7; }
    .neo-footer { font-size: 11px; color: var(--neo-text-muted); text-align: center; padding: 20px 0 10px; border-top: 1px solid var(--neo-border); margin-top: 24px; }
    .neo-chart-label { font-size: 12px; font-weight: 600; color: var(--neo-text-secondary); margin-bottom: 4px; }
    .neo-chart-stats { font-size: 11px; color: var(--neo-text-muted); margin-top: 2px; }
</style>
"""


# =====================================================================
# SIMULATION ENGINE
# =====================================================================
class PatientSimulator:
    """
    Per-patient vital sign generator with GA-adjusted baselines.

    Phase cycle:
        NORMAL -> PERIODIC_BREATHING -> NORMAL -> DETERIORATION -> APNEA ->
        RECOVERY -> STABLE -> (back to NORMAL)

    The PERIODIC_BREATHING phase generates the short-pause oscillation
    pattern (RR toggling between normal and <5) while keeping HR and SpO2
    stable — exactly what the detect_pb() function looks for.
    """

    def __init__(self, patient_info: dict, phase_offset: int = 0):
        ga = patient_info["gestational_age"]
        self.baseline_hr = 145 + (ga - 28) * 1.5
        self.baseline_spo2 = 94 + (ga - 26) * 0.5
        self.baseline_rr = 42 + (ga - 28) * 0.8
        self.phase = "NORMAL"
        self.phase_tick = phase_offset
        self.phase_duration = np.random.randint(40, 61)
        self.hr = self.baseline_hr
        self.spo2 = self.baseline_spo2
        self.rr = self.baseline_rr
        # Track which normal cycle we're on to alternate PB vs deterioration
        self._normal_count = 0

    def next_sample(self) -> Tuple[float, float, float]:
        self.phase_tick += 1
        if self.phase_tick >= self.phase_duration:
            self.phase_tick = 0
            if self.phase == "NORMAL":
                self._normal_count += 1
                # Alternate: every other normal period leads to PB instead of apnea
                if self._normal_count % 2 == 0:
                    self.phase = "PERIODIC_BREATHING"
                    self.phase_duration = 120  # exactly the PB window length
                else:
                    self.phase = "DETERIORATION"
                    self.phase_duration = np.random.randint(30, 61)
            elif self.phase == "PERIODIC_BREATHING":
                self.phase = "NORMAL"
                self.phase_duration = np.random.randint(30, 51)
            elif self.phase == "DETERIORATION":
                self.phase = "APNEA"
                self.phase_duration = np.random.randint(20, 31)
            elif self.phase == "APNEA":
                self.phase = "RECOVERY"
                self.phase_duration = np.random.randint(20, 31)
            elif self.phase == "RECOVERY":
                self.phase = "STABLE"
                self.phase_duration = np.random.randint(20, 41)
            elif self.phase == "STABLE":
                self.phase = "NORMAL"
                self.phase_duration = np.random.randint(40, 71)

        progress = self.phase_tick / max(self.phase_duration, 1)
        bhr, bspo2, brr = self.baseline_hr, self.baseline_spo2, self.baseline_rr

        if self.phase == "NORMAL":
            t_hr, t_spo2, t_rr = bhr, bspo2, brr

        elif self.phase == "PERIODIC_BREATHING":
            # KEY: HR and SpO2 stay at baseline (stable), but RR oscillates
            # between normal and near-zero in short 7-second pauses.
            # Pattern: 15s breathing + 7s pause, repeating
            cycle_pos = self.phase_tick % 22  # 15 + 7 = 22s cycle
            if cycle_pos < 15:
                t_rr = brr  # normal breathing
            else:
                t_rr = 1.0  # pause (RR near zero)
            t_hr = bhr
            t_spo2 = bspo2

        elif self.phase == "DETERIORATION":
            t_hr = bhr - 55 * progress
            t_spo2 = bspo2 - 10 * progress
            t_rr = brr - 38 * progress

        elif self.phase == "APNEA":
            t_hr = 80 + np.random.uniform(-5, 5)
            t_spo2 = 82 + np.random.uniform(-3, 3)
            t_rr = 2 + np.random.uniform(-1, 2)

        elif self.phase == "RECOVERY":
            t_hr = 80 + (bhr - 80) * progress
            t_spo2 = 82 + (bspo2 - 82) * progress
            t_rr = 5 + (brr - 5) * progress

        else:  # STABLE
            t_hr, t_spo2, t_rr = bhr, bspo2, brr

        # Exponential smoothing (smoother transitions)
        a = 0.3
        self.hr = self.hr * a + t_hr * (1 - a)
        self.spo2 = self.spo2 * a + t_spo2 * (1 - a)
        self.rr = self.rr * a + t_rr * (1 - a)

        hr = np.clip(self.hr + np.random.normal(0, 1.5), 40, 220)
        spo2 = np.clip(self.spo2 + np.random.normal(0, 0.4), 60, 100)
        rr = np.clip(self.rr + np.random.normal(0, 1.2), 0, 90)
        return round(hr, 1), round(spo2, 1), round(rr, 1)


# =====================================================================
# CORE FUNCTIONS
# =====================================================================
def get_patient_data(patient_id: str) -> dict:
    for p in PATIENT_REGISTRY:
        if p["id"] == patient_id:
            return p
    return PATIENT_REGISTRY[0]


def predict_risk(model, hr: float, spo2: float, rr: float) -> dict:
    """
    Run the SINGLE 60s model. Returns {"prob": float, "risk": str}.
    """
    features = pd.DataFrame([[hr, spo2, rr]], columns=["HR", "SpO2", "RR"])
    prob = float(model.predict_proba(features)[0, 1])
    return {"prob": prob, "risk": classify_risk(prob)}


def detect_events(hr_window: list, spo2_window: list, rr_window: list) -> str:
    """Wrapper around clinical_logic.detect_event."""
    return detect_event(hr_window, spo2_window, rr_window)


def update_event_log(tracker: EventTracker, event_type: str):
    """Log the current event into the tracker (handles deduplication internally)."""
    tracker.log_event(event_type)


# =====================================================================
# UI RENDERING FUNCTIONS
# =====================================================================
def render_header():
    st.markdown(
        '<div class="neo-header"><div>'
        '<span class="neo-header-title">NeoSense AI</span>'
        '<span class="neo-header-badge">MVP</span>'
        '<div class="neo-header-subtitle">AI-Powered Early Warning System for NICU</div>'
        '</div><div style="text-align:right;">'
        '<div style="font-size:12px; color:#8892a8;">'
        '<span class="neo-live-dot"></span> LIVE MONITORING</div>'
        '<div style="font-size:11px; color:#8892a8; margin-top:2px;">'
        + datetime.now().strftime("%d %b %Y  |  %H:%M:%S") +
        '</div></div></div>', unsafe_allow_html=True)


def render_patient_info(patient: dict):
    fields = [
        ("Patient", patient["name"]), ("MRN", patient["id"]),
        ("Gestational Age", f'{patient["gestational_age"]} weeks'),
        ("Birth Weight", f'{patient["birth_weight"]} g'),
        ("Sex", patient["sex"]), ("Day of Life", str(patient["days_of_life"])),
        ("Diagnoses", patient["diagnoses"]),
    ]
    inner = "".join(
        f'<div class="neo-patient-field">'
        f'<span class="neo-patient-label">{label}</span>'
        f'<span class="neo-patient-value">{value}</span></div>'
        for label, value in fields
    )
    st.markdown(f'<div class="neo-patient-bar">{inner}</div>', unsafe_allow_html=True)


def render_vitals(hr: float, spo2: float, rr: float, phase: str, spo2_class: dict):
    """Vital signs display with SpO2 clinical classification."""
    st.markdown('<div class="neo-section-title">Vital Signs</div>', unsafe_allow_html=True)

    phase_class = {
        "NORMAL": "neo-phase-normal", "DETERIORATION": "neo-phase-deterioration",
        "APNEA": "neo-phase-apnea", "RECOVERY": "neo-phase-recovery",
        "STABLE": "neo-phase-stable", "PERIODIC_BREATHING": "neo-phase-periodic_breathing",
    }.get(phase, "neo-phase-stable")

    cols = st.columns([1, 1, 1, 1])

    with cols[0]:
        st.markdown(
            f'<div class="neo-card neo-vital">'
            f'<div class="neo-vital-label">Heart Rate</div>'
            f'<div class="neo-vital-value" style="color:#d1344b;">{hr:.0f}</div>'
            f'<div class="neo-vital-unit">bpm</div></div>', unsafe_allow_html=True)

    with cols[1]:
        # SpO2 with clinical classification tag
        spo2_val_color = spo2_class["color"]
        st.markdown(
            f'<div class="neo-card neo-vital">'
            f'<div class="neo-vital-label">SpO2</div>'
            f'<div class="neo-vital-value" style="color:{spo2_val_color};">{spo2:.0f}</div>'
            f'<div class="neo-vital-unit">%</div>'
            f'<div class="neo-spo2-tag" style="background:{spo2_class["bg"]}; '
            f'color:{spo2_class["color"]};">{spo2_class["label"]}</div>'
            f'<div style="font-size:10px; color:#8892a8; margin-top:4px;">'
            f'{spo2_class["description"]}</div></div>', unsafe_allow_html=True)

    with cols[2]:
        rr_color = "#d1344b" if rr < 5 else "#1a1f36"
        st.markdown(
            f'<div class="neo-card neo-vital">'
            f'<div class="neo-vital-label">Respiratory Rate</div>'
            f'<div class="neo-vital-value" style="color:{rr_color};">{rr:.0f}</div>'
            f'<div class="neo-vital-unit">breaths/min</div></div>', unsafe_allow_html=True)

    with cols[3]:
        st.markdown(
            f'<div class="neo-card neo-vital">'
            f'<div class="neo-vital-label">Simulation Phase</div>'
            f'<div style="margin-top:12px;">'
            f'<span class="neo-phase-tag {phase_class}">{phase}</span>'
            f'</div></div>', unsafe_allow_html=True)


def render_prediction_panel(prediction: dict):
    """Single 60s apnea risk panel."""
    st.markdown('<div class="neo-section-title">Apnea Risk Prediction (60-Second Horizon)</div>',
                unsafe_allow_html=True)

    prob = prediction["prob"]
    risk = prediction["risk"]
    bg = risk_color(risk)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            f'<div class="neo-card neo-risk-card" style="background:{bg};">'
            f'<div style="font-size:11px; font-weight:600; text-transform:uppercase; '
            f'letter-spacing:0.8px; opacity:0.85;">Apnea Probability</div>'
            f'<div class="neo-risk-prob">{prob*100:.1f}%</div>'
            f'<div class="neo-risk-level">Risk Level: {risk}</div></div>',
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            '<div class="neo-card" style="padding:16px 20px;">'
            '<div style="font-size:12px; font-weight:600; color:#5a6178; '
            'margin-bottom:8px;">RISK THRESHOLDS</div>'
            '<div style="display:flex; gap:16px; flex-wrap:wrap;">'
            '<div style="flex:1; min-width:120px; padding:10px; border-radius:6px; '
            'background:#e6f7f1; text-align:center;">'
            '<div style="font-size:11px; font-weight:600; color:#0d9b6a;">LOW</div>'
            '<div style="font-size:20px; font-weight:600; color:#0d9b6a;">&lt; 30%</div>'
            '<div style="font-size:10px; color:#8892a8;">Routine monitoring</div></div>'
            '<div style="flex:1; min-width:120px; padding:10px; border-radius:6px; '
            'background:#fef4e6; text-align:center;">'
            '<div style="font-size:11px; font-weight:600; color:#d97b0e;">MODERATE</div>'
            '<div style="font-size:20px; font-weight:600; color:#d97b0e;">30-70%</div>'
            '<div style="font-size:10px; color:#8892a8;">Increase monitoring</div></div>'
            '<div style="flex:1; min-width:120px; padding:10px; border-radius:6px; '
            'background:#fde8eb; text-align:center;">'
            '<div style="font-size:11px; font-weight:600; color:#d1344b;">HIGH</div>'
            '<div style="font-size:20px; font-weight:600; color:#d1344b;">&gt; 70%</div>'
            '<div style="font-size:10px; color:#8892a8;">Stimulation + airway</div></div>'
            '</div></div>', unsafe_allow_html=True)


def render_event_detection(current_event: str, tracker: EventTracker):
    st.markdown('<div class="neo-section-title">Event Detection & Tracking</div>',
                unsafe_allow_html=True)

    badge = {"AOP": ("neo-event-aop", "AOP DETECTED"),
             "PB": ("neo-event-pb", "PERIODIC BREATHING"),
             "None": ("neo-event-none", "NO ACTIVE EVENT")}
    cls, text = badge[current_event]

    cols = st.columns([2, 1, 1, 1])

    with cols[0]:
        st.markdown(
            f'<div class="neo-card" style="display:flex; align-items:center; '
            f'justify-content:center; min-height:90px;"><div>'
            f'<div style="font-size:10px; font-weight:600; text-transform:uppercase; '
            f'letter-spacing:0.8px; color:#8892a8; margin-bottom:8px; text-align:center;">'
            f'Current Event</div>'
            f'<span class="neo-event-badge {cls}">{text}</span></div></div>',
            unsafe_allow_html=True)

    with cols[1]:
        st.markdown(
            f'<div class="neo-card neo-metric">'
            f'<div class="neo-metric-value">{tracker.aop_count_last_hour()}</div>'
            f'<div class="neo-metric-label">AOP Events (1h)</div></div>',
            unsafe_allow_html=True)

    with cols[2]:
        st.markdown(
            f'<div class="neo-card neo-metric">'
            f'<div class="neo-metric-value">{tracker.aop_count_last_24h()}</div>'
            f'<div class="neo-metric-label">AOP Events (24h)</div></div>',
            unsafe_allow_html=True)

    with cols[3]:
        last_ts, last_type = tracker.get_last_event()
        if last_ts:
            elapsed = (datetime.now() - last_ts).total_seconds()
            if elapsed < 60:
                t_str = f"{int(elapsed)}s ago"
            elif elapsed < 3600:
                t_str = f"{int(elapsed // 60)}m ago"
            else:
                t_str = f"{int(elapsed // 3600)}h ago"
            display, sub = last_type, t_str
        else:
            display, sub = "---", "No events"
        st.markdown(
            f'<div class="neo-card neo-metric">'
            f'<div class="neo-metric-value">{display}</div>'
            f'<div class="neo-metric-label">Last Event ({sub})</div></div>',
            unsafe_allow_html=True)


def render_recommendation(recommendation: dict):
    st.markdown('<div class="neo-section-title">Clinical Recommendation</div>',
                unsafe_allow_html=True)
    urgency_cls = {"EMERGENCY": "neo-rec-emergency", "URGENT": "neo-rec-urgent",
                   "CAUTION": "neo-rec-caution", "ROUTINE": "neo-rec-routine",
                   "INFORMATIONAL": "neo-rec-info"}.get(recommendation["urgency"], "neo-rec-routine")
    actions = "".join(f'<div class="neo-rec-action">{a}</div>' for a in recommendation["actions"])
    st.markdown(
        f'<div class="neo-rec-panel {urgency_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center;">'
        f'<div class="neo-rec-title">{recommendation["title"]}</div>'
        f'<div style="font-size:10px; font-weight:600; text-transform:uppercase; '
        f'letter-spacing:0.8px; color:#8892a8;">{recommendation["urgency"]}</div>'
        f'</div>{actions}</div>', unsafe_allow_html=True)


def render_trend_charts(hr_hist, spo2_hist, rr_hist, prob_hist):
    st.markdown('<div class="neo-section-title">Vital Signs Trend (120 seconds)</div>',
                unsafe_allow_html=True)
    t = np.arange(-WINDOW_SIZE + 1, 1)
    hr_a, spo2_a, rr_a = np.array(hr_hist), np.array(spo2_hist), np.array(rr_hist)

    cols = st.columns(3)
    with cols[0]:
        st.markdown('<div class="neo-chart-label">Heart Rate (bpm)</div>', unsafe_allow_html=True)
        df = pd.DataFrame({"HR": hr_a, "Threshold (100)": [100]*WINDOW_SIZE}, index=t)
        st.line_chart(df, height=200, color=["#d1344b", "#c0c4cc"])
        st.markdown(f'<div class="neo-chart-stats">Now: {hr_a[-1]:.0f} | '
                    f'Min: {hr_a.min():.0f} | Mean: {hr_a.mean():.0f}</div>',
                    unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="neo-chart-label">SpO2 (%)</div>', unsafe_allow_html=True)
        df = pd.DataFrame({"SpO2": spo2_a, "Threshold (90)": [90]*WINDOW_SIZE}, index=t)
        st.line_chart(df, height=200, color=["#0d9b6a", "#c0c4cc"])
        st.markdown(f'<div class="neo-chart-stats">Now: {spo2_a[-1]:.0f}% | '
                    f'Min: {spo2_a.min():.0f}% | Mean: {spo2_a.mean():.0f}%</div>',
                    unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div class="neo-chart-label">Respiratory Rate (bpm)</div>', unsafe_allow_html=True)
        df = pd.DataFrame({"RR": rr_a, "Threshold (5)": [5]*WINDOW_SIZE}, index=t)
        st.line_chart(df, height=200, color=["#1b6ef3", "#c0c4cc"])
        st.markdown(f'<div class="neo-chart-stats">Now: {rr_a[-1]:.0f} | '
                    f'Min: {rr_a.min():.0f} | Mean: {rr_a.mean():.0f}</div>',
                    unsafe_allow_html=True)

    # Single probability trend
    st.markdown('<div class="neo-chart-label" style="margin-top:16px;">'
                'Apnea Probability (60s horizon, %)</div>', unsafe_allow_html=True)
    prob_df = pd.DataFrame({"Probability": [p * 100 for p in prob_hist]}, index=t)
    st.line_chart(prob_df, height=200, color=["#1b6ef3"])


def render_footer():
    st.markdown(
        '<div class="neo-footer">'
        'NeoSense AI  |  MVP for demonstration only. '
        'Not validated for clinical use. Always defer to qualified medical judgment.'
        '<br>Built with Streamlit  |  Model: Random Forest (scikit-learn)'
        '</div>', unsafe_allow_html=True)


# =====================================================================
# ENTRY POINT
# =====================================================================
st.set_page_config(page_title="NeoSense AI", page_icon="", layout="wide",
                   initial_sidebar_state="expanded")
setup_if_needed()


@st.cache_resource
def _load_model():
    """Load the single 60s model. Falls back to multi-model bundle for compatibility."""
    import os
    if os.path.exists("aop_model_60s.pkl"):
        return joblib.load("aop_model_60s.pkl")
    # Backward compatibility: if old multi-model bundle exists, extract the 60s model
    if os.path.exists("aop_models.pkl"):
        bundle = joblib.load("aop_models.pkl")
        return bundle[60]
    raise FileNotFoundError("No model file found. Run setup first.")


_model = _load_model()
st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

# ---- Session state ----
if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.selected_patient = PATIENT_REGISTRY[0]["id"]
    st.session_state.sim_speed = 1.0
    st.session_state.patients = {}
    for i, p in enumerate(PATIENT_REGISTRY):
        pid = p["id"]
        ga = p["gestational_age"]
        st.session_state.patients[pid] = {
            "simulator": PatientSimulator(p, phase_offset=i * 20),
            "hr_history": deque([145 + (ga - 28) * 1.5] * WINDOW_SIZE, maxlen=WINDOW_SIZE),
            "spo2_history": deque([94 + (ga - 26) * 0.5] * WINDOW_SIZE, maxlen=WINDOW_SIZE),
            "rr_history": deque([42 + (ga - 28) * 0.8] * WINDOW_SIZE, maxlen=WINDOW_SIZE),
            "prob_history": deque([0.05] * WINDOW_SIZE, maxlen=WINDOW_SIZE),
            "event_tracker": EventTracker(),
        }

# ---- Sidebar ----
with st.sidebar:
    st.markdown(
        '<div style="padding:8px 0 16px;">'
        '<div style="font-size:20px; font-weight:700;">NeoSense AI</div>'
        '<div style="font-size:11px; color:#8892a8; margin-top:2px;">NICU Monitoring Console</div>'
        '</div>', unsafe_allow_html=True)
    st.markdown("---")

    patient_opts = {p["id"]: f'{p["name"]}  ({p["id"]})' for p in PATIENT_REGISTRY}
    selected = st.selectbox(
        "SELECT PATIENT", options=list(patient_opts.keys()),
        format_func=lambda x: patient_opts[x],
        index=list(patient_opts.keys()).index(st.session_state.selected_patient))
    st.session_state.selected_patient = selected

    st.markdown("---")
    speed = st.select_slider("UPDATE SPEED", options=[0.5, 1.0, 1.5, 2.0, 3.0],
                             value=st.session_state.sim_speed, format_func=lambda x: f"{x}x")
    st.session_state.sim_speed = speed

    st.markdown("---")
    st.markdown('<div style="font-size:11px; font-weight:600; text-transform:uppercase; '
                'letter-spacing:0.8px; color:#8892a8; margin-bottom:8px;">All Patients</div>',
                unsafe_allow_html=True)

    for p in PATIENT_REGISTRY:
        pid = p["id"]
        ps = st.session_state.patients[pid]
        phase = ps["simulator"].phase
        is_sel = pid == selected
        border = "#1b6ef3" if is_sel else "#e2e6ed"
        bg = "#e8f0fe" if is_sel else "#ffffff"
        dot_colors = {"NORMAL": "#0d9b6a", "DETERIORATION": "#d97b0e",
                      "APNEA": "#d1344b", "RECOVERY": "#1b6ef3",
                      "STABLE": "#8892a8", "PERIODIC_BREATHING": "#6c5ce7"}
        dot = dot_colors.get(phase, "#8892a8")
        st.markdown(
            f'<div style="background:{bg}; border:1px solid {border}; border-radius:6px; '
            f'padding:8px 12px; margin-bottom:6px; font-size:12px;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<span style="font-weight:600;">{p["name"]}</span>'
            f'<span style="width:8px; height:8px; border-radius:50%; background:{dot}; '
            f'display:inline-block;"></span></div>'
            f'<div style="color:#8892a8; font-size:10px; margin-top:2px;">'
            f'{pid} | {p["gestational_age"]}w | {p["birth_weight"]}g</div></div>',
            unsafe_allow_html=True)

    st.markdown("---")
    if st.button("Reset All Patients", use_container_width=True):
        for pid_r in st.session_state.patients:
            pi = get_patient_data(pid_r)
            ps_r = st.session_state.patients[pid_r]
            ps_r["simulator"] = PatientSimulator(pi)
            ga = pi["gestational_age"]
            ps_r["hr_history"] = deque([145 + (ga - 28) * 1.5] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
            ps_r["spo2_history"] = deque([94 + (ga - 26) * 0.5] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
            ps_r["rr_history"] = deque([42 + (ga - 28) * 0.8] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
            ps_r["prob_history"] = deque([0.05] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
            ps_r["event_tracker"] = EventTracker()
        st.rerun()

# ---- Advance ALL patients every tick ----
for pid_a, ps_a in st.session_state.patients.items():
    sim = ps_a["simulator"]
    hr, spo2, rr = sim.next_sample()
    ps_a["hr_history"].append(hr)
    ps_a["spo2_history"].append(spo2)
    ps_a["rr_history"].append(rr)

    pred = predict_risk(_model, hr, spo2, rr)
    ps_a["prob_history"].append(pred["prob"])

    evt = detect_events(list(ps_a["hr_history"]), list(ps_a["spo2_history"]),
                        list(ps_a["rr_history"]))
    update_event_log(ps_a["event_tracker"], evt)

    ps_a["_last_hr"] = hr
    ps_a["_last_spo2"] = spo2
    ps_a["_last_rr"] = rr
    ps_a["_last_prediction"] = pred
    ps_a["_last_event"] = evt

# ---- Render selected patient ----
_pid = st.session_state.selected_patient
_patient = get_patient_data(_pid)
_ps = st.session_state.patients[_pid]

_hr = _ps["_last_hr"]
_spo2 = _ps["_last_spo2"]
_rr = _ps["_last_rr"]
_prediction = _ps["_last_prediction"]
_event = _ps["_last_event"]
_spo2_class = classify_spo2(_spo2)
_recommendation = get_recommendation(_prediction["risk"], _event)

render_header()
render_patient_info(_patient)
render_vitals(_hr, _spo2, _rr, _ps["simulator"].phase, _spo2_class)
render_prediction_panel(_prediction)
render_event_detection(_event, _ps["event_tracker"])
render_recommendation(_recommendation)
render_trend_charts(_ps["hr_history"], _ps["spo2_history"], _ps["rr_history"],
                    _ps["prob_history"])
render_footer()

# ---- Auto-refresh ----
time.sleep(1.0 / st.session_state.sim_speed)
st.rerun()
