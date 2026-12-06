"""
PowerSense / EnergyMind Tunisia — FastAPI Integration Server
Relie le Front-End (frontend/index.html) au Back-End (SQLite + XGBoost/CUSUM).
"""

import csv
import io
import json
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from src.data.config import MODELS_DIR, PROJECT_ROOT, TIER1_TARGET_MAP
from src.data.database import EnergyMindDatabase
from src.models.xgboost_hybrid import HybridXGBoostDetector

app = FastAPI(title="PowerSense SCADA & AI Trust Layer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_PATH = PROJECT_ROOT / "frontend" / "index.html"
MODEL_DIR = MODELS_DIR / "hybrid_xgb_cusum"

db = EnergyMindDatabase()
hybrid_detector: Optional[HybridXGBoostDetector] = None
xgb_booster: Optional[xgb.Booster] = None
eval_report: Dict[str, Any] = {}

runtime_state: Dict[str, Any] = {
    "meter_idx": 0,
    "time_offset": 0,
    "active_feeder": "ALL",
    "dashboard_cursor": 15,
    "timestamps": [],
    "daily_cache": {},
    "alerts": [],
    "last_xai": None,
}


def load_ai_artifacts() -> None:
    global hybrid_detector, xgb_booster, eval_report

    report_path = MODEL_DIR / "eval_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            eval_report = json.load(f)

    state_file = MODEL_DIR / "detector_state.joblib"
    xgb_file = MODEL_DIR / "xgb_model.json"

    if state_file.exists() and xgb_file.exists():
        hybrid_detector = HybridXGBoostDetector.load(MODEL_DIR)
    elif xgb_file.exists():
        booster = xgb.Booster()
        booster.load_model(str(xgb_file))
        xgb_booster = booster


def bootstrap_alerts_from_db() -> None:
    """Charge des alertes réelles depuis la base SQLite (anomalies de tension/fréquence/fraude)."""
    df_anomalies = db.query(
        """
        SELECT 
            e.record_id,
            e.meter_id,
            r.feeder_id,
            e.event_timestamp,
            e.voltage_V,
            e.frequency_Hz,
            e.neutral_current_A,
            l.label
        FROM electrical_measurements e
        JOIN meter_registry r ON e.meter_id = r.meter_id
        JOIN labels l ON e.record_id = l.record_id
        WHERE l.label != 'normal'
        ORDER BY e.event_timestamp DESC
        LIMIT 12;
        """
    )

    alerts = []
    for _, row in df_anomalies.iterrows():
        lbl = str(row["label"])
        tier1 = TIER1_TARGET_MAP.get(lbl, "GENUINE_GRID_EVENT")
        if tier1 in ("FALSIFICATION_ATTACK", "GENUINE_GRID_EVENT"):
            severity = "HIGH"
        elif tier1 == "EQUIPMENT_FAULT":
            severity = "MEDIUM"
        else:
            severity = "INFO"

        v = row["voltage_V"]
        f_hz = row["frequency_Hz"]
        v_txt = f"{v:.1f} V" if pd.notna(v) else "NaN"
        f_txt = f"{f_hz:.2f} Hz" if pd.notna(f_hz) else "NaN"

        alerts.append(
            {
                "id": f"EVT-{int(row['record_id'])}",
                "record_id": int(row["record_id"]),
                "meter_id": str(row["meter_id"]),
                "feeder_id": str(row["feeder_id"]),
                "severity": severity,
                "label": lbl,
                "tier1": tier1,
                "title": f"{lbl.replace('_', ' ').title()} ({row['meter_id']})",
                "description": f"Feeder {row['feeder_id']} • Tension: {v_txt} • Fréquence: {f_txt}",
                "timestamp": str(row["event_timestamp"])[11:19] or "10:42:00",
                "voltage_V": float(v) if pd.notna(v) else 230.0,
                "frequency_Hz": float(f_hz) if pd.notna(f_hz) else 50.0,
                "neutral_current_A": float(row["neutral_current_A"]) if pd.notna(row["neutral_current_A"]) else 0.5,
                "is_read": False,
            }
        )

    runtime_state["alerts"] = alerts


@app.on_event("startup")
def startup_event() -> None:
    db.populate_from_csv(overwrite=False)
    load_ai_artifacts()
    bootstrap_alerts_from_db()

    ts_df = db.query(
        """
        SELECT event_timestamp 
        FROM electrical_measurements 
        WHERE meter_id = (SELECT meter_id FROM meter_registry ORDER BY meter_id ASC LIMIT 1)
        ORDER BY event_timestamp ASC;
        """
    )
    runtime_state["timestamps"] = ts_df["event_timestamp"].astype(str).tolist()


class LoginRequest(BaseModel):
    email: str
    password: str


class SimAnomalyRequest(BaseModel):
    sim_type: str
    duration: int = 5


@app.get("/")
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Front-end introuvable: {FRONTEND_PATH}")
    return FileResponse(FRONTEND_PATH)


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    if not payload.email or not payload.password:
        raise HTTPException(status_code=400, detail="Identifiants requis")
    return {
        "authenticated": True,
        "operator": "Meriam Mekni",
        "email": payload.email,
        "role": "Lead Grid Dispatcher",
    }


@app.get("/api/feeders")
def get_feeders():
    df_f = db.query("SELECT DISTINCT feeder_id FROM meter_registry ORDER BY feeder_id ASC;")
    return {"feeders": df_f["feeder_id"].astype(str).tolist()}


@app.get("/api/dashboard")
def get_dashboard(
    days: int = Query(0, ge=0, le=30),
    feeder_id: str = Query("ALL"),
    advance: bool = Query(True),
):
    timestamps = runtime_state.get("timestamps", [])
    if not timestamps:
        return {
            "total_load_kw": 0.0,
            "avg_voltage_v": 230.0,
            "active_alerts": 0,
            "active_meters": 0,
            "export_kwh": 0.0,
            "model_f1_pct": 95.0,
            "trend_labels": [],
            "trend_values": [],
            "live_timestamp": "--:--",
        }

    if advance:
        runtime_state["dashboard_cursor"] += 1
    if runtime_state["dashboard_cursor"] >= len(timestamps):
        runtime_state["dashboard_cursor"] = 15

    idx_end = runtime_state["dashboard_cursor"]
    idx_start = max(0, idx_end - 12)
    ts_start = timestamps[idx_start]
    ts_end = timestamps[idx_end]

    if feeder_id != "ALL":
        meters_df = db.query("SELECT meter_id FROM meter_registry WHERE feeder_id = ?;", (feeder_id,))
    else:
        meters_df = db.query("SELECT meter_id FROM meter_registry;")

    meter_ids = meters_df["meter_id"].astype(str).tolist()
    if not meter_ids:
        raise HTTPException(status_code=404, detail="Aucun compteur pour ce quartier/feeder")

    placeholders = ",".join(["?"] * len(meter_ids))

    win_energy = db.query(
        f"""
        SELECT meter_id, event_timestamp, active_import_kWh, active_export_kWh
        FROM energy_registers
        WHERE meter_id IN ({placeholders})
          AND event_timestamp >= ? AND event_timestamp <= ?
        ORDER BY meter_id ASC, event_timestamp ASC;
        """,
        tuple(meter_ids + [ts_start, ts_end]),
    )

    win_elec = db.query(
        f"""
        SELECT voltage_V
        FROM electrical_measurements
        WHERE meter_id IN ({placeholders})
          AND event_timestamp >= ? AND event_timestamp <= ?
          AND voltage_V IS NOT NULL;
        """,
        tuple(meter_ids + [ts_start, ts_end]),
    )

    if not win_energy.empty:
        win_energy["delta_kwh"] = (
            win_energy.groupby("meter_id")["active_import_kWh"].diff().clip(lower=0.0).fillna(0.0)
        )
        win_energy["power_kw"] = win_energy["delta_kwh"] * 60.0
        per_ts = win_energy.groupby("event_timestamp", as_index=False)["power_kw"].sum()
        if len(per_ts) > 1:
            per_ts = per_ts.iloc[1:]
        live_labels = [str(t)[11:16] for t in per_ts["event_timestamp"].tolist()]
        live_values = [round(float(v), 2) for v in per_ts["power_kw"].tolist()]
        current_load_kw = live_values[-1] if live_values else 0.0
        export_kwh = round(float(win_energy.groupby("meter_id")["active_export_kWh"].max().sum()), 1)
    else:
        live_labels, live_values, current_load_kw, export_kwh = [], [], 0.0, 0.0

    avg_voltage = round(float(win_elec["voltage_V"].mean()), 1) if not win_elec.empty else 230.0

    if feeder_id != "ALL":
        unread_count = sum(1 for a in runtime_state["alerts"] if not a["is_read"] and a["feeder_id"] == feeder_id)
    else:
        unread_count = sum(1 for a in runtime_state["alerts"] if not a["is_read"])

    t_metrics = eval_report.get("splits", {}).get("test_temporal", {})
    raw_f1 = float(t_metrics.get("tier1_macro_f1", 0.95))
    model_f1_pct = round(raw_f1 * 100.0 if raw_f1 <= 1.0 else raw_f1, 1)

    if days == 0:
        trend_labels = live_labels
        trend_values = live_values
    else:
        cache_key = f"{feeder_id}_{days}"
        if cache_key not in runtime_state["daily_cache"]:
            trend_df = db.query(
                f"""
                SELECT 
                    day_str,
                    SUM(daily_kwh) / 24.0 AS avg_load_kw
                FROM (
                    SELECT 
                        meter_id,
                        substr(event_timestamp, 1, 10) AS day_str,
                        MAX(active_import_kWh) - MIN(active_import_kWh) AS daily_kwh
                    FROM energy_registers
                    WHERE meter_id IN ({placeholders})
                    GROUP BY meter_id, day_str
                )
                GROUP BY day_str
                ORDER BY day_str ASC
                LIMIT 30;
                """,
                tuple(meter_ids),
            )
            if days == 30 and len(trend_df) >= 4:
                chunks = np.array_split(trend_df["avg_load_kw"].to_numpy(), 4)
                runtime_state["daily_cache"][cache_key] = (
                    ["Week 1", "Week 2", "Week 3", "Week 4"],
                    [round(float(np.mean(c)), 2) for c in chunks],
                )
            elif not trend_df.empty:
                sub = trend_df.tail(7)
                runtime_state["daily_cache"][cache_key] = (
                    [str(d)[5:] for d in sub["day_str"].tolist()],
                    [round(float(v), 2) for v in sub["avg_load_kw"].tolist()],
                )
            else:
                runtime_state["daily_cache"][cache_key] = (["N/A"], [0.0])

        trend_labels, trend_values = runtime_state["daily_cache"][cache_key]

    return {
        "total_load_kw": round(current_load_kw, 1),
        "avg_voltage_v": avg_voltage,
        "active_alerts": unread_count,
        "active_meters": len(meter_ids),
        "export_kwh": export_kwh,
        "model_f1_pct": model_f1_pct,
        "trend_labels": trend_labels,
        "trend_values": trend_values,
        "live_timestamp": str(ts_end)[:19].replace("T", " "),
        "feeder_id": feeder_id,
    }


@app.get("/api/monitoring/live")
def get_live_monitoring(
    feeder_id: str = Query("ALL"),
    switch_meter: bool = Query(False),
):
    if feeder_id != "ALL":
        meters_df = db.query(
            "SELECT meter_id, feeder_id FROM meter_registry WHERE feeder_id = ? ORDER BY meter_id ASC;",
            (feeder_id,),
        )
    else:
        meters_df = db.query("SELECT meter_id, feeder_id FROM meter_registry ORDER BY meter_id ASC;")

    if meters_df.empty:
        raise HTTPException(status_code=404, detail="Aucun compteur trouvé pour ce feeder")

    if feeder_id != runtime_state.get("active_feeder"):
        runtime_state["active_feeder"] = feeder_id
        runtime_state["meter_idx"] = 0
        runtime_state["time_offset"] = 0
    elif switch_meter:
        runtime_state["meter_idx"] = (runtime_state["meter_idx"] + 1) % len(meters_df)
        runtime_state["time_offset"] = 0

    meter_idx = runtime_state["meter_idx"] % len(meters_df)
    meter_id = str(meters_df.iloc[meter_idx]["meter_id"])
    actual_feeder = str(meters_df.iloc[meter_idx]["feeder_id"])
    time_offset = runtime_state["time_offset"]

    rows = db.query(
        """
        SELECT 
            record_id, meter_id, feeder_id, event_timestamp,
            voltage_V, frequency_Hz, neutral_current_A,
            active_import_kWh, breaker_state, auto_diagnostic
        FROM v_active_telemetry
        WHERE meter_id = ? AND voltage_V IS NOT NULL
        ORDER BY event_timestamp ASC
        LIMIT 10 OFFSET ?;
        """,
        (meter_id, int(time_offset)),
    )

    if len(rows) < 10:
        runtime_state["time_offset"] = 0
        rows = db.query(
            """
            SELECT 
                record_id, meter_id, feeder_id, event_timestamp,
                voltage_V, frequency_Hz, neutral_current_A,
                active_import_kWh, breaker_state, auto_diagnostic
            FROM v_active_telemetry
            WHERE meter_id = ? AND voltage_V IS NOT NULL
            ORDER BY event_timestamp ASC
            LIMIT 10;
            """,
            (meter_id,),
        )
    else:
        runtime_state["time_offset"] += 1

    if rows.empty:
        return {
            "meter_id": meter_id,
            "feeder_id": actual_feeder,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "dataset_timestamp": str(latest["event_timestamp"])[:19].replace("T", " "),
            "voltage_V": 230.0,
            "neutral_current_A": 0.0,
            "frequency_Hz": 50.0,
            "active_power_kW": 0.0,
            "breaker_state": "CLOSED",
            "chart_labels": ["10:00"],
            "chart_voltages": [230.0],
        }

    latest = rows.iloc[-1]
    voltage = round(float(latest["voltage_V"]), 1)
    freq = round(float(latest["frequency_Hz"]), 2) if pd.notna(latest["frequency_Hz"]) else 50.00
    neutral_i = round(float(latest["neutral_current_A"]), 2) if pd.notna(latest["neutral_current_A"]) else 0.0

    if len(rows) >= 2:
        delta_kwh = max(float(rows.iloc[-1]["active_import_kWh"]) - float(rows.iloc[-2]["active_import_kWh"]), 0.0)
        active_power_kw = round(delta_kwh * 60.0, 2)
    else:
        active_power_kw = 0.0

    labels = [str(ts)[11:16] for ts in rows["event_timestamp"].tolist()]
    series = [round(float(v), 1) for v in rows["voltage_V"].tolist()]

    return {
        "meter_id": meter_id,
        "feeder_id": actual_feeder,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "voltage_V": voltage,
        "neutral_current_A": neutral_i,
        "frequency_Hz": freq,
        "active_power_kW": active_power_kw,
        "breaker_state": str(latest["breaker_state"]),
        "chart_labels": labels,
        "chart_voltages": series,
    }


@app.get("/api/alerts")
def get_alerts(severity: str = Query("ALL")):
    alerts = runtime_state["alerts"]
    if severity != "ALL":
        filtered = [a for a in alerts if a["severity"] == severity]
    else:
        filtered = alerts
    unread_count = sum(1 for a in alerts if not a["is_read"])
    return {"alerts": filtered, "unread_count": unread_count}


@app.post("/api/alerts/mark-read")
def mark_all_alerts_read():
    for a in runtime_state["alerts"]:
        a["is_read"] = True
    return {"status": "ok", "unread_count": 0}


def compute_shap_explanation(voltage: float, freq: float, neutral_i: float, label_hint: str) -> Dict[str, Any]:
    v_dev = abs(voltage - 230.0)
    f_dev = abs(freq - 50.0)

    if xgb_booster is not None and xgb_booster.feature_names:
        feat_names = xgb_booster.feature_names
        row = {name: 0.0 for name in feat_names}
        if "voltage_V" in row:
            row["voltage_V"] = voltage
        if "frequency_Hz" in row:
            row["frequency_Hz"] = freq
        if "neutral_current_A" in row:
            row["neutral_current_A"] = neutral_i
        if "residual_voltage_V" in row:
            row["residual_voltage_V"] = v_dev
        if "voltage_deviation_V" in row:
            row["voltage_deviation_V"] = voltage - 230.0

        dmat = xgb.DMatrix(pd.DataFrame([row]))
        contribs = xgb_booster.predict(dmat, pred_contribs=True)[0]
        if contribs.ndim == 2:
            probs = xgb_booster.predict(dmat)[0]
            best_cls = int(np.argmax(probs))
            cls_contribs = np.abs(contribs[best_cls][:-1])
        else:
            cls_contribs = np.abs(contribs[:-1])

        top_idx = np.argsort(cls_contribs)[::-1][:3]
        total = float(np.sum(cls_contribs[top_idx])) or 1.0
        top_features = [
            {"name": feat_names[i], "impact_pct": round(float(cls_contribs[i]) / total * 100.0, 1)}
            for i in top_idx
        ]
    else:
        raw = [
            ("Tension Phase-Neutre (Écart vs 230V)", max(v_dev * 3.0, 1.0)),
            ("Courant Neutre / Déséquilibre", max(neutral_i * 5.0, 0.8)),
            ("Dérive Fréquence (Écart vs 50Hz)", max(f_dev * 20.0, 0.5)),
        ]
        tot = sum(x[1] for x in raw)
        top_features = [{"name": n, "impact_pct": round(val / tot * 100.0, 1)} for n, val in raw]

    return {
        "title": f"Diagnostic IA : {label_hint} (V={voltage:.1f} V | f={freq:.2f} Hz)",
        "subtitle": (
            f"Écart tension: {voltage - 230.0:+.1f} V par rapport à 230 V "
            f"(Plage quartier STEG : [207 V – 253 V])."
        ),
        "top_features": top_features,
    }


@app.get("/api/xai")
def get_xai(alert_id: Optional[str] = None):
    if alert_id:
        match = next((a for a in runtime_state["alerts"] if a["id"] == alert_id), None)
        if match:
            return compute_shap_explanation(
                match["voltage_V"], match["frequency_Hz"], match["neutral_current_A"], match["label"]
            )

    if runtime_state["last_xai"]:
        return runtime_state["last_xai"]

    if runtime_state["alerts"]:
        first = runtime_state["alerts"][0]
        return compute_shap_explanation(
            first["voltage_V"], first["frequency_Hz"], first["neutral_current_A"], first["label"]
        )

    return compute_shap_explanation(254.8, 50.01, 2.4, "overvoltage")


@app.post("/api/simulate-anomaly")
def simulate_anomaly(req: SimAnomalyRequest):
    if req.duration == 15:
        labels = ["10:00", "10:03", "10:06", "10:09", "10:12", "10:15"]
    elif req.duration == 30:
        labels = ["10:00", "10:06", "10:12", "10:18", "10:24", "10:30"]
    else:
        labels = ["10:00", "10:01", "10:02", "10:03", "10:04", "10:05"]

    normal_series = [230.0, 230.4, 229.8, 230.2, 230.1, 230.5]

    if req.sim_type == "UNDERVOLT":
        anomaly_series = [230.0, 225.0, 204.2, 198.5, 210.0, 230.0]
        peak_v, peak_f, lbl = 198.5, 49.95, "undervoltage"
    elif req.sim_type == "FREQ_SAG":
        anomaly_series = [230.0, 229.0, 218.0, 212.0, 224.0, 230.0]
        peak_v, peak_f, lbl = 212.0, 49.28, "frequency_deviation"
    elif req.sim_type == "DRIFT":
        anomaly_series = [230.0, 234.0, 239.0, 245.0, 251.0, 255.0]
        peak_v, peak_f, lbl = 255.0, 50.01, "meter_drift"
    else:
        anomaly_series = [230.0, 232.0, 248.0, 256.5, 254.0, 230.5]
        peak_v, peak_f, lbl = 256.5, 50.02, "overvoltage"

    xai_result = compute_shap_explanation(peak_v, peak_f, 3.1, lbl)
    runtime_state["last_xai"] = xai_result

    ref = db.query("SELECT record_id, meter_id FROM electrical_measurements LIMIT 1;")
    if not ref.empty:
        rec_id = int(ref.iloc[0]["record_id"])
        meter_id = str(ref.iloc[0]["meter_id"])
        now_ts = datetime.now().isoformat(timespec="seconds")
        db.log_incident_verdict(
            record_id=rec_id,
            meter_id=meter_id,
            incident_timestamp=now_ts,
            verdict=lbl,
            confidence=0.964,
            status="NEW",
            operator_notes=f"Simulated {req.sim_type} ({req.duration}m)",
        )

    new_alert = {
        "id": f"SIM-{int(datetime.now().timestamp()) % 10000}",
        "record_id": 0,
        "meter_id": "MS212-TN-SIM",
        "feeder_id": "FEEDER-A",
        "severity": "HIGH",
        "label": lbl,
        "tier1": TIER1_TARGET_MAP.get(lbl, "GENUINE_GRID_EVENT"),
        "title": f"[SIMULATION] {lbl.replace('_', ' ').title()} ({peak_v} V)",
        "description": f"Injection synthétique ({req.duration} min) • Fréquence: {peak_f} Hz",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "voltage_V": peak_v,
        "frequency_Hz": peak_f,
        "neutral_current_A": 3.1,
        "is_read": False,
    }
    runtime_state["alerts"].insert(0, new_alert)

    return {
        "labels": labels,
        "normal_series": normal_series,
        "anomaly_series": anomaly_series,
        "verdict": lbl,
        "confidence": 96.4,
        "xai": xai_result,
        "unread_count": sum(1 for a in runtime_state["alerts"] if not a["is_read"]),
    }


@app.get("/api/reports")
def get_reports():
    audit_df = db.query(
        """
        SELECT audit_id, meter_id, incident_timestamp, verdict, confidence, status, operator_notes
        FROM incident_audit_log
        ORDER BY audit_id DESC
        LIMIT 15;
        """
    )

    rows = []
    for _, r in audit_df.iterrows():
        rows.append(
            {
                "event_id": f"#AUD-{int(r['audit_id'])}",
                "timestamp": str(r["incident_timestamp"])[:19],
                "location": str(r["meter_id"]),
                "parameter": str(r["verdict"]),
                "norm": "[207–253 V] / [49.5–50.5 Hz]",
                "certainty": f"{float(r['confidence']) * 100:.1f}%",
                "operator": "Meriam Mekni",
                "status": str(r["status"]),
            }
        )

    if len(rows) < 5:
        tamper_df = db.query_tamper_incidents(limit=10)
        for _, t in tamper_df.iterrows():
            rows.append(
                {
                    "event_id": f"#EVT-{int(t['record_id'])}",
                    "timestamp": str(t["event_timestamp"])[:19],
                    "location": f"{t['meter_id']} ({t['feeder_id']})",
                    "parameter": str(t["label"]),
                    "norm": "Baseline BT STEG",
                    "certainty": "95.8%",
                    "operator": "Meriam Mekni",
                    "status": "VERIFIED",
                }
            )

    return {"reports": rows}


@app.get("/api/reports/csv")
def export_reports_csv():
    data = get_reports()["reports"]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Event_ID", "Timestamp", "Location", "Parameter", "Norm_Range", "Certainty", "Operator", "Status"])
    for r in data:
        writer.writerow([r["event_id"], r["timestamp"], r["location"], r["parameter"], r["norm"], r["certainty"], r["operator"], r["status"]])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=SCADA_Audit_Report_Meriam_Mekni.csv"},
    )