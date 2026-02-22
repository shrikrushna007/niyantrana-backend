from datetime import date, timedelta
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import Body, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Niyantrana Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cardio_model = joblib.load("models/cardio_xgb.pkl")
liver_model = joblib.load("models/liver_xgb.pkl")
mental_model = joblib.load("models/mental_xgb.pkl")
metabolic_model = joblib.load("models/metabolic_xgb.pkl")

FEATURE_ORDER = list(cardio_model.feature_names_in_)
if list(liver_model.feature_names_in_) != FEATURE_ORDER:
    raise ValueError("liver model feature order does not match cardio model")
if list(mental_model.feature_names_in_) != FEATURE_ORDER:
    raise ValueError("mental model feature order does not match cardio model")
if list(metabolic_model.feature_names_in_) != FEATURE_ORDER:
    raise ValueError("metabolic model feature order does not match cardio model")

RISK_MIDPOINT = {
    "low": 0.20,
    "moderate": 0.45,
    "high": 0.70,
    "critical": 0.90,
}

DEFAULT_FEATURES = {
    "steps_4w_avg": 6200.0,
    "steps_12w_trend": -0.03,
    "activity_consistency": 0.62,
    "sedentary_4w_avg": 470.0,
    "sedentary_12w_trend": 0.04,
    "activity_drop_flag": 1.0,
    "sleep_4w_avg": 5.8,
    "sleep_12w_avg": 5.6,
    "sleep_variability_4w": 1.5,
    "late_screen_sleep_interaction": 0.65,
    "resting_hr_4w_avg": 68.0,
    "resting_hr_12w_trend": 0.03,
    "hr_day_night_gap": 9.0,
    "stress_hr_interaction": 0.55,
    "waist_12w_avg": 94.0,
    "weight_12w_trend": 0.12,
    "waist_weight_ratio": 1.23,
    "central_obesity_flag": 1.0,
    "tg_12w_trend": 0.10,
    "tg_hdl_ratio": 2.60,
    "glucose_4w_avg": 108.0,
    "sleep_glucose_interaction": 0.44,
    "ggt_12w_avg": 46.0,
    "ggt_12w_trend": 0.10,
    "ast_alt_ratio": 0.72,
    "alcohol_ggt_interaction": 0.60,
    "age": 37.0,
    "gender_male": 1.0,
    "bmi": 28.4,
    "smoker_flag": 0.0,
    "fh_diabetes": 1.0,
    "fh_cardiac": 1.0,
}


class PatientInput(BaseModel):
    steps_4w_avg: float
    steps_12w_trend: float
    activity_consistency: float
    sedentary_4w_avg: float
    sedentary_12w_trend: float
    activity_drop_flag: float
    sleep_4w_avg: float
    sleep_12w_avg: float
    sleep_variability_4w: float
    late_screen_sleep_interaction: float
    resting_hr_4w_avg: float
    resting_hr_12w_trend: float
    hr_day_night_gap: float
    stress_hr_interaction: float
    waist_12w_avg: float
    weight_12w_trend: float
    waist_weight_ratio: float
    central_obesity_flag: float
    tg_12w_trend: float
    tg_hdl_ratio: float
    glucose_4w_avg: float
    sleep_glucose_interaction: float
    ggt_12w_avg: float
    ggt_12w_trend: float
    ast_alt_ratio: float
    alcohol_ggt_interaction: float
    age: float
    gender_male: float
    bmi: float
    smoker_flag: float
    fh_diabetes: float
    fh_cardiac: float


class OptionalPatientInput(BaseModel):
    steps_4w_avg: Optional[float] = None
    steps_12w_trend: Optional[float] = None
    activity_consistency: Optional[float] = None
    sedentary_4w_avg: Optional[float] = None
    sedentary_12w_trend: Optional[float] = None
    activity_drop_flag: Optional[float] = None
    sleep_4w_avg: Optional[float] = None
    sleep_12w_avg: Optional[float] = None
    sleep_variability_4w: Optional[float] = None
    late_screen_sleep_interaction: Optional[float] = None
    resting_hr_4w_avg: Optional[float] = None
    resting_hr_12w_trend: Optional[float] = None
    hr_day_night_gap: Optional[float] = None
    stress_hr_interaction: Optional[float] = None
    waist_12w_avg: Optional[float] = None
    weight_12w_trend: Optional[float] = None
    waist_weight_ratio: Optional[float] = None
    central_obesity_flag: Optional[float] = None
    tg_12w_trend: Optional[float] = None
    tg_hdl_ratio: Optional[float] = None
    glucose_4w_avg: Optional[float] = None
    sleep_glucose_interaction: Optional[float] = None
    ggt_12w_avg: Optional[float] = None
    ggt_12w_trend: Optional[float] = None
    ast_alt_ratio: Optional[float] = None
    alcohol_ggt_interaction: Optional[float] = None
    age: Optional[float] = None
    gender_male: Optional[float] = None
    bmi: Optional[float] = None
    smoker_flag: Optional[float] = None
    fh_diabetes: Optional[float] = None
    fh_cardiac: Optional[float] = None


class RiskSummaryRequest(OptionalPatientInput):
    risk_type: str = "metabolic"


class WhatIfRequest(OptionalPatientInput):
    risk_type: str = "metabolic"
    action: str = "increase_steps"
    current_band: Optional[str] = None
    change: Optional[str] = None


def _dump_model(model: BaseModel) -> Dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


def _merge_features(optional_input: Optional[OptionalPatientInput]) -> Dict[str, float]:
    features = dict(DEFAULT_FEATURES)
    if optional_input is None:
        return features

    incoming = _dump_model(optional_input)
    for key, value in incoming.items():
        if key in features and value is not None:
            features[key] = float(value)
    return features


def _to_feature_vector(features: Dict[str, float]) -> np.ndarray:
    return np.array([[features[name] for name in FEATURE_ORDER]], dtype=float)


def _risk_band(score: float) -> str:
    if score < 0.30:
        return "low"
    if score < 0.60:
        return "moderate"
    if score < 0.80:
        return "high"
    return "critical"


def _risk_confidence(score: float) -> str:
    boundaries = np.array([0.30, 0.60, 0.80])
    distance = float(np.min(np.abs(boundaries - score)))
    if distance >= 0.12:
        return "high"
    if distance >= 0.06:
        return "medium"
    return "low"


def _risk_trend(features: Dict[str, float]) -> str:
    trend_signal = (
        -0.8 * features["steps_12w_trend"]
        + 0.7 * features["sedentary_12w_trend"]
        + 0.6 * features["resting_hr_12w_trend"]
        + 0.6 * features["ggt_12w_trend"]
        + 0.8 * features["tg_12w_trend"]
        + 0.5 * features["weight_12w_trend"]
    )
    if trend_signal > 0.03:
        return "increasing"
    if trend_signal < -0.03:
        return "decreasing"
    return "stable"


def _predict_scores(features: Dict[str, float]) -> Dict[str, float]:
    vec = _to_feature_vector(features)
    def _score(model) -> float:
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(vec)[0][1])
        raw = float(model.predict(vec)[0])
        return float(np.clip(raw, 0.0, 1.0))

    return {
        "cardio": _score(cardio_model),
        "liver": _score(liver_model),
        "mental": _score(mental_model),
        "metabolic": _score(metabolic_model),
    }


def _risk_payload(score: float, features: Dict[str, float]) -> Dict[str, object]:
    return {
        "score": round(float(score), 4),
        "band": _risk_band(score),
        "confidence": _risk_confidence(score),
        "trend": _risk_trend(features),
    }


def _summary_message(risk_type: str, band: str) -> str:
    if band in ("high", "critical"):
        return f"Your {risk_type} risk is {band.upper()}. Early intervention is advised."
    if band == "moderate":
        return f"Your {risk_type} risk is MODERATE. Preventive actions can reduce future risk."
    return f"Your {risk_type} risk is LOW. Keep maintaining healthy habits."


def _apply_action(features: Dict[str, float], action: str) -> Dict[str, float]:
    updated = dict(features)
    if action == "increase_steps":
        updated["steps_4w_avg"] += 2000.0
        updated["steps_12w_trend"] += 0.08
        updated["sedentary_4w_avg"] -= 40.0
        updated["activity_drop_flag"] = 0.0
    elif action == "improve_sleep":
        updated["sleep_4w_avg"] += 0.8
        updated["sleep_12w_avg"] += 0.6
        updated["sleep_variability_4w"] -= 0.5
        updated["late_screen_sleep_interaction"] -= 0.2
    elif action == "reduce_waist":
        updated["waist_12w_avg"] -= 4.0
        updated["waist_weight_ratio"] -= 0.05
        updated["central_obesity_flag"] = 0.0 if updated["waist_12w_avg"] < 90 else 1.0
    elif action == "increase_sedentary":
        updated["sedentary_4w_avg"] += 60.0
        updated["sedentary_12w_trend"] += 0.10
        updated["steps_4w_avg"] -= 1500.0
    elif action == "reduce_sugar":
        updated["glucose_4w_avg"] -= 12.0
        updated["tg_hdl_ratio"] -= 0.20
    elif action in ("reduce_stress", "manage_stress"):
        updated["stress_hr_interaction"] -= 0.25
        updated["resting_hr_4w_avg"] -= 3.0
        updated["resting_hr_12w_trend"] -= 0.04
    elif action == "reduce_alcohol":
        updated["ggt_12w_avg"] -= 8.0
        updated["ggt_12w_trend"] -= 0.05
        updated["alcohol_ggt_interaction"] -= 0.30
    elif action == "improve_diet":
        updated["bmi"] -= 0.8
        updated["tg_hdl_ratio"] -= 0.25
        updated["glucose_4w_avg"] -= 6.0

    for key, value in updated.items():
        updated[key] = max(0.0, float(value))
    return updated


def _series_from_values(start: date, values: List[float]) -> List[Dict[str, object]]:
    return [
        {"date": (start + timedelta(days=idx)).isoformat(), "value": val}
        for idx, val in enumerate(values)
    ]


WATCH_STEPS = _series_from_values(
    date(2025, 12, 11),
    [
        4200, 4400, 4600, 4800, 5000, 5200, 5400,
        5600, 5800, 6000, 6200, 6400, 6600, 6800,
        7000, 7200, 7400, 7600, 7800, 8000, 8200,
        8400, 8600, 8800, 9000, 9200, 9400, 9600,
    ],
)
WATCH_HEART_RATE = _series_from_values(
    date(2025, 12, 11),
    [
        72, 71, 71, 70, 70, 69, 69,
        68, 68, 67, 67, 66, 66, 65,
        65, 64, 64, 63, 63, 62, 62,
        61, 61, 60, 60, 59, 59, 58,
    ],
)
WATCH_NIGHT_HR = _series_from_values(
    date(2025, 12, 11),
    [
        64, 63, 63, 62, 62, 61, 61,
        60, 60, 59, 59, 58, 58, 57,
        57, 56, 56, 55, 55, 54, 54,
        53, 53, 52, 52, 51, 51, 50,
    ],
)
WATCH_SLEEP = _series_from_values(
    date(2025, 12, 11),
    [
        4.8, 4.9, 4.9, 5.0, 5.0, 5.1, 5.1,
        5.2, 5.2, 5.3, 5.3, 5.4, 5.4, 5.5,
        5.5, 5.6, 5.6, 5.6, 5.5, 5.5, 5.5,
        5.8, 5.8, 5.8, 5.8, 5.9, 5.9, 6.0,
    ],
)
WATCH_SEDENTARY = _series_from_values(
    date(2025, 12, 11),
    [
        520, 515, 510, 505, 500, 495, 490,
        485, 480, 475, 470, 465, 460, 455,
        450, 445, 440, 435, 430, 425, 420,
        415, 410, 405, 400, 395, 390, 385,
    ],
)

LAB_METABOLIC = [
    {"date": "2025-08-01", "glucose": 79, "triglycerides": 100, "hdl": 50},
    {"date": "2025-09-01", "glucose": 78, "triglycerides": 102, "hdl": 51},
    {"date": "2025-10-01", "glucose": 77, "triglycerides": 98, "hdl": 49},
    {"date": "2025-11-01", "glucose": 76, "triglycerides": 104, "hdl": 52},
    {"date": "2025-12-01", "glucose": 75, "triglycerides": 96, "hdl": 48},
]
LAB_LIVER = [
    {"date": "2025-08-01", "ast": 26, "alt": 36, "ggt": 44},
    {"date": "2025-09-01", "ast": 25, "alt": 39, "ggt": 42},
    {"date": "2025-10-01", "ast": 24, "alt": 35, "ggt": 40},
    {"date": "2025-11-01", "ast": 23, "alt": 37, "ggt": 38},
    {"date": "2025-12-01", "ast": 22, "alt": 36, "ggt": 36},
]
LAB_ANTHROPOMETRY = [
    {"date": "2025-08-01", "weight": 74.0, "waist_cm": 94.0},
    {"date": "2025-09-01", "weight": 75.0, "waist_cm": 92.0},
    {"date": "2025-10-01", "weight": 72.0, "waist_cm": 85.0},
    {"date": "2025-11-01", "weight": 73.5, "waist_cm": 90.0},
    {"date": "2025-12-01", "weight": 72.0, "waist_cm": 87.0},
]


@app.get("/")
def root():
    return {"status": "ok", "service": "niyantrana-backend"}


@app.post("/predict")
def predict(data: PatientInput):
    features = _dump_model(data)
    scores = _predict_scores(features)
    return {
        "cardio_risk": scores["cardio"],
        "liver_risk": scores["liver"],
        "mental_risk": scores["mental"],
        "metabolic_risk": scores["metabolic"],
    }


@app.post("/risk-summary")
def risk_summary(req: Optional[RiskSummaryRequest] = Body(default=None)):
    req_obj = req or RiskSummaryRequest()
    features = _merge_features(req_obj)
    scores = _predict_scores(features)
    risk_type = req_obj.risk_type if req_obj.risk_type in scores else "metabolic"
    payload = _risk_payload(scores[risk_type], features)
    payload["type"] = risk_type

    return {
        "risk": payload,
        "message": _summary_message(risk_type, payload["band"]),
    }


@app.post("/multi-risk-summary")
def multi_risk_summary(req: Optional[OptionalPatientInput] = Body(default=None)):
    features = _merge_features(req)
    scores = _predict_scores(features)

    risks = {risk_type: _risk_payload(score, features) for risk_type, score in scores.items()}
    bands = [item["band"] for item in risks.values()]
    if "critical" in bands or "high" in bands:
        message = "Multiple health risks detected. Lifestyle and clinical interventions are recommended."
    elif "moderate" in bands:
        message = "Moderate health risks detected. Preventive actions can significantly reduce future risk."
    else:
        message = "All health indicators are within healthy ranges. Maintain your current lifestyle."

    return {"user_id": "demo_user", "risks": risks, "summary_message": message}


@app.post("/what-if")
def what_if(req: WhatIfRequest):
    features = _merge_features(req)
    scores_before = _predict_scores(features)
    risk_type = req.risk_type if req.risk_type in scores_before else "metabolic"
    band_before = req.current_band or _risk_band(scores_before[risk_type])

    after_features = _apply_action(features, req.action)
    score_after = _predict_scores(after_features)[risk_type]
    band_after = _risk_band(score_after)

    if RISK_MIDPOINT.get(band_after, 0) < RISK_MIDPOINT.get(band_before, 0):
        impact = "positive"
    elif RISK_MIDPOINT.get(band_after, 0) > RISK_MIDPOINT.get(band_before, 0):
        impact = "negative"
    else:
        impact = "neutral"

    return {
        "before": band_before,
        "after": band_after,
        "impact": impact,
        "message": f"Applying '{req.action}' changes {risk_type} risk from {band_before.upper()} to {band_after.upper()}.",
    }


@app.post("/risk-with-what-if")
def risk_with_what_if(req: WhatIfRequest):
    features = _merge_features(req)
    scores_before = _predict_scores(features)
    risk_type = req.risk_type if req.risk_type in scores_before else "metabolic"
    score_before = scores_before[risk_type]
    before = _risk_payload(score_before, features)
    if req.current_band:
        before["band"] = req.current_band
        before["score"] = RISK_MIDPOINT.get(req.current_band, float(before["score"]))

    after_features = _apply_action(features, req.action)
    score_after = _predict_scores(after_features)[risk_type]
    after_band = _risk_band(score_after)
    after_score = round(float(score_after), 4)

    if RISK_MIDPOINT.get(after_band, 0) < RISK_MIDPOINT.get(before["band"], 0):
        impact = "positive"
    elif RISK_MIDPOINT.get(after_band, 0) > RISK_MIDPOINT.get(before["band"], 0):
        impact = "negative"
    else:
        impact = "neutral"

    return {
        "current_risk": before,
        "what_if": {"after": after_band, "new_score": after_score, "impact": impact},
        "summary_message": (
            f"Your current {risk_type} risk is {before['band'].upper()}. "
            f"Action '{req.action}' shifts it toward {after_band.upper()} ({impact})."
        ),
    }


@app.get("/risk-what-if-options")
def risk_what_if_options(risk_type: str = Query(default="metabolic")):
    actions = {
        "metabolic": [
            {"action": "reduce_waist", "label": "Reduce waist circumference", "unit": "cm", "min_change": -2, "max_change": -10},
            {"action": "increase_steps", "label": "Increase daily steps", "unit": "steps", "min_change": 1000, "max_change": 5000},
            {"action": "reduce_sugar", "label": "Reduce sugar intake", "unit": "%", "min_change": 10, "max_change": 40},
        ],
        "cardio": [
            {"action": "increase_steps", "label": "Increase daily steps", "unit": "steps", "min_change": 1000, "max_change": 5000},
            {"action": "manage_stress", "label": "Manage stress", "unit": "score", "min_change": -5, "max_change": -25},
        ],
        "liver": [
            {"action": "reduce_alcohol", "label": "Reduce alcohol exposure", "unit": "%", "min_change": 10, "max_change": 60},
            {"action": "improve_diet", "label": "Improve diet quality", "unit": "score", "min_change": 10, "max_change": 40},
        ],
        "mental": [
            {"action": "improve_sleep", "label": "Improve sleep duration", "unit": "hours", "min_change": 0.5, "max_change": 2.0},
            {"action": "reduce_stress", "label": "Reduce stress load", "unit": "score", "min_change": -5, "max_change": -20},
        ],
    }
    selected = actions.get(risk_type, actions["metabolic"])
    return {"risk_type": risk_type, "actions": selected}


@app.get("/watch/steps")
def watch_steps():
    return {"device": "Samsung Galaxy Fit 3", "metric": "steps", "unit": "count", "data": WATCH_STEPS}


@app.get("/watch/heart-rate")
def watch_heart_rate():
    return {"device": "Samsung Galaxy Fit 3", "metric": "resting_heart_rate", "unit": "bpm", "data": WATCH_HEART_RATE}


@app.get("/watch/night-heart-rate")
def watch_night_hr():
    return {"device": "Samsung Galaxy Fit 3", "metric": "night_heart_rate", "unit": "bpm", "data": WATCH_NIGHT_HR}


@app.get("/watch/sleep")
def watch_sleep():
    return {"device": "Samsung Galaxy Fit 3", "metric": "sleep_duration", "unit": "hours", "data": WATCH_SLEEP}


@app.get("/watch/activity-summary")
def watch_activity_summary():
    return {"device": "Samsung Galaxy Fit 3", "metric": "sedentary_minutes", "unit": "minutes", "data": WATCH_SEDENTARY}


@app.get("/watch/device")
def watch_device():
    return {
        "device_id": "SGF3-98231",
        "manufacturer": "Samsung",
        "model": "Galaxy Fit 3",
        "firmware_version": "1.0.7",
        "user_id": "demo_user_001",
        "last_sync": "2026-01-11T09:15:00Z",
    }


@app.get("/lab/metabolic-panel")
def lab_metabolic_panel():
    return {"lab": "Demo Diagnostics", "panel": "metabolic", "unit": "mg/dL", "data": LAB_METABOLIC}


@app.get("/lab/liver-panel")
def lab_liver_panel():
    return {"lab": "Demo Diagnostics", "panel": "liver", "unit": "U/L", "data": LAB_LIVER}


@app.get("/lab/anthropometry")
def lab_anthropometry():
    return {"data": LAB_ANTHROPOMETRY}
