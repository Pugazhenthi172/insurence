import os
import csv
import json
import uuid
import datetime

import io
import base64
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import hashlib
from flask import Flask, render_template, request, jsonify, send_file, abort, redirect, url_for, session
from werkzeug.utils import secure_filename
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

MODEL_PATH        = "model/model.pkl"
ENCODERS_PATH     = "model/encoders.pkl"
FEATURES_PATH     = "model/feature_columns.json"
IMAGE_MODEL_PATH  = "model/image_model.pkl"
LOG_PATH          = "data/predictions_log.csv"

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "fraudguard-secret-key-2024!")

USERS_PATH = "data/users.json"

def load_users():
    if not os.path.exists(USERS_PATH):
        return {}
    with open(USERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_users(users):
    os.makedirs("data", exist_ok=True)
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

model    = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODERS_PATH)

# Image damage model (optional – only loaded if file exists)
img_bundle = joblib.load(IMAGE_MODEL_PATH) if os.path.exists(IMAGE_MODEL_PATH) else None
img_clf    = img_bundle["model"]  if img_bundle else None
img_scaler = img_bundle["scaler"] if img_bundle else None

with open(FEATURES_PATH, "r", encoding="utf-8") as fcols:
    FEATURE_COLS = json.load(fcols)

TARGET_COL = "fraud_reported"

def safe_encode(col, value):
    le = encoders.get(col)
    if le is None:
        return value
    value = str(value)
    if value in le.classes_:
        return int(le.transform([value])[0])
    return 0

def build_reason(payload):
    reasons = []
    claim_amount = float(payload.get("claim_amount", 0) or 0)
    police_report = str(payload.get("police_report_available", "No") or "No")
    vehicle_age = int(float(payload.get("vehicle_age", 0) or 0))
    policy_duration = int(float(payload.get("policy_duration_months", 0) or 0))
    severity = str(payload.get("incident_severity", "") or "")

    if claim_amount >= 80000:
        reasons.append("High claim amount")
    if police_report.lower() in ["no", "n", "false", "0"]:
        reasons.append("No police report available")
    if vehicle_age >= 15:
        reasons.append("Old vehicle age")
    if policy_duration <= 6:
        reasons.append("Very short policy duration")
    if "total" in severity.lower():
        reasons.append("Incident severity is Total Loss")

    if not reasons:
        reasons.append("No major risk signals detected")
    return reasons

def risk_level_from_score(score: int):
    if score <= 30:
        return "LOW"
    elif score <= 60:
        return "MEDIUM"
    return "HIGH"

def recommendation_from_risk(risk_level: str) -> str:
    if risk_level == "LOW":
        return "Auto Approved"
    elif risk_level == "MEDIUM":
        return "Manual Verification Required"
    return "Auto Rejected"

def ensure_log():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "policy_id","claim_id","licence_id","timestamp","decision","fraud_label","fraud_probability_percent",
                "risk_score","risk_level","claim_amount","vehicle_age","policy_duration_months",
                "police_report_available","incident_severity","policy_state","reasons","police_report_pdf"
            ])

def append_log(row: dict):
    ensure_log()
    row_out = row.copy()
    row_out["reasons"] = " | ".join(row_out.get("reasons", []))
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "policy_id","claim_id","licence_id","timestamp","decision","fraud_label","fraud_probability_percent",
            "risk_score","risk_level","claim_amount","vehicle_age","policy_duration_months",
            "police_report_available","incident_severity","policy_state","reasons","police_report_pdf"
        ], extrasaction="ignore", restval="")

        w.writerow(row_out)

LOG_COLS = [
    "policy_id","claim_id","licence_id","timestamp","decision","fraud_label",
    "fraud_probability_percent","risk_score","risk_level","claim_amount","vehicle_age",
    "policy_duration_months","police_report_available","incident_severity",
    "policy_state","reasons","police_report_pdf"
]

def read_log_df():
    ensure_log()
    try:
        df = pd.read_csv(LOG_PATH, on_bad_lines='skip', encoding='utf-8')
        # Ensure all expected columns are present
        for col in LOG_COLS:
            if col not in df.columns:
                df[col] = ""
        return df[LOG_COLS]
    except Exception:
        return pd.DataFrame(columns=LOG_COLS)

def make_pdf(report: dict, out_path: str):
    c = canvas.Canvas(out_path, pagesize=A4)
    _, height = A4
    x = 50
    y = height - 60

    c.setFont("Helvetica-Bold", 18)
    c.drawString(x, y, "Insurance Claim Decision Report")
    y -= 30

    c.setFont("Helvetica", 11)
    display_id = report.get("policy_id", "") or report.get("claim_id", "")
    label_name = "Policy ID" if str(report.get("policy_id", "")).strip() else "Claim ID"
    c.drawString(x, y, f"{label_name}: {display_id}")
    y -= 16
    c.drawString(x, y, f"Generated: {report.get('timestamp', '')}")
    y -= 24

    c.setFont("Helvetica-Bold", 13)
    c.drawString(x, y, "Input Details")
    y -= 18
    c.setFont("Helvetica", 11)

    fields = [
        ("Claim Amount", report.get("claim_amount", "")),
        ("Vehicle Age", report.get("vehicle_age", "")),
        ("Policy Duration (months)", report.get("policy_duration_months", "")),
        ("Police Report Available", report.get("police_report_available", "")),
        ("Incident Severity", report.get("incident_severity", "")),
        ("Policy State", report.get("policy_state", "")),
    ]
    for k, v in fields:
        c.drawString(x, y, f"{k}: {v}")
        y -= 16

    y -= 8
    c.setFont("Helvetica-Bold", 13)
    c.drawString(x, y, "Decision")
    y -= 18
    c.setFont("Helvetica", 11)
    c.drawString(x, y, f"Decision: {report.get('decision', '')}")
    y -= 16
    c.drawString(x, y, f"Fraud Probability: {report.get('fraud_probability_percent', '')}%")
    y -= 16
    c.drawString(x, y, f"Risk Score (0-100): {report.get('risk_score', '')} ({report.get('risk_level', '')})")
    y -= 24

    c.setFont("Helvetica-Bold", 13)
    c.drawString(x, y, "Reasons")
    y -= 18
    c.setFont("Helvetica", 11)
    reasons = report.get("reasons", [])
    if isinstance(reasons, str):
        reasons = [r.strip() for r in reasons.split("|") if r.strip()]
    for r in reasons:
        if y < 80:
            c.showPage()
            y = height - 60
            c.setFont("Helvetica", 11)
        c.drawString(x, y, f"- {r}")
        y -= 16

    # Police report attachment note
    pdf_file = report.get("police_report_pdf", "")
    if pdf_file:
        y -= 8
        c.setFont("Helvetica-Bold", 13)
        c.drawString(x, y, "Supporting Documents")
        y -= 18
        c.setFont("Helvetica", 11)
        c.drawString(x, y, f"Police Report PDF: {pdf_file}")
        y -= 16

    c.save()

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/analyze")
def analyze():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/login")
def login():
    return render_template("login.html")

@app.route("/user/register", methods=["POST"])
def user_register():
    data = request.json or {}
    name  = str(data.get("name", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    pw    = str(data.get("password", "")).strip()
    org   = str(data.get("org", "")).strip()
    if not name or not email or not pw:
        return jsonify({"ok": False, "error": "Name, email and password are required."})
    if len(pw) < 6:
        return jsonify({"ok": False, "error": "Password must be at least 6 characters."})
    users = load_users()
    if email in users:
        return jsonify({"ok": False, "error": "An account with this email already exists."})
    users[email] = {
        "name": name, "email": email, "org": org,
        "password": hash_pw(pw),
        "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    save_users(users)
    return jsonify({"ok": True})

@app.route("/user/login", methods=["POST"])
def user_login():
    data  = request.json or {}
    email = str(data.get("email", "")).strip().lower()
    pw    = str(data.get("password", "")).strip()
    users = load_users()
    user  = users.get(email)
    if not user or user["password"] != hash_pw(pw):
        return jsonify({"ok": False, "error": "Invalid email or password."})
    session["user_email"] = email
    session["user_name"]  = user["name"]
    return jsonify({"ok": True, "name": user["name"]})

@app.route("/user/logout")
def user_logout():
    session.pop("user_email", None)
    session.pop("user_name", None)
    return redirect(url_for("home"))


@app.route("/admin/delete/<record_id>", methods=["POST"])
def admin_delete(record_id):
    """Delete a single record from the predictions log by claim_id or policy_id."""
    df = read_log_df()
    # Remove matching rows (match by claim_id or policy_id)
    mask = (df["claim_id"].astype(str) == str(record_id)) | \
           (df["policy_id"].astype(str) == str(record_id))
    df = df[~mask]
    # Write back — preserve all columns in correct order
    for col in LOG_COLS:
        if col not in df.columns:
            df[col] = ""
    df[LOG_COLS].to_csv(LOG_PATH, index=False)
    return redirect(url_for("admin",
                            decision=request.form.get("decision", "all"),
                            sort=request.form.get("sort", "time_desc")))


@app.route("/admin")
def admin():
    df = read_log_df()
    decision = request.args.get("decision", "all").lower()
    sort = request.args.get("sort", "time_desc").lower()

    if decision in ["approve", "approved"]:
        df = df[df["decision"] == "APPROVE"]
    elif decision in ["reject", "rejected"]:
        df = df[df["decision"] == "REJECT"]

    if sort == "risk_desc":
        df = df.sort_values(by="risk_score", ascending=False)
    else:
        df = df.sort_values(by="timestamp", ascending=False)

    records = df.to_dict(orient="records")
    return render_template("admin.html", records=records, decision=decision, sort=sort)

def predict_from_payload(payload: dict):
    x = []
    for col in FEATURE_COLS:
        raw_val = payload.get(col, "")
        if col in encoders:
            x.append(safe_encode(col, raw_val))
        else:
            try:
                x.append(float(raw_val))
            except Exception:
                x.append(0.0)

    X = np.array([x], dtype=float)
    pred = int(model.predict(X)[0])
    y_le = encoders[TARGET_COL]
    label = y_le.inverse_transform([pred])[0]

    proba = 0.0
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0][1])

    fraud_probability_percent = round(proba * 100, 2)
    risk_score = int(round(proba * 100))
    risk_level = risk_level_from_score(risk_score)

    decision = "REJECT" if label == "Y" else "APPROVE"
    reasons = build_reason(payload)
    recommendation = recommendation_from_risk(risk_level)
    return label, decision, fraud_probability_percent, risk_score, risk_level, reasons, recommendation

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.json or {}
    label, decision, fraud_probability_percent, risk_score, risk_level, reasons, recommendation = predict_from_payload(payload)

    claim_id = str(payload.get("claim_id", "")).strip() or uuid.uuid4().hex[:10].upper()
    licence_id = str(payload.get("licence_id", "")).strip()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    append_log({
        "policy_id": "",
        "claim_id": claim_id,
        "licence_id": licence_id,
        "timestamp": timestamp,
        "decision": decision,
        "fraud_label": label,
        "fraud_probability_percent": fraud_probability_percent,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "claim_amount": payload.get("claim_amount", ""),
        "vehicle_age": payload.get("vehicle_age", ""),
        "policy_duration_months": payload.get("policy_duration_months", ""),
        "police_report_available": payload.get("police_report_available", ""),
        "incident_severity": payload.get("incident_severity", ""),
        "policy_state": payload.get("policy_state", ""),
        "reasons": reasons
    })

    return jsonify({
        "claim_id": claim_id,
        "licence_id": licence_id,
        "decision": decision,
        "fraud_label": label,
        "fraud_probability_percent": fraud_probability_percent,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "reasons": reasons,
        "pdf_url": f"/report/{claim_id}"
    })

@app.route("/predict-combined", methods=["POST"])
def predict_combined():
    try:
        # ── 1. Parse claim fields from form-data ─────────────────────────
        payload = {k: request.form.get(k, "") for k in [
            "claim_id", "licence_id", "claim_amount", "vehicle_age",
            "policy_duration_months", "police_report_available",
            "incident_severity", "policy_state"
        ]}

        # ── 2. Tabular prediction ─────────────────────────────────────────
        label, tab_dec, tab_prob, tab_score, tab_level, tab_reasons, _ = predict_from_payload(payload)

        # ── 3. Image prediction (optional) ───────────────────────────────
        img_result = None
        file = request.files.get("image")
        if img_clf and file and file.filename:
            ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
            if ext in {"jpg", "jpeg", "png", "webp", "bmp", "gif"}:
                image_bytes = file.read()
                if image_bytes:
                    feats = extract_image_features(image_bytes)
                    X_img = img_scaler.transform([feats])
                    img_label = str(img_clf.predict(X_img)[0])
                    img_proba = img_clf.predict_proba(X_img)[0]
                    classes   = list(img_clf.classes_)
                    idx       = classes.index(img_label) if img_label in classes else 0
                    img_conf  = round(float(img_proba[idx]) * 100, 1)
                    img_fraud = (img_label == "Fake Damage")

                    f = feats
                    img_analysis = []
                    img_analysis.append("Very high brightness — controlled/studio lighting" if f[0] > 145
                                        else ("Low brightness — consistent with real outdoor damage" if f[0] < 90
                                              else "Moderate brightness — within normal range"))
                    img_analysis.append("Low colour variation — digitally uniform image" if f[1] < 50
                                        else "High colour variation — mixed rust, paint and metal tones")
                    img_analysis.append("High edge density — irregular jagged damage pattern" if f[4] > 14
                                        else "Low edge density — edges appear too clean or smooth")
                    img_analysis.append("High saturation — possibly enhanced or CGI-generated" if f[5] > 0.75
                                        else ("Low saturation — greyscale or washed-out tones" if f[5] < 0.25
                                              else "Normal saturation levels"))
                    img_analysis.append("High brightness variance — natural shadows and depth" if f[6] > 40
                                        else "Low brightness variance — suspiciously uniform lighting")

                    img_result = {
                        "label":      img_label,
                        "verdict":    "REAL DAMAGE" if img_label == "Real Damage" else "FAKE / STAGED DAMAGE",
                        "confidence": img_conf,
                        "is_fraud":   bool(img_fraud),
                        "analysis":   img_analysis,
                        "features": {
                            "mean_brightness": round(float(f[0]), 1),
                            "color_std":       round(float(f[1]), 1),
                            "edge_density":    round(float(f[4]), 2),
                            "mean_saturation": round(float(f[5]), 3),
                            "brightness_std":  round(float(f[6]), 1),
                        }
                    }

        # ── 4. Combine decisions ─────────────────────────────────────────
        combined_reasons = []
        final_decision   = tab_dec

        # Claim-level reasons
        combined_reasons.append("── Claim Detail Signals ──")
        combined_reasons.extend(tab_reasons)

        # Image-level reasons
        if img_result:
            combined_reasons.append("── Image Analysis Signals ──")
            img_tag = "⚠️ Damage appears FAKE or STAGED" if img_result["is_fraud"] else "✅ Damage appears REAL and GENUINE"
            combined_reasons.append(f"{img_tag} (confidence {img_result['confidence']}%)")
            combined_reasons.extend([f"[Image] {a}" for a in img_result["analysis"]])
            # Image fraud overrides a tabular approval
            if img_result["is_fraud"]:
                final_decision = "REJECT"

        # ── 5. Combined probability (60 % tabular / 40 % image) ──────────
        if img_result:
            img_fraud_pct = img_result["confidence"] if img_result["is_fraud"] else (100 - img_result["confidence"])
            combined_prob = round(0.6 * tab_prob + 0.4 * img_fraud_pct, 2)
        else:
            combined_prob = tab_prob

        combined_score = int(round(combined_prob))
        combined_level = risk_level_from_score(combined_score)
        combined_rec   = recommendation_from_risk(combined_level)
        if final_decision == "REJECT" and combined_rec == "Auto Approved":
            combined_rec = "Manual Verification Required"

        # ── 6. Save police report PDF if provided ────────────────────────
        pdf_report_filename = ""
        pdf_file = request.files.get("police_report_pdf")
        if pdf_file and pdf_file.filename and pdf_file.filename.lower().endswith(".pdf"):
            pr_dir = os.path.join("data", "police_reports")
            os.makedirs(pr_dir, exist_ok=True)
            safe_pdf_name = secure_filename(pdf_file.filename)
            # Prefix with claim_id so files are unique
            claim_id   = str(payload.get("claim_id", "")).strip() or uuid.uuid4().hex[:10].upper()
            saved_name = f"{claim_id}_{safe_pdf_name}"
            pdf_file.save(os.path.join(pr_dir, saved_name))
            pdf_report_filename = saved_name

        # ── 7. Log ───────────────────────────────────────────────────────
        claim_id   = str(payload.get("claim_id", "")).strip() or uuid.uuid4().hex[:10].upper()
        licence_id = str(payload.get("licence_id", "")).strip()
        timestamp  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        append_log({
            "policy_id": "", "claim_id": claim_id, "licence_id": licence_id,
            "timestamp": timestamp, "decision": final_decision, "fraud_label": label,
            "fraud_probability_percent": combined_prob, "risk_score": combined_score,
            "risk_level": combined_level,
            "claim_amount": payload.get("claim_amount", ""),
            "vehicle_age": payload.get("vehicle_age", ""),
            "policy_duration_months": payload.get("policy_duration_months", ""),
            "police_report_available": payload.get("police_report_available", ""),
            "incident_severity": payload.get("incident_severity", ""),
            "policy_state": payload.get("policy_state", ""),
            "reasons": combined_reasons,
            "police_report_pdf": pdf_report_filename,
        })

        return jsonify({
            "claim_id":   claim_id,   "licence_id": licence_id,
            "decision":   final_decision,
            "fraud_label": label,
            "fraud_probability_percent": combined_prob,
            "risk_score": combined_score, "risk_level": combined_level,
            "recommendation": combined_rec,
            "reasons":    combined_reasons,
            "pdf_url":    f"/report/{claim_id}",
            "has_image":  img_result is not None,
            "image":      img_result,
            "tabular": {
                "decision": tab_dec,
                "fraud_probability_percent": tab_prob,
                "risk_score": tab_score,
                "risk_level": tab_level,
                "reasons":   tab_reasons,
            },
        })
    except Exception as exc:
        import traceback; traceback.print_exc()
        return jsonify({"error": f"Server error: {str(exc)}"}), 500

@app.route("/upload-csv", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]
    if file.filename == "":
        return "No selected file", 400

    if not file.filename.lower().endswith(".csv"):
        return "Only CSV files allowed", 400

    os.makedirs("data/uploads", exist_ok=True)
    filename = secure_filename(file.filename)
    upload_path = os.path.join("data/uploads", filename)
    file.save(upload_path)

    df_in = pd.read_csv(upload_path)

    required_cols = ["policy_id"] + FEATURE_COLS
    missing = [c for c in required_cols if c not in df_in.columns]
    if missing:
        return f"Missing columns: {missing}", 400

    results = []
    for _, r in df_in.iterrows():
        payload = r.to_dict()
        label, decision, fraud_p, risk_score, risk_level, reasons, recommendation = predict_from_payload(payload)

        policy_id = str(payload.get("policy_id", "")).strip()
        claim_id_bulk = str(payload.get("claim_id", "")).strip() or uuid.uuid4().hex[:10].upper()
        licence_id_bulk = str(payload.get("licence_id", "")).strip()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        append_log({
            "policy_id": policy_id,
            "claim_id": claim_id_bulk,
            "licence_id": licence_id_bulk,
            "timestamp": timestamp,
            "decision": decision,
            "fraud_label": label,
            "fraud_probability_percent": fraud_p,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "claim_amount": payload.get("claim_amount", ""),
            "vehicle_age": payload.get("vehicle_age", ""),
            "policy_duration_months": payload.get("policy_duration_months", ""),
            "police_report_available": payload.get("police_report_available", ""),
            "incident_severity": payload.get("incident_severity", ""),
            "policy_state": payload.get("policy_state", ""),
            "reasons": reasons
        })

        out = payload.copy()
        out["policy_id"] = policy_id
        out["claim_id"] = claim_id_bulk
        out["licence_id"] = licence_id_bulk
        out["decision"] = decision
        out["fraud_probability_percent"] = fraud_p
        out["risk_score"] = risk_score
        out["risk_level"] = risk_level
        out["recommendation"] = recommendation
        out["reasons"] = " | ".join(reasons)
        results.append(out)

    df_out = pd.DataFrame(results)
    os.makedirs("data/bulk_results", exist_ok=True)
    out_name = f"bulk_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    out_path = os.path.join("data/bulk_results", out_name)
    df_out.to_csv(out_path, index=False)

    return jsonify({
        "ok": True,
        "count": len(results),
        "download_url": f"/bulk-download/{out_name}"
    })

@app.route("/bulk-download/<filename>")
def bulk_download(filename):
    safe_name = secure_filename(filename)
    out_path = os.path.join("data/bulk_results", safe_name)
    if not os.path.exists(out_path):
        abort(404)
    return send_file(out_path, as_attachment=True, download_name=safe_name)

@app.route("/report/<record_id>")
def report(record_id):
    df = read_log_df()
    row = df[df["claim_id"] == record_id]
    if row.empty:
        row = df[df["policy_id"] == record_id]
    if row.empty:
        abort(404)

    report_data = row.iloc[0].to_dict()
    for k, v in list(report_data.items()):
        if pd.isna(v):
            report_data[k] = ""

    out_dir = "/tmp/generated_reports"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"claim_report_{record_id}.pdf")
    make_pdf(report_data, out_path)
    return send_file(out_path, as_attachment=True, download_name=f"claim_report_{record_id}.pdf")

# ── Image Feature Extraction ─────────────────────────────────────────────
def extract_image_features(image_bytes: bytes) -> list:
    """Return 7 statistical features from a vehicle-damage image."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0   # (224, 224, 3) normalised 0-1

    # 1. Mean brightness (re-scale to 0-255 range for compatibility with model)
    mean_brightness = arr.mean() * 255.0

    # 2. Colour std-deviation across all channels
    color_std = arr.std() * 255.0

    # 3 & 4. Per-channel mean differences (colour imbalance)
    r_m = arr[:, :, 0].mean()
    g_m = arr[:, :, 1].mean()
    b_m = arr[:, :, 2].mean()
    rg_diff = abs(r_m - g_m) * 255.0
    gb_diff = abs(g_m - b_m) * 255.0

    # 5. Edge density: mean gradient magnitude on greyscale
    gray = arr.mean(axis=2)                         # (224, 224)
    gx   = np.abs(np.diff(gray, axis=1))            # (224, 223)
    gy   = np.abs(np.diff(gray, axis=0))            # (223, 224)
    edge_density = (gx.mean() + gy.mean()) / 2 * 255.0

    # 6. Mean HSV saturation — computed from RGB directly (no PIL HSV mode needed)
    #    S = (max - min) / max  for each pixel;  0 when max == 0
    c_max = arr.max(axis=2)                          # (224, 224)
    c_min = arr.min(axis=2)
    delta  = c_max - c_min
    # avoid division by zero
    safe_max = np.where(c_max > 0, c_max, 1.0)
    sat_map  = np.where(c_max > 0, delta / safe_max, 0.0)
    mean_sat = float(sat_map.mean())                 # 0.0 – 1.0

    # 7. Brightness std (patchiness / shadow variation)
    brightness_std = gray.std() * 255.0

    return [mean_brightness, color_std, rg_diff, gb_diff,
            edge_density, mean_sat, brightness_std]


# ── /predict-image route ──────────────────────────────────────────────────
@app.route("/predict-image", methods=["POST"])
def predict_image():
    try:
        if img_clf is None:
            return jsonify({"error": "Image model not loaded. Run train_image_model.py first."}), 500

        if "image" not in request.files:
            return jsonify({"error": "No image file provided."}), 400

        file = request.files["image"]
        if not file or file.filename == "":
            return jsonify({"error": "Empty filename."}), 400

        allowed = {"jpg", "jpeg", "png", "webp", "bmp", "gif"}
        ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext not in allowed:
            return jsonify({"error": f"Unsupported file type '{ext}'. Use JPG, PNG, WEBP or BMP."}), 400

        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({"error": "Uploaded file is empty."}), 400

        feats = extract_image_features(image_bytes)

        X          = img_scaler.transform([feats])
        label      = str(img_clf.predict(X)[0])
        proba      = img_clf.predict_proba(X)[0]
        classes    = list(img_clf.classes_)
        idx        = classes.index(label) if label in classes else 0
        confidence = round(float(proba[idx]) * 100, 1)

        verdict  = "REAL DAMAGE" if label == "Real Damage" else "FAKE / STAGED DAMAGE"
        is_fraud = (label == "Fake Damage")

        f        = feats
        analysis = []
        if f[0] > 145:
            analysis.append("Very high brightness - suggests controlled/studio lighting")
        elif f[0] < 90:
            analysis.append("Low brightness - consistent with real outdoor damage")
        else:
            analysis.append("Moderate brightness - within normal range")
        if f[1] < 50:
            analysis.append("Low colour variation - image appears digitally uniform")
        else:
            analysis.append("High colour variation - mixed rust, paint and metal tones")
        if f[4] > 14:
            analysis.append("High edge density - irregular, jagged damage pattern detected")
        else:
            analysis.append("Low edge density - edges appear too clean or smooth")
        if f[5] > 0.75:
            analysis.append("High saturation - possibly enhanced or CGI-generated")
        elif f[5] < 0.25:
            analysis.append("Low saturation - greyscale or washed-out tones")
        else:
            analysis.append("Normal saturation levels")
        if f[6] > 40:
            analysis.append("High brightness variance - natural shadows and depth present")
        else:
            analysis.append("Low brightness variance - suspiciously uniform lighting")

        return jsonify({
            "verdict":    verdict,
            "label":      label,
            "confidence": float(confidence),
            "is_fraud":   bool(is_fraud),
            "analysis":   analysis,
            "features": {
                "mean_brightness": round(float(f[0]), 1),
                "color_std":       round(float(f[1]), 1),
                "edge_density":    round(float(f[4]), 2),
               
                "mean_saturation": round(float(f[5]), 3),
                "brightness_std":  round(float(f[6]), 1),
            }
        })

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(exc)}"}), 500


# ── /predict-images-bulk route (folder / multi-image upload) ─────────────
IMAGE_UPLOAD_DIR = "data/image_uploads"
ALLOWED_IMG_EXTS = {"jpg", "jpeg", "png", "webp", "bmp", "gif"}

@app.route("/predict-images-bulk", methods=["POST"])
def predict_images_bulk():
    try:
        if img_clf is None:
            return jsonify({"error": "Image model not loaded. Run train_image_model.py first."}), 500

        files = request.files.getlist("images")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No images uploaded."}), 400

        os.makedirs(IMAGE_UPLOAD_DIR, exist_ok=True)

        results = []
        skipped = []

        for file in files:
            if not file or file.filename == "":
                continue

            ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
            if ext not in ALLOWED_IMG_EXTS:
                skipped.append(file.filename)
                continue

            image_bytes = file.read()
            if len(image_bytes) == 0:
                skipped.append(file.filename)
                continue

            # Save to upload dir
            safe_name = secure_filename(file.filename)
            save_path = os.path.join(IMAGE_UPLOAD_DIR, safe_name)
            with open(save_path, "wb") as out_f:
                out_f.write(image_bytes)

            try:
                feats = extract_image_features(image_bytes)

                X          = img_scaler.transform([feats])
                label      = str(img_clf.predict(X)[0])
                proba      = img_clf.predict_proba(X)[0]
                classes    = list(img_clf.classes_)
                idx        = classes.index(label) if label in classes else 0
                confidence = round(float(proba[idx]) * 100, 1)

                verdict  = "REAL DAMAGE" if label == "Real Damage" else "FAKE / STAGED DAMAGE"
                is_fraud = (label == "Fake Damage")

                results.append({
                    "filename":   file.filename,
                    "verdict":    verdict,
                    "label":      label,
                    "confidence": confidence,
                    "is_fraud":   is_fraud,
                    "features": {
                        "mean_brightness": round(feats[0], 1),
                        "color_std":       round(feats[1], 1),
                        "edge_density":    round(feats[4], 2),
                        "mean_saturation": round(feats[5], 3),
                        "brightness_std":  round(feats[6], 1),
                    }
                })

            except Exception as img_err:
                results.append({
                    "filename": file.filename,
                    "error":    str(img_err),
                    "verdict":  "ERROR",
                    "label":    "Error",
                    "confidence": 0,
                    "is_fraud": False,
                    "features": {}
                })

        return jsonify({
            "total":   len(results),
            "skipped": skipped,
            "results": results,
            "real_count": sum(1 for r in results if r.get("label") == "Real Damage"),
            "fake_count": sum(1 for r in results if r.get("label") == "Fake Damage"),
        })

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(exc)}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
