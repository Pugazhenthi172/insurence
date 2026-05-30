Insurance Fraud App - Bulk Upload uses Policy ID

Run:
1) pip install -r requirements.txt
2) python train_model.py
3) python app.py

Open:
- Main UI: http://127.0.0.1:5000
- Admin   : http://127.0.0.1:5000/admin

Bulk CSV must contain:
policy_id,claim_amount,vehicle_age,policy_duration_months,police_report_available,incident_severity,policy_state
