from flask import Flask, render_template, request, session, redirect
import numpy as np
import pickle

app = Flask(__name__)
app.secret_key = "churn_secret_key"

# ---------------- LOGIN CREDENTIAL ----------------
USERNAME = "admin"
PASSWORD = "1234"

# ---------------- LOAD MODEL ----------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- DASHBOARD COUNTERS ----------------
total_predictions = 0
total_churn = 0
total_not_churn = 0

# ---------------- SAFE CONVERTERS ----------------
def safe_int(v):
    try:
        return int(v)
    except:
        return 0

def safe_float(v):
    try:
        return float(v)
    except:
        return 0.0


# ---------------- LOGIN PAGE ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == USERNAME and password == PASSWORD:
            session["user"] = username
            return redirect("/")
        else:
            return render_template("login.html", error="Invalid Credentials")

    return render_template("login.html")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")


# ---------------- STEP 1 ----------------
@app.route("/")
def step1():
    if "user" not in session:
        return redirect("/login")
    return render_template("step1.html")


# ---------------- STEP 2 ----------------
@app.route("/step2", methods=["POST"])
def step2():
    if "user" not in session:
        return redirect("/login")

    session["customer_id"] = request.form.get("customer_id")
    session["tenure"]      = safe_int(request.form.get("tenure"))
    session["phone"]       = 1 if request.form.get("PhoneService") == "Yes" else 0
    session["internet"]    = request.form.get("InternetService")
    return render_template("step2.html")


# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect("/login")

    global total_predictions, total_churn, total_not_churn

    tenure   = session.get("tenure", 0)
    phone    = session.get("phone", 0)
    internet = session.get("internet", "No")

    internet_dsl   = 1 if internet == "DSL" else 0
    internet_fiber = 1 if internet == "Fiber optic" else 0

    contract = request.form.get("Contract")
    payment  = request.form.get("PaymentMethod")
    monthly  = safe_float(request.form.get("MonthlyCharges"))
    total    = safe_float(request.form.get("TotalCharges"))

    contract_month = 1 if contract == "Month-to-month" else 0
    contract_one   = 1 if contract == "One year" else 0
    payment_elec   = 1 if payment == "Electronic check" else 0

    gender = senior = partner = dependents = multiple = 0
    security = backup = device = support = tv = movies = 0

    features = np.array([[
        gender, senior, partner, dependents, tenure,
        phone, multiple,
        internet_dsl, internet_fiber,
        security, backup, device, support,
        tv, movies,
        contract_month, contract_one,
        payment_elec,
        monthly, total
    ]])

    probability = round(model.predict_proba(features)[0][1] * 100, 2)

    total_predictions += 1

    if probability >= 45:
        result = "Customer WILL Churn"
        status = "churn"
        total_churn += 1
    else:
        result = "Customer Will NOT Churn"
        status = "not_churn"
        total_not_churn += 1

    # ---------------- UPGRADE PLAN LOGIC (NEW ADDITION ONLY) ----------------
    upgrade_plans = []

    if probability < 40:
        risk_level = "Low"
        upgrade_plans.append("Offer Loyalty Reward Points")
        upgrade_plans.append("Send Thank You Email")

    elif 40 <= probability < 70:
        risk_level = "Medium"
        upgrade_plans.append("Offer 10% Discount")
        upgrade_plans.append("Suggest 1 Year Contract Upgrade")

    else:
        risk_level = "High"
        upgrade_plans.append("Offer 20% Discount Immediately")
        upgrade_plans.append("Provide Free Premium Support")
        upgrade_plans.append("Give Free OTT Subscription for 3 Months")

    return render_template(
        "result.html",
        result=result,
        status=status,
        probability=probability,
        risk_level=risk_level,
        upgrade_plans=upgrade_plans
    )


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")

    churn_percent = 0
    if total_predictions > 0:
        churn_percent = round((total_churn / total_predictions) * 100, 2)

    return render_template(
        "dashboard.html",
        total=total_predictions,
        churn=total_churn,
        not_churn=total_not_churn,
        churn_percent=churn_percent
    )


# ---------------- RESET HISTORY ----------------
@app.route("/reset")
def reset():
    if "user" not in session:
        return redirect("/login")

    global total_predictions, total_churn, total_not_churn
    total_predictions = 0
    total_churn       = 0
    total_not_churn   = 0

    return redirect("/dashboard")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)