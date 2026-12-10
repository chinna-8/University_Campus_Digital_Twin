
from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import joblib, io

app = Flask(__name__)
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "campus_history.csv"
MODEL = ROOT / "demand_model.pkl"

def make_data():
    rng = np.random.default_rng(42)
    rows = []
    for day in range(180):
        weekday = day % 7
        for hour in range(8, 21):
            exam = int(day % 30 in (25, 26, 27))
            event = int(day % 45 == 12)
            base = 35 + 28 * np.sin((hour-8)/13*np.pi)
            students = max(5, base + (12 if weekday < 5 else -12) + exam*18 + event*15 + rng.normal(0, 6))
            rows.append([day, hour, weekday, exam, event, students])
    df = pd.DataFrame(rows, columns=["day","hour","weekday","exam_period","event_day","campus_activity"])
    df["classroom_occupancy"] = np.clip(df.campus_activity*0.82 + rng.normal(0,4,len(df)), 0, 100)
    df["library_occupancy"] = np.clip(df.campus_activity*0.75 + exam*12 + rng.normal(0,5,len(df)), 0, 100)
    df["transport_demand"] = np.clip(df.campus_activity*0.68 + rng.normal(0,5,len(df)), 0, 100)
    df["energy_kwh"] = np.clip(420 + df.campus_activity*10 + df.classroom_occupancy*2 + rng.normal(0,30,len(df)), 250, 1600)
    return df

def load_data():
    if DATA.exists():
        return pd.read_csv(DATA)
    df = make_data()
    df.to_csv(DATA, index=False)
    return df

def train_model(df):
    features = ["hour","weekday","exam_period","event_day"]
    X, y = df[features], df["campus_activity"]
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42)
    model = RandomForestRegressor(n_estimators=120, random_state=42)
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    joblib.dump(model, MODEL)
    return model, mean_absolute_error(y_test,pred), r2_score(y_test,pred)

df = load_data()
model, mae, score = train_model(df)

def chart_html():
    daily = df.groupby("weekday")[["classroom_occupancy","library_occupancy","transport_demand"]].mean().reset_index()
    daily["Day"] = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    fig = px.line(daily, x="Day", y=["classroom_occupancy","library_occupancy","transport_demand"],
                  title="Average campus utilization by day", markers=True)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend_title_text="Resource", margin=dict(l=10,r=10,t=50,b=10), height=330)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")

@app.route("/")
def dashboard():
    latest = df.iloc[-1]
    return render_template("dashboard.html",
        classroom=round(latest.classroom_occupancy), library=round(latest.library_occupancy),
        transport=round(latest.transport_demand), energy=round(latest.energy_kwh),
        chart=chart_html(), mae=round(mae,2), score=round(score,2),
        records=len(df), now=datetime.now().strftime("%d %b %Y, %I:%M %p"))

@app.route("/whatif", methods=["GET","POST"])
def whatif():
    event = 0; exam = 0; increase = 0
    result = None
    if request.method == "POST":
        event = int(request.form.get("event",0))
        exam = int(request.form.get("exam",0))
        increase = int(request.form.get("increase",0))
        current = float(model.predict(pd.DataFrame([[13,2,0,0]],columns=["hour","weekday","exam_period","event_day"]))[0])
        future = float(model.predict(pd.DataFrame([[13,2,exam,event]],columns=["hour","weekday","exam_period","event_day"]))[0])
        future *= (1 + increase/100)
        result = {
            "current": round(current,1), "future": round(future,1),
            "change": round((future-current)/max(current,1)*100,1),
            "classroom": round(min(100,future*.82),1),
            "library": round(min(100,future*.75 + exam*10),1),
            "transport": round(min(100,future*.68),1),
            "energy": round(420+future*10+future*.82*2,0)
        }
    return render_template("whatif.html", result=result, event=event, exam=exam, increase=increase)

@app.route("/reports")
def reports():
    return render_template("reports.html", records=len(df), mae=round(mae,2), score=round(score,2))

@app.route("/download")
def download():
    return send_file(DATA, as_attachment=True, download_name="campus_historical_data.csv")

if __name__ == "__main__":
    app.run(debug=True)
