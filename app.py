import time
import yfinance as yf
import pandas as pd
from flask import Flask, jsonify, send_from_directory
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

app = Flask(__name__, static_folder="static")
CACHE = {"time": 0, "result": None}
HORIZON = 5

def compute():
    tickers = {"gold": "GC=F", "dxy": "DX-Y.NYB", "us10y": "^TNX"}
    frames = {}
    for name, sym in tickers.items():
        df = yf.download(sym, period="5y", interval="1d", auto_adjust=True, progress=False)
        s = df["Close"]
        if hasattr(s, "columns"):
            s = s.iloc[:, 0]
        frames[name] = s
    data = pd.DataFrame(frames).dropna()

    feat = pd.DataFrame(index=data.index)
    for col in ["gold", "dxy", "us10y"]:
        feat[col + "_ret1"] = data[col].pct_change(1)
        feat[col + "_ret5"] = data[col].pct_change(5)
        feat[col + "_ret20"] = data[col].pct_change(20)
    feat["gold_vol20"] = data["gold"].pct_change().rolling(20).std()
    feat["gold_vs_ma50"] = data["gold"] / data["gold"].rolling(50).mean() - 1

    target = (data["gold"].shift(-HORIZON) > data["gold"]).astype(int)
    full = feat.copy()
    full["target"] = target
    latest = feat.iloc[[-1]]
    train_df = full.dropna()
    X = train_df.drop(columns="target")
    y = train_df["target"]

    split = int(len(X) * 0.8)
    scaler = StandardScaler().fit(X.iloc[:split])
    model = LogisticRegression(max_iter=1000)
    model.fit(scaler.transform(X.iloc[:split]), y.iloc[:split])
    y_test = y.iloc[split:]
    acc = accuracy_score(y_test, model.predict(scaler.transform(X.iloc[split:])))
    baseline = max(y_test.mean(), 1 - y_test.mean())

    prob_up = float(model.predict_proba(scaler.transform(latest))[0][1])
    last = data.iloc[-1]
    history = data["gold"].tail(90)
    return {
        "gold": round(float(last["gold"]), 2),
        "dxy": round(float(last["dxy"]), 2),
        "us10y": round(float(last["us10y"]), 2),
        "prob_up": round(prob_up * 100, 1),
        "horizon": HORIZON,
        "accuracy": round(acc * 100, 1),
        "baseline": round(baseline * 100, 1),
        "dates": [d.strftime("%Y-%m-%d") for d in history.index],
        "prices": [round(float(p), 2) for p in history.values],
    }

@app.route("/api/predict")
def predict():
    if time.time() - CACHE["time"] > 3600 or CACHE["result"] is None:
        CACHE["result"] = compute()
        CACHE["time"] = time.time()
    return jsonify(CACHE["result"])

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/<path:path>")
def files(path):
    return send_from_directory("static", path)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
