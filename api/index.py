"""
============================================================
 MAIN APP  (api/index.py)
 Flask web server — this is the Vercel entry point.

 Routes:
   GET  /              → Serves the web frontend (HTML)
   GET  /api/stocks    → Returns list of Indian stocks
   POST /api/analyze   → Runs the full ML pipeline & returns
                         chart JSON + predictions
============================================================
"""

import sys, os
# Allow importing from the parent directory (where src/ lives)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, request, Response
import traceback
import json

from src.data_fetcher import INDIAN_STOCKS
from src.predictor    import run_full_pipeline
from src.charts       import (
    chart_price_and_indicators,
    chart_model_performance,
    chart_predictions_overlay,
    chart_next_price_predictions,
)

app = Flask(__name__)

# ── HTML Frontend (served as a single page) ────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>📈 Indian Stock Predictor</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f1f5f9; color: #1e293b; }

  header {
    background: linear-gradient(135deg, #1e3a5f, #2563eb);
    color: white; padding: 22px 32px; display: flex;
    align-items: center; gap: 14px;
  }
  header h1 { font-size: 1.6rem; }
  header p  { font-size: 0.9rem; opacity: 0.85; margin-top: 4px; }

  .layout { display: flex; gap: 0; min-height: calc(100vh - 80px); }

  /* ── Sidebar ── */
  aside {
    width: 300px; min-width: 260px; background: white;
    padding: 24px 18px; border-right: 1px solid #e2e8f0;
    overflow-y: auto;
  }
  aside h2 { font-size: 1rem; color: #64748b; text-transform: uppercase;
             letter-spacing: .06em; margin-bottom: 16px; }
  label { display: block; font-size: 0.82rem; font-weight: 600;
          color: #475569; margin: 14px 0 5px; }
  select, input[type=text], input[type=date], input[type=number], input[type=range] {
    width: 100%; padding: 8px 10px; border: 1px solid #cbd5e1;
    border-radius: 6px; font-size: 0.9rem; background: #f8fafc;
    color: #1e293b;
  }
  select:focus, input:focus { outline: 2px solid #2563eb; }
  .range-val { font-size: 0.8rem; color: #94a3b8; text-align: right; }

  button#run-btn {
    margin-top: 22px; width: 100%; padding: 12px;
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white; border: none; border-radius: 8px;
    font-size: 1rem; font-weight: 700; cursor: pointer;
    transition: opacity .2s;
  }
  button#run-btn:hover  { opacity: .88; }
  button#run-btn:active { opacity: .75; }
  button#run-btn:disabled { opacity: .5; cursor: not-allowed; }

  /* ── Main content ── */
  main { flex: 1; padding: 24px 28px; overflow-y: auto; }
  #welcome {
    background: white; border-radius: 12px; padding: 48px;
    text-align: center; color: #64748b; border: 2px dashed #e2e8f0;
  }
  #welcome h2 { font-size: 1.5rem; color: #1e293b; margin-bottom: 10px; }

  /* ── Status / Loader ── */
  #status { display: none; padding: 16px 20px; border-radius: 8px;
            margin-bottom: 20px; font-weight: 600; font-size: .95rem; }
  #status.info    { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
  #status.success { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
  #status.error   { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }

  /* ── Cards ── */
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
           gap: 14px; margin-bottom: 24px; }
  .card { background: white; border-radius: 10px; padding: 16px 18px;
          box-shadow: 0 1px 4px rgba(0,0,0,.07); }
  .card .label { font-size: .75rem; color: #94a3b8; font-weight: 600;
                 text-transform: uppercase; letter-spacing: .05em; }
  .card .value { font-size: 1.5rem; font-weight: 800; color: #1e293b; margin-top: 4px; }
  .card .sub   { font-size: .8rem; color: #64748b; margin-top: 2px; }
  .card.green .value { color: #16a34a; }
  .card.red   .value { color: #dc2626; }

  /* ── Tabs ── */
  .tabs { display: flex; gap: 6px; margin-bottom: 20px; border-bottom: 2px solid #e2e8f0;
          flex-wrap: wrap; }
  .tab { padding: 9px 18px; cursor: pointer; border-radius: 8px 8px 0 0;
         font-weight: 600; font-size: .88rem; color: #64748b; border: none;
         background: transparent; transition: all .15s; }
  .tab:hover   { background: #f1f5f9; color: #1e293b; }
  .tab.active  { background: white; color: #2563eb; border: 2px solid #e2e8f0;
                 border-bottom: 2px solid white; margin-bottom: -2px; }

  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* ── Chart containers ── */
  .chart-box { background: white; border-radius: 10px; padding: 20px;
               margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
  .chart-box h3 { font-size: .95rem; color: #475569; margin-bottom: 14px;
                  font-weight: 700; }

  /* ── Table ── */
  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: .85rem; }
  th { background: #f1f5f9; padding: 10px 14px; text-align: left;
       font-weight: 700; color: #475569; white-space: nowrap; }
  td { padding: 9px 14px; border-bottom: 1px solid #f1f5f9; color: #1e293b; }
  tr:hover td { background: #f8fafc; }
  .badge-green { background: #dcfce7; color: #15803d; padding: 2px 8px;
                 border-radius: 9999px; font-size: .78rem; font-weight: 700; }
  .badge-red   { background: #fee2e2; color: #b91c1c; padding: 2px 8px;
                 border-radius: 9999px; font-size: .78rem; font-weight: 700; }

  @media (max-width: 700px) {
    .layout { flex-direction: column; }
    aside   { width: 100%; border-right: none; border-bottom: 1px solid #e2e8f0; }
  }
</style>
</head>
<body>

<header>
  <div style="font-size:2.2rem">📈</div>
  <div>
    <h1>Indian Stock Price Predictor</h1>
    <p>ML-powered predictions using 5 models · Technical analysis · NSE stocks</p>
  </div>
</header>

<div class="layout">

  <!-- ── Sidebar ── -->
  <aside>
    <h2>⚙ Configuration</h2>

    <label>🏢 Select Stock</label>
    <select id="stock-select"></select>

    <label>Or enter custom symbol</label>
    <input type="text" id="custom-stock" placeholder="e.g. ADANIPORTS.NS"/>

    <label>📅 Prediction Date</label>
    <input type="date" id="pred-date"/>

    <label>📆 History (days)</label>
    <input type="range" id="lookback" min="60" max="730" value="365" step="30"
           oninput="document.getElementById('lookback-val').textContent=this.value"/>
    <div class="range-val"><span id="lookback-val">365</span> days</div>

    <label>🧪 Test Split</label>
    <input type="range" id="test-size" min="0.1" max="0.4" value="0.2" step="0.05"
           oninput="document.getElementById('ts-val').textContent=Math.round(this.value*100)+'%'"/>
    <div class="range-val"><span id="ts-val">20</span>% for testing</div>

    <label>⏩ Days to Predict Ahead</label>
    <input type="number" id="pred-days" min="1" max="5" value="1"/>

    <button id="run-btn" onclick="runAnalysis()">🚀 Run Analysis</button>
  </aside>

  <!-- ── Main ── -->
  <main>
    <div id="status"></div>

    <div id="welcome">
      <h2>👋 Welcome to Indian Stock Predictor</h2>
      <p style="margin-top:10px">Select a stock from the sidebar and click <strong>Run Analysis</strong> to get started.</p>
      <p style="margin-top:8px; font-size:.85rem">
        Predicts future prices using: Linear Regression · Ridge · Decision Tree · Random Forest · Gradient Boosting
      </p>
    </div>

    <div id="results" style="display:none">

      <!-- Summary cards -->
      <div class="cards" id="summary-cards"></div>

      <!-- Tabs -->
      <div class="tabs">
        <button class="tab active" onclick="showTab('tech')">📊 Technical Analysis</button>
        <button class="tab"        onclick="showTab('ml')">🤖 ML Performance</button>
        <button class="tab"        onclick="showTab('preds')">🔮 Predictions</button>
      </div>

      <!-- Tab: Technical Analysis -->
      <div id="tab-tech" class="tab-panel active">
        <div class="chart-box">
          <h3>Price, Moving Averages & Bollinger Bands / Volume / RSI</h3>
          <div id="chart-price" style="min-height:820px"></div>
        </div>
      </div>

      <!-- Tab: ML Performance -->
      <div id="tab-ml" class="tab-panel">
        <div class="chart-box">
          <h3>Model Metrics Comparison</h3>
          <div id="chart-perf" style="min-height:420px"></div>
        </div>
        <div class="chart-box">
          <h3>Predictions vs Actual Price (test window)</h3>
          <div id="chart-overlay" style="min-height:500px"></div>
        </div>
        <div class="chart-box">
          <h3>Model Performance Table</h3>
          <div class="tbl-wrap" id="perf-table"></div>
        </div>
      </div>

      <!-- Tab: Predictions -->
      <div id="tab-preds" class="tab-panel">
        <div class="chart-box">
          <h3>Next-Day Prediction per Model</h3>
          <div id="chart-next" style="min-height:380px"></div>
        </div>
        <div class="chart-box">
          <h3>Prediction Summary Table</h3>
          <div class="tbl-wrap" id="pred-table"></div>
        </div>
      </div>

    </div><!-- #results -->
  </main>
</div>

<script>
// ── Populate stock list ────────────────────────────────────
fetch("/api/stocks").then(r=>r.json()).then(data=>{
  const sel = document.getElementById("stock-select");
  Object.entries(data.stocks).forEach(([name, symbol])=>{
    const opt = document.createElement("option");
    opt.value = symbol;
    opt.textContent = name;
    sel.appendChild(opt);
  });
});

// ── Default prediction date = tomorrow ───────────────────
const tomorrow = new Date(); tomorrow.setDate(tomorrow.getDate()+1);
document.getElementById("pred-date").value = tomorrow.toISOString().split("T")[0];

// ── Tab switcher ──────────────────────────────────────────
function showTab(name){
  document.querySelectorAll(".tab").forEach(t=>t.classList.remove("active"));
  document.querySelectorAll(".tab-panel").forEach(p=>p.classList.remove("active"));
  document.getElementById("tab-"+name).classList.add("active");
  event.target.classList.add("active");
}

// ── Status helper ─────────────────────────────────────────
function setStatus(msg, type){
  const el = document.getElementById("status");
  el.textContent = msg;
  el.className = type;
  el.style.display = "block";
}

// ── Main: run analysis ────────────────────────────────────
async function runAnalysis(){
  const btn    = document.getElementById("run-btn");
  const custom = document.getElementById("custom-stock").value.trim();
  const ticker = custom ? custom.toUpperCase() : document.getElementById("stock-select").value;

  if(!ticker){ setStatus("Please select or enter a stock symbol.", "error"); return; }

  btn.disabled = true;
  btn.textContent = "⏳ Analysing…";
  setStatus("Downloading data and training models, please wait…", "info");
  document.getElementById("welcome").style.display = "none";
  document.getElementById("results").style.display  = "none";

  const payload = {
    ticker,
    prediction_date: document.getElementById("pred-date").value,
    lookback_days:   parseInt(document.getElementById("lookback").value),
    test_fraction:   parseFloat(document.getElementById("test-size").value),
    prediction_days: parseInt(document.getElementById("pred-days").value),
  };

  try {
    const res  = await fetch("/api/analyze", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if(!res.ok){ setStatus("❌ " + (data.error||"Unknown error"), "error"); return; }

    // ── Render results ──────────────────────────────────
    renderCards(data, ticker);
    Plotly.react("chart-price",   ...parsePlotly(data.chart_price));
    Plotly.react("chart-perf",    ...parsePlotly(data.chart_perf));
    Plotly.react("chart-overlay", ...parsePlotly(data.chart_overlay));
    Plotly.react("chart-next",    ...parsePlotly(data.chart_next));
    renderPerfTable(data.performance);
    renderPredTable(data.next_prediction, data.current_price);

    document.getElementById("results").style.display = "block";
    setStatus(`✅ Done! Ensemble prediction: ₹${data.ensemble ?? "N/A"} | Current: ₹${data.current_price?.toFixed(2)}`, "success");

  } catch(err){
    setStatus("❌ Network error: " + err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 Run Analysis";
  }
}

function parsePlotly(json){
  const fig = JSON.parse(json);
  return [fig.data, fig.layout, {responsive:true}];
}

function renderCards(data, ticker){
  const cur   = data.current_price;
  const ens   = data.ensemble;
  const diff  = ens && cur ? ens - cur : null;
  const diffP = diff && cur ? (diff/cur*100) : null;
  const dir   = diff > 0 ? "green" : diff < 0 ? "red" : "";
  const arrow = diff > 0 ? "▲" : diff < 0 ? "▼" : "—";

  document.getElementById("summary-cards").innerHTML = `
    <div class="card"><div class="label">Symbol</div><div class="value" style="font-size:1.1rem">${ticker}</div></div>
    <div class="card"><div class="label">Current Price</div><div class="value">₹${cur?.toFixed(2)??"-"}</div></div>
    <div class="card ${dir}"><div class="label">Ensemble Prediction</div>
      <div class="value">₹${ens?.toFixed(2)??"-"}</div>
      <div class="sub">${diff!=null?arrow+" ₹"+Math.abs(diff).toFixed(2)+" ("+Math.abs(diffP).toFixed(2)+"%)":""}</div>
    </div>
    <div class="card"><div class="label">Training Rows</div><div class="value">${data.train_size}</div></div>
    <div class="card"><div class="label">Test Rows</div><div class="value">${data.test_size}</div></div>
  `;
}

function renderPerfTable(perf){
  if(!perf || perf.length===0){ document.getElementById("perf-table").innerHTML="<p>No data</p>"; return; }
  const header = Object.keys(perf[0]).join("</th><th>");
  const rows   = perf.map(r=>"<tr>"+Object.values(r).map((v,i)=>
    `<td>${i===0?`<strong>${v}</strong>`:typeof v==="number"?v.toFixed(4):v}</td>`
  ).join("")+"</tr>").join("");
  document.getElementById("perf-table").innerHTML =
    `<table><thead><tr><th>${header}</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderPredTable(preds, cur){
  if(!preds){ document.getElementById("pred-table").innerHTML="<p>No data</p>"; return; }
  const rows = Object.entries(preds).map(([model, pred])=>{
    const diff = pred && cur ? pred - cur : null;
    const cls  = diff > 0 ? "badge-green" : "badge-red";
    const sign = diff > 0 ? "+" : "";
    return `<tr>
      <td><strong>${model}</strong></td>
      <td>₹${pred?.toFixed(2)??"-"}</td>
      <td>${diff!=null?`<span class="${cls}">${sign}₹${diff.toFixed(2)}</span>`:"—"}</td>
      <td>${diff!=null && cur?`<span class="${diff>0?"badge-green":"badge-red"}">${sign}${(diff/cur*100).toFixed(2)}%</span>`:"—"}</td>
    </tr>`;
  }).join("");
  document.getElementById("pred-table").innerHTML =
    `<table><thead><tr><th>Model</th><th>Predicted</th><th>Δ Price</th><th>Δ %</th></tr></thead><tbody>${rows}</tbody></table>`;
}
</script>
</body>
</html>"""


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


@app.route("/api/stocks")
def list_stocks():
    return jsonify({"stocks": INDIAN_STOCKS})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Accepts JSON body:
      ticker, prediction_date, lookback_days, test_fraction, prediction_days

    Returns JSON with charts + predictions.
    """
    body = request.get_json(force=True)
    ticker          = body.get("ticker", "TCS.NS")
    prediction_date = body.get("prediction_date")
    lookback_days   = int(body.get("lookback_days", 365))
    test_fraction   = float(body.get("test_fraction", 0.2))
    prediction_days = int(body.get("prediction_days", 1))

    try:
        result = run_full_pipeline(
            ticker=ticker,
            prediction_date=prediction_date,
            lookback_days=lookback_days,
            test_fraction=test_fraction,
            prediction_days=prediction_days,
        )
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc()}), 500

    df          = result["df"]
    perf_df     = result["performance"]
    stock_label = f"{ticker}"

    # Build charts
    chart_price   = chart_price_and_indicators(df, stock_label)
    chart_perf    = chart_model_performance(perf_df)
    chart_overlay = chart_predictions_overlay(
        df, result["test_predictions"], result["test_start_idx"], stock_label
    )
    chart_next = chart_next_price_predictions(result["next_prediction"], result["current_price"])

    # Performance table as list of dicts
    perf_rows = [{"Model": idx, **{k: round(v, 4) for k, v in row.items()}}
                 for idx, row in perf_df.iterrows()]

    return jsonify({
        "chart_price":    chart_price,
        "chart_perf":     chart_perf,
        "chart_overlay":  chart_overlay,
        "chart_next":     chart_next,
        "performance":    perf_rows,
        "next_prediction": result["next_prediction"],
        "ensemble":        result["ensemble"],
        "current_price":   result["current_price"],
        "train_size":      result["train_size"],
        "test_size":       result["test_size"],
    })


# ── Vercel looks for "app" as the WSGI handler ─────────────────────────────
# Also runnable locally: python api/index.py
if __name__ == "__main__":
    app.run(debug=True, port=5000)
