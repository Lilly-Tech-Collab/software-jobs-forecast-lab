"""
Harvard Extension - CSCI E-116 Dynamic Modeling and Forecasting in Big Data
Final Project - Step 2: AI forecasters (Option A)
Student: Ganapathy Lakshmanaperumal

Three families of AI forecasters, all given ONLY the training data (weeks ending <= 2026-06-28):
  1. Time-series foundation models (zero-shot, no fine-tuning): Amazon Chronos-Bolt (base) and Chronos-2
     -> also run on every rolling-origin backtest origin, so they can be compared with the R models.
  2. Small open-weight LLMs run locally with Ollama (Llama 3 8B, Qwen 3.5 4B), prompts A and B.
  3. Frontier LLMs (Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5). These were run as isolated Claude Code
     sub-agents that could read only the prompt file (see ai_forecasts/prompts and README); their
     raw JSON answers are in ai_forecasts/raw/claude_*.json and are only parsed here.

Prompt A = anonymous numbers only; Prompt B = same numbers plus what the series is and permission to
use domain knowledge up to 28 Jun 2026.

Outputs:
  ai_forecasts/raw/<model>.json            raw answer for every AI forecaster
  ai_forecasts/ai_forecasts_test.csv       tidy test-window forecasts (model, week, point, lo80, hi80)
  ai_forecasts/chronos_backtest.csv        Chronos forecasts at the 21 backtest origins
  ai_forecasts/chronos2_forward.csv        Chronos-2 26-week outlook from all data (not part of the test)

Usage:  python code/02_ai_forecasts.py      (run from the project folder; needs chronos-forecasting,
        torch, pandas, requests, and a local Ollama server with llama3 and qwen3.5:4b pulled)
AI acknowledgment: written with help from Claude Code (Anthropic).
"""
import json, re, time, pathlib, sys
import numpy as np, pandas as pd, requests, torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "ai_forecasts" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
H = 17
Q = [0.1, 0.5, 0.9]

panel = pd.read_csv(ROOT / "data" / "weekly_panel.csv", parse_dates=["week"])
split = pd.read_csv(ROOT / "data" / "split.csv")
train_end = pd.Timestamp(split.train_end[0])
y = panel.set_index("week")["Software Development"]
y_train = y[y.index <= train_end]
test_weeks = [d.strftime("%Y-%m-%d") for d in y.index[y.index > train_end][:H]]
assert len(test_weeks) == H

def save(name, pts, lo, hi, method, protocol):
    json.dump({"model": name, "protocol": protocol, "method": method,
               "forecasts": [{"week_ending": w, "point": float(p), "lo80": float(a), "hi80": float(b)}
                             for w, p, a, b in zip(test_weeks, pts, lo, hi)]},
              open(RAW / f"{name}.json", "w"), indent=1)

# ---------------------------------------------------------------- 1. Chronos foundation models
def chronos_quantiles(pipe, series_list, kind):
    ctx = [torch.tensor(s, dtype=torch.float32) for s in series_list]
    if kind == "chronos2":
        out = pipe.predict_quantiles([c.reshape(1, -1) for c in ctx], prediction_length=H, quantile_levels=Q)
        q = out[0]
        return [np.asarray(x.squeeze(0)) for x in q]          # list of (H, 3)
    q, _ = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=Q)
    return [np.asarray(x) for x in q]                          # list of (H, 3)

def run_chronos():
    from chronos import BaseChronosPipeline
    origins = pd.to_datetime(pd.read_csv(ROOT / "data" / "backtest_origins.csv").origin)
    rows = []
    for name, repo, kind in [("chronos_bolt_base", "amazon/chronos-bolt-base", "bolt"),
                             ("chronos_2", "amazon/chronos-2", "chronos2")]:
        try:
            pipe = BaseChronosPipeline.from_pretrained(repo, device_map="cpu", torch_dtype=torch.float32)
            qs = chronos_quantiles(pipe, [y_train.values], kind)[0]
        except Exception as e:
            print(f"  {name} failed: {e}"); continue
        save(name, qs[:, 1], qs[:, 0], qs[:, 2],
             f"Zero-shot {repo}: median and 10%/90% quantiles from the pretrained model, context = all {len(y_train)} training weeks.",
             "Local inference with the chronos-forecasting package (CPU); no fine-tuning")
        print(f"  {name}: test forecast done")
        ctxs = [y[y.index <= o].values for o in origins]
        for o, qq in zip(origins, chronos_quantiles(pipe, ctxs, kind)):
            tgt = y.index[y.index > o][:H]
            for k, w in enumerate(tgt):
                rows.append(dict(model=name, origin=o.date(), h=k + 1, week=w.date(),
                                 point=qq[k, 1], lo80=qq[k, 0], hi80=qq[k, 2], actual=y[w]))
        print(f"  {name}: {len(origins)} backtest origins done")
    pd.DataFrame(rows).to_csv(ROOT / "ai_forecasts" / "chronos_backtest.csv", index=False)

def run_chronos_forward(H_fwd=26):
    """Chronos-2 forecast from ALL data (through the last complete week), for the outlook chart."""
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu", torch_dtype=torch.float32)
    out = pipe.predict_quantiles([torch.tensor(y.values, dtype=torch.float32).reshape(1, -1)],
                                 prediction_length=H_fwd, quantile_levels=Q)[0][0].squeeze(0).numpy()
    wk = [y.index[-1] + pd.Timedelta(weeks=k) for k in range(1, H_fwd + 1)]
    pd.DataFrame({"week": [w.date() for w in wk], "point": out[:, 1], "lo80": out[:, 0], "hi80": out[:, 2]}
                 ).to_csv(ROOT / "ai_forecasts" / "chronos2_forward.csv", index=False)
    print("  chronos_2 forward forecast:", round(float(out[-1, 1]), 1), "at", wk[-1].date())

def run_chronos2_cov():
    """Chronos-2 with PAST-ONLY covariates (no future values are needed or used):
    10-year Treasury yield, log Nasdaq (FRED, data/macro_weekly.csv), the three other tech sectors
    and the all-sector index. Run on the hold-out and on every backtest origin."""
    from chronos import BaseChronosPipeline
    macro = pd.read_csv(ROOT / "data" / "macro_weekly.csv", parse_dates=["week"]).set_index("week")
    cov_df = pd.DataFrame({
        "dgs10": macro["dgs10"], "log_nasdaq": np.log(macro["nasdaq"]),
        "data_analytics": panel.set_index("week")["Data & Analytics"],
        "it_infra": panel.set_index("week")["IT Infrastructure, Operations & Support"],
        "it_systems": panel.set_index("week")["IT Systems & Solutions"],
        "all_sectors": panel.set_index("week")["All Sectors (SA)"]}).loc[y.index]
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu", torch_dtype=torch.float32)

    def fc(cut):
        m = y.index <= cut
        inp = {"target": y[m].values.astype("float32"),
               "past_covariates": {k: cov_df.loc[m, k].values.astype("float32") for k in cov_df}}
        q, _ = pipe.predict_quantiles([inp], prediction_length=H, quantile_levels=Q)
        return np.asarray(q[0].squeeze(0))                    # (H, 3)

    qs = fc(train_end)
    save("chronos_2_cov", qs[:, 1], qs[:, 0], qs[:, 2],
         "Zero-shot amazon/chronos-2 with past-only covariates: 10y Treasury yield, log Nasdaq, Data & Analytics, "
         "IT Infrastructure, IT Systems and All Sectors indices; context = all training weeks.",
         "Local inference with the chronos-forecasting package (CPU); no fine-tuning")
    rows = []
    for o in pd.to_datetime(pd.read_csv(ROOT / "data" / "backtest_origins.csv").origin):
        qq = fc(o); tgt = y.index[y.index > o][:H]
        for k, w in enumerate(tgt):
            rows.append(dict(model="chronos_2_cov", origin=o.date(), h=k + 1, week=w.date(),
                             point=qq[k, 1], lo80=qq[k, 0], hi80=qq[k, 2], actual=y[w]))
    pd.DataFrame(rows).to_csv(ROOT / "ai_forecasts" / "chronos2_cov_backtest.csv", index=False)
    print("  chronos_2_cov: test + backtest done")

# ---------------------------------------------------------------- 2. Local LLMs via Ollama
def parse_json(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    d = json.loads(m.group(0))
    f = d["forecasts"]
    pts = [float(x["point"]) for x in f][:H]
    lo = [float(x.get("lo80", x["point"])) for x in f][:H]
    hi = [float(x.get("hi80", x["point"])) for x in f][:H]
    if len(pts) < H:
        raise ValueError(f"only {len(pts)} forecasts")
    return pts, lo, hi, d.get("method", "")

def run_ollama():
    prompts = {"A": (ROOT / "ai_forecasts/prompts/prompt_A_numbers_only.txt").read_text(),
               "B": (ROOT / "ai_forecasts/prompts/prompt_B_context.txt").read_text()}
    for tag, model in [("llama3_8b", "llama3:latest"), ("qwen3_5_4b", "qwen3.5:4b")]:
        for p, prompt in prompts.items():
            name = f"{tag}_{p}"
            for attempt in range(3):
                try:
                    t0 = time.time()
                    r = requests.post("http://localhost:11434/api/generate", timeout=900, json={
                        "model": model, "prompt": prompt, "stream": False, "format": "json", "think": False,
                        "options": {"temperature": 0, "seed": 2026, "num_ctx": 8192, "num_predict": 3000}})
                    txt = r.json()["response"]
                    (RAW / f"{name}_response.txt").write_text(txt, encoding="utf-8")
                    pts, lo, hi, meth = parse_json(txt)
                    save(name, pts, lo, hi, meth, f"Ollama {model}, temperature 0, seed 2026, JSON mode, attempt {attempt+1}")
                    print(f"  {name}: ok ({time.time()-t0:.0f}s)")
                    break
                except Exception as e:
                    print(f"  {name} attempt {attempt+1} failed: {e}")

# ---------------------------------------------------------------- 3. Collect everything
def collect():
    rows = []
    for f in sorted(RAW.glob("*.json")):
        d = json.load(open(f))
        for x in d["forecasts"]:
            rows.append(dict(model=d["model"], week=x["week_ending"], point=x["point"], lo80=x["lo80"], hi80=x["hi80"]))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "ai_forecasts" / "ai_forecasts_test.csv", index=False)
    print("Collected", out.model.nunique(), "AI forecasters:", ", ".join(sorted(out.model.unique())))
    # Repeat Claude runs (same protocol, fresh agents) -> used for the run-to-run variability check
    rep = []
    for f in sorted((RAW / "repeats").glob("*.json")):
        d = json.load(open(f))
        for x in d["forecasts"]:
            rep.append(dict(model=d["model"], week=x["week_ending"], point=x["point"], lo80=x["lo80"], hi80=x["hi80"]))
    if rep:
        pd.DataFrame(rep).to_csv(ROOT / "ai_forecasts" / "claude_repeats_test.csv", index=False)
        print("Collected", len({r["model"] for r in rep}), "repeat Claude runs")

if __name__ == "__main__":
    steps = sys.argv[1:] or ["chronos", "ollama", "collect"]
    if "chronos" in steps: print("Chronos..."); run_chronos(); run_chronos_forward()
    if "chronos" in steps or "cov" in steps: print("Chronos-2 + covariates..."); run_chronos2_cov()
    if "forward" in steps: run_chronos_forward()
    if "ollama" in steps: print("Ollama..."); run_ollama()
    if "collect" in steps: collect()
