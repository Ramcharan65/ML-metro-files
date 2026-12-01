"""MetroPT compressor failure DETECTION - train on two datasets, test on the third (leave-one-dataset-out).
Standalone script: raw csv files -> per-minute summaries -> 88 past-only features -> logistic-regression detector -> causal calibration -> metrics.
Everything is in this one file. All results are printed to the console (no html, no other output files).

Usage:   python codes/train_two_test_third.py
Needs:   Python 3.9+, numpy, pandas.
Data:    put the raw csv files in <repo>/datasets (or set the METROPT_DIR environment variable to another folder):
         dataset_train.csv (MetroPT-1), MetroPT2.csv, MetroPT3(AirCompressor).csv
Time:    ~3-6 minutes the first time (reads ~19 million raw rows); about 1 minute afterwards because per-minute summaries are cached.
"""
import os, io, sys, time
from pathlib import Path
import numpy as np, pandas as pd

# =====================================================================================================================
# CONFIGURATION  -  only DATA_DIR needs to point at the folder that holds the three raw MetroPT csv files.
# =====================================================================================================================
DATA_DIR = Path(os.environ.get("METROPT_DIR", str(Path(__file__).resolve().parent.parent / "datasets")))   # default: <repo>/datasets (override with METROPT_DIR)
CACHE_DIR = Path(os.environ.get("METROPT_WORK", str(DATA_DIR / "metropt_work"))) / "minutes"   # per-minute summaries are cached here (speeds up re-runs)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FILES = {"MetroPT1": "dataset_train.csv", "MetroPT2": "MetroPT2.csv", "MetroPT3": "MetroPT3(AirCompressor).csv"}
DATASETS = list(FILES)
SAMPLE_SECONDS = {"MetroPT1": 1.0, "MetroPT2": 1.0, "MetroPT3": 10.0}   # the MetroPT-3 file is sampled every 10 s
BUFFER = pd.Timedelta("24h")    # normal data excludes [start-24h, end+24h] around every failure
LAM = 3000                      # L2 strength of the logistic regression
ALPHAS = (0.01, 0.02, 0.03, 0.05)   # false-positive-rate targets; 1% is the headline result

# Channels with consistent meaning across datasets. NOT used: Flowmeter, Pressure_switch, Oil_level, Caudal_impulses
# (MetroPT-2 logging artifact / constant in MetroPT-1) and Reservoirs (inconsistent scale).
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS"]
SCALED = {"TP2": "TP2_mean", "TP3": "TP3_mean", "H1": "H1_mean", "DVp": "DV_pressure_mean", "OilT": "Oil_temperature_mean",
          "MC": "Motor_current_mean", "TP3sd": "TP3_std", "MCsd": "Motor_current_std", "TP3min": "TP3_min", "TP3max": "TP3_max"}
RAW = {"DVe": "DV_eletric_mean", "MPG": "MPG_mean", "LPS": "LPS_mean", "TOW": "Towers_mean"}
CYCLE_COLS = ["ntr", "lstart", "mstart", "doff_sum", "doff_n", "dld_sum", "dld_n", "mcld_sum", "rows"]

# The 9 documented failures (start/end as reported by the dataset authors).
EVENTS_CSV = """dataset,event_id,failure_type,start,end
MetroPT1,PT1_1,air_leak_clients,2022-02-28 21:53:00,2022-03-01 02:00:00
MetroPT1,PT1_2,air_leak_air_dryer,2022-03-23 14:54:00,2022-03-23 15:24:00
MetroPT1,PT1_3,oil_leak_compressor,2022-05-30 12:00:00,2022-06-02 06:18:00
MetroPT2,PT2_1,air_leak,2022-06-04 10:19:24.300000,2022-06-04 14:22:39.188000
MetroPT2,PT2_2,oil_leak,2022-07-11 10:10:18.948000,2022-07-14 10:22:08.046000
MetroPT3,PT3_1,air_leak,2020-04-18 00:00:00,2020-04-18 23:59:00
MetroPT3,PT3_2,air_leak,2020-05-29 23:30:00,2020-05-30 06:00:00
MetroPT3,PT3_3,air_leak,2020-06-05 10:00:00,2020-06-07 14:30:00
MetroPT3,PT3_4,air_leak,2020-07-15 14:30:00,2020-07-15 19:00:00
"""


def load_events():
    ev = pd.read_csv(io.StringIO(EVENTS_CSV))
    for c in ("start", "end"): ev[c] = pd.to_datetime(ev[c], format="mixed").dt.floor("min")
    return ev


# =====================================================================================================================
# STEP 1  -  stream each raw CSV in chunks and aggregate to 1-minute summaries (incl. compressor-cycle signals)
# =====================================================================================================================
def build_minutes(ds):
    out_path = CACHE_DIR / f"minutes_{ds}.csv"
    if out_path.exists():
        print(f"[step 1] {ds}: using cached per-minute file {out_path.name}", flush=True); return
    t0 = time.time(); path = DATA_DIR / FILES[ds]
    use = ["timestamp"] + ANALOG + DIGITAL; parts = []; total = 0
    for ch in pd.read_csv(path, usecols=use, chunksize=1_000_000, dtype={"timestamp": str}):
        for c in use[1:]: ch[c] = pd.to_numeric(ch[c], errors="coerce")
        key = ch["timestamp"].str.slice(0, 16).values          # 'YYYY-MM-DD HH:MM' = the minute bucket (no slow date parsing)
        comp = ch["COMP"].fillna(1).values.astype(np.int8); tp3 = ch["TP3"].values; mc = ch["Motor_current"].values
        pc = np.r_[comp[0], comp[:-1]]; pt = np.r_[tp3[0], tp3[:-1]]; pm = np.r_[mc[0], mc[:-1]]; dtp = np.nan_to_num(tp3 - pt)
        off = (comp == 1) & (pc == 1) & (mc < 1) & (pm < 1)    # compressor off (COMP=1 and motor < 1 A): pressure decay = leak indicator
        ld = (comp == 0) & (pc == 0)                           # compressor loaded (COMP=0)
        g = pd.DataFrame({"key": key}); spec = {"rows": ("key", "size")}
        for c in ANALOG:
            g[c] = ch[c].values; g[c + "__sq"] = ch[c].values ** 2
            spec.update({c + "__sum": (c, "sum"), c + "__sq": (c + "__sq", "sum"), c + "__n": (c, "count"), c + "__min": (c, "min"), c + "__max": (c, "max")})
        for c in DIGITAL: g[c] = ch[c].values; spec.update({c + "__sum": (c, "sum"), c + "__n": (c, "count")})
        cyc = {"ntr": comp != pc, "lstart": (comp == 0) & (pc == 1), "mstart": (mc > 1) & (pm <= 1), "doff_sum": np.where(off, dtp, 0.0), "doff_n": off,
               "dld_sum": np.where(ld, dtp, 0.0), "dld_n": ld, "mcld_sum": np.where(ld, np.nan_to_num(mc), 0.0)}
        for k, v in cyc.items(): g[k] = v; spec[k] = (k, "sum")
        parts.append(g.groupby("key").agg(**spec)); total += len(ch)
        print(f"[step 1] {ds}: {total:,} rows read  {time.time()-t0:.0f}s", flush=True)
    allp = pd.concat(parts); m = allp.groupby(level=0).agg({c: "min" if c.endswith("__min") else "max" if c.endswith("__max") else "sum" for c in allp.columns})
    out = pd.DataFrame(index=m.index); out["rows"] = m["rows"]
    for c in ANALOG:
        n = m[c + "__n"].replace(0, np.nan); mean = m[c + "__sum"] / n
        out[c + "_mean"] = mean; out[c + "_std"] = np.sqrt(np.maximum(m[c + "__sq"] / n - mean ** 2, 0)); out[c + "_min"] = m[c + "__min"]; out[c + "_max"] = m[c + "__max"]
    for c in DIGITAL: out[c + "_mean"] = m[c + "__sum"] / m[c + "__n"].replace(0, np.nan)
    for k in CYCLE_COLS[:-1]: out[k] = m[k]
    out.index = pd.to_datetime(out.index, format="%Y-%m-%d %H:%M"); out.index.name = "minute"
    out.sort_index().to_csv(out_path, float_format="%.6g")
    print(f"[step 1] {ds}: done, {total:,} rows -> {len(out):,} minutes, {time.time()-t0:.0f}s", flush=True)


# =====================================================================================================================
# STEP 2  -  88 past-only features per minute (every rolling window is shifted by one minute: no future information)
# =====================================================================================================================
def normal_mask(index, events_ds):
    """True for minutes outside [start-24h, end+24h] of every failure of this dataset."""
    m = pd.Series(True, index=index)
    for _, r in events_ds.iterrows(): m[(index >= r.start - BUFFER) & (index <= r.end + BUFFER)] = False
    return m


def _robust(x, mask, floor):
    xc = x[mask].dropna(); med = xc.median()
    return med, max(1.4826 * (xc - med).abs().median(), xc.std(), floor)


def build_features(d, normal, sample_seconds):
    """60 baseline + 28 cycle features from a per-minute frame `d` on a full 1-minute index. Scaling statistics come from `normal` minutes only."""
    ser = {}
    for k, c in SCALED.items():
        med, sc = _robust(d[c], normal, 1e-6); ser[k] = ((d[c] - med) / sc).clip(-10, 10)
    for k, c in RAW.items(): ser[k] = d[c]
    ser["LOAD"] = 1 - d["COMP_mean"]
    feats = {}
    for k, s in ser.items():
        s = s.shift(1); m15 = s.rolling(15, min_periods=10).mean(); m60 = s.rolling(60, min_periods=40).mean()
        feats[f"{k}_m15"] = m15; feats[f"{k}_m60"] = m60; feats[f"{k}_sd60"] = s.rolling(60, min_periods=40).std(); feats[f"{k}_d"] = m15 - m60
    c = d[CYCLE_COLS].shift(1); cf = {}
    for w in (15, 60, 180):
        R = c.rolling(w, min_periods=max(8, int(w * 0.6))).sum()
        cf[f"CYtr_{w}"] = R.ntr / w; cf[f"CYls_{w}"] = R.lstart / w; cf[f"CYms_{w}"] = R.mstart / w
        cf[f"CYldrun_{w}"] = R.dld_n / (R.lstart + 1.0)
        cf[f"CYdoff_{w}"] = (R.doff_sum / R.doff_n.where(R.doff_n >= 5)) / sample_seconds     # pressure change/s while motor off (leak decay)
        cf[f"CYdld_{w}"] = (R.dld_sum / R.dld_n.where(R.dld_n >= 5)) / sample_seconds         # pressure change/s while loaded
        cf[f"CYmcld_{w}"] = R.mcld_sum / R.dld_n.where(R.dld_n >= 5)                           # motor current while loaded
        cf[f"CYoff_{w}"] = R.doff_n / R.rows.where(R.rows > 0)                                 # fraction of time motor off
    for k in ("CYls", "CYdoff", "CYdld", "CYmcld"): cf[f"{k}_d"] = cf[f"{k}_15"] - cf[f"{k}_60"]
    cf = pd.DataFrame(cf)
    for col in cf.columns:
        med, sc = _robust(cf[col], normal, 1e-9); cf[col] = ((cf[col] - med) / sc).clip(-10, 10).fillna(0.0)
    return pd.concat([pd.DataFrame(feats), cf], axis=1)


def make_dataset(ev):
    """Feature matrix X and per-minute metadata M for all three datasets. y=1 inside a reported failure interval; negatives = normal minutes only."""
    Xs, metas = [], []
    for ds in DATASETS:
        build_minutes(ds)
        d = pd.read_csv(CACHE_DIR / f"minutes_{ds}.csv", parse_dates=["minute"], index_col="minute")
        idx = pd.date_range(d.index.min(), d.index.max(), freq="min"); d = d.reindex(idx); e = ev[ev.dataset == ds]
        normal = normal_mask(idx, e); F = build_features(d, normal, SAMPLE_SECONDS[ds])
        evid = pd.Series("", index=idx); near = pd.Series("", index=idx); neard = pd.Series(np.inf, index=idx)
        for _, r in e.iterrows():
            a = (idx - r.start).total_seconds() / 60; b = (idx - r.end).total_seconds() / 60; inside = (a >= 0) & (b <= 0)
            evid[inside] = r.event_id
            dist = np.where(inside, 0, np.minimum(np.abs(a), np.abs(b))); zone = (a >= -4 * 1440) & (b <= 4 * 1440)
            upd = zone & (dist < neard.values); near[upd] = r.event_id; neard[upd] = dist[upd]      # nearest event within +-4 days
        y = (evid != "").astype(int); keep = F.notna().all(axis=1) & (normal | (y == 1))
        metas.append(pd.DataFrame({"ds": ds, "ts": idx, "y": y.values, "event": evid.values, "near": near.values, "normal": normal.values})[keep.values])
        Xs.append(F[keep].values.astype(np.float32))
        print(f"[step 2] {ds}: {int(keep.sum()):,} usable minutes, {int(y[keep].sum()):,} failure minutes", flush=True)
    X = np.vstack(Xs); M = pd.concat(metas, ignore_index=True)
    print(f"[step 2] feature matrix {X.shape[0]:,} minutes x {X.shape[1]} features", flush=True)
    return X, M


# =====================================================================================================================
# STEP 3  -  detector: class-balanced, L2-regularised logistic regression (Newton steps, numpy only)
# =====================================================================================================================
def fit_lr(A, y, w, lam, iters=12):
    """Weighted logistic regression. Last column of A must be the intercept (not penalised)."""
    n, p = A.shape; b = np.zeros(p); reg = np.full(p, lam); reg[-1] = 0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30))); g = A.T @ (w * (pr - y)) + reg * b
        H = (A * (w * pr * (1 - pr))[:, None]).T @ A + np.diag(reg) + 1e-6 * np.eye(p); st = np.linalg.solve(H, g); b -= st
        if np.abs(st).max() < 1e-4: break
    return b


def fit_detector(X, M, tr):
    """Train on row indices `tr` (every 3rd normal minute + all failure minutes)."""
    y = M.y.values[tr]; neg = tr[y == 0][::3]; pos = tr[y == 1]; tr = np.sort(np.concatenate([neg, pos])); y = M.y.values[tr].astype(float)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    w = np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0); w = w * len(w) / w.sum()
    b = fit_lr(np.hstack([np.clip((X[tr] - mu) / sd, -8, 8), np.ones((len(tr), 1))]), y, w, LAM)
    return b, mu, sd


def score_detector(X, model, idx):
    b, mu, sd = model
    return 1 / (1 + np.exp(-np.clip(np.hstack([np.clip((X[idx] - mu) / sd, -8, 8), np.ones((len(idx), 1))]) @ b, -30, 30)))


# =====================================================================================================================
# STEP 4  -  causal per-event calibration + metrics
# For each held-out event the 5-min smoothed score is converted to a percentile of that event's own NORMAL behaviour measured BEFORE the failure,
# and the alarm threshold is set at a false-positive rate `alpha` on that baseline. Metrics use the failure minutes plus normal minutes AFTER the
# failure (never used for calibration), so the false-positive rate is really measured. Event detected = >= 10 consecutive alarmed minutes.
# =====================================================================================================================
def max_run(ts, alarm):
    """Longest run of consecutive alarmed minutes, and the start time of the first run of >= 10 minutes."""
    best = cur = 0; prev = None; first = None; start = None
    for t, a in zip(ts, alarm):
        if a and prev is not None and cur > 0 and (t - prev) == np.timedelta64(1, "m"): cur += 1
        elif a: cur = 1; start = t
        else: cur = 0
        if cur >= 10 and first is None: first = start
        best = max(best, cur); prev = t
    return best, first


def smooth5(g, col):
    """5-minute past-only moving average of a score column on a regular minute grid (g needs a `ts` column)."""
    s = g.set_index("ts")[col].reindex(pd.date_range(g.ts.min(), g.ts.max(), freq="min"))
    return s.rolling(5, min_periods=1).mean().reindex(g.ts).values


def make_fold(M, idx, scores, r):
    """Turn raw scores of one held-out event into the calibrated fold (g, r): smoothed score `s` and its percentile `pc` w.r.t. the pre-failure normal baseline."""
    g = M.iloc[idx].copy(); g["p"] = scores; g = g.sort_values("ts"); g["s"] = smooth5(g, "p")
    ref = np.sort(g[(g.y == 0) & (g.ts < r.start)].s.values); g["pc"] = np.searchsorted(ref, g.s.values, side="right") / len(ref)
    return g, r


def evaluate(folds, subset, alpha, per=None):
    tp = fn = fp = tn = det = 0
    for e in subset:
        g, r = folds[e]; thr = np.quantile(g[(g.y == 0) & (g.ts < r.start)].pc.values, 1 - alpha)
        gf = g[g.y == 1]; pf = gf.pc.values > thr; tp += int(pf.sum()); fn += int((~pf).sum())
        run, first = max_run(gf.ts.values, pf); det += run >= 10
        post = g[(g.y == 0) & (g.ts > r.end)].pc.values
        if len(post): fp += int((post > thr).sum()); tn += int((post <= thr).sum())
        if per is not None:
            per.append({"event": e, "failure_min": len(gf), "recall_%": round(100 * float(pf.mean()), 1), "detected": "YES" if run >= 10 else "no",
                        "first_alarm_delay_min": (round(float((first - r.start).total_seconds() / 60)) if first is not None else None),
                        "post_failure_normal_min": len(post), "false_alarm_rate_%": (round(100 * float((post > thr).mean()), 2) if len(post) else None)})
    rc = tp / (tp + fn); pr = tp / max(tp + fp, 1); fpr = fp / max(fp + tn, 1)
    return {"alpha": alpha, "accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc), "false_alarm_rate": fpr,
            "precision_at_4pct_prevalence": 0.04 * rc / (0.04 * rc + 0.96 * fpr), "events_detected": f"{det}/{len(subset)}"}


def print_report(folds, subset, title):
    """Print every metric to the console: headline table at the 1% false-alarm target, sensitivity to the target, and per-event results."""
    rows = [evaluate(folds, subset, a) for a in ALPHAS]; R = pd.DataFrame(rows)
    h = rows[0]
    print("\n" + "=" * 78); print(f"RESULTS  -  {title}"); print("=" * 78)
    print(f"Events evaluated        : {len(subset)}  ({', '.join(subset)})")
    print(f"Target false-alarm rate : 1%   (threshold calibrated only on normal data from BEFORE each failure)\n")
    print(f"  Accuracy                      : {100*h['accuracy']:6.1f} %")
    print(f"  Precision                     : {100*h['precision']:6.1f} %")
    print(f"  Recall                        : {100*h['recall']:6.1f} %")
    print(f"  F1-score                      : {100*h['f1']:6.1f} %")
    print(f"  Failures detected             : {h['events_detected']:>6}")
    print(f"  Measured false-alarm rate     : {100*h['false_alarm_rate']:6.2f} %")
    print(f"  Precision at 4% failure rate  : {100*h['precision_at_4pct_prevalence']:6.1f} %   (precision if only 4% of minutes were failures)")
    for c in ("accuracy", "precision", "recall", "f1", "false_alarm_rate", "precision_at_4pct_prevalence"): R[c] = (100 * R[c]).round(2)
    print("\nSensitivity to the false-alarm target (all values in %):"); print(R.to_string(index=False))
    per = []; evaluate(folds, subset, 0.01, per)
    print("\nPer-event results at the 1% target:"); print(pd.DataFrame(per).to_string(index=False)); print("=" * 78)


# =====================================================================================================================
# EXPERIMENT 3  -  leave-one-DATASET-out: train on two datasets, test on the third (a different compressor), for each of the three datasets.
# The held-out dataset contributes nothing to training. Same causal per-event calibration and metrics as the other experiments (all 9 failures).
# =====================================================================================================================
def run_lodo(X, M, ev):
    folds = {}
    for ds in DATASETS:
        t0 = time.time(); tr = np.where((M.ds != ds).values)[0]; model = fit_detector(X, M, tr)
        te = np.where(((M.ds == ds) & (M.near != "")).values)[0]; p = score_detector(X, model, te); G = M.iloc[te].copy(); G["p"] = p
        for _, r in ev[ev.dataset == ds].iterrows():
            sel = np.where((G.near == r.event_id).values)[0]
            folds[r.event_id] = make_fold(M, te[sel], p[sel], r)
        print(f"[step 3] train on {[d for d in DATASETS if d != ds]} -> test on {ds}: train {len(tr):,} minutes, test {len(te):,} minutes  {time.time()-t0:.0f}s", flush=True)
    return folds


if __name__ == "__main__":
    T0 = time.time(); ev = load_events(); X, M = make_dataset(ev)
    EVENTS = list(ev.event_id)                                   # all 9 failures, each scored by a model that never saw its dataset
    folds = run_lodo(X, M, ev)
    print_report(folds, EVENTS, "EXPERIMENT 3: train on two datasets, test on the third (leave-one-dataset-out)")
    print(f"Total run time: {time.time()-T0:.0f} s")
