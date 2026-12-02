"""MetroPT failure DETECTION - train on MetroPT-1 + MetroPT-2, test ONLY on MetroPT3_documented_failures_removed.csv.
Standalone script: raw csv files -> per-minute summaries -> 88 consistent + 8 artifact-channel features (96) -> SACG sensor-artifact gate masks the 8 features
inside label-free suspect episodes -> logistic-regression detector -> causal per-window calibration -> metrics printed to the console.
The test file has (almost) all documented failure minutes removed, so the number that matters is the false-alarm rate on healthy data.

Usage:   python codes/train_two_test_failures_removed.py
Needs:   Python 3.9+, numpy, pandas.
Data:    <repo>/datasets (or set METROPT_DIR): dataset_train.csv, MetroPT2.csv, MetroPT3_documented_failures_removed.csv
         (MetroPT3(AirCompressor).csv is NOT used by this script).
Cache:   per-minute summaries and SACG scans are cached in <data folder>/metropt_work; delete that folder if you change an input csv.
"""
import os, io, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

# =====================================================================================================================
# CONFIGURATION  -  only DATA_DIR needs to point at the folder that holds the three raw MetroPT csv files.
# =====================================================================================================================
DATA_DIR = Path(r"C:\Users\ramch\Downloads\ML metro files\datasets")
CACHE_DIR = Path(os.environ.get("METROPT_WORK", str(DATA_DIR / "metropt_work"))) / "minutes"   # per-minute summaries are cached here (speeds up re-runs)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FILES = {"MetroPT1": "dataset_train.csv", "MetroPT2": "MetroPT2.csv", "MetroPT3": "MetroPT3_documented_failures_removed.csv"}
DATASETS = list(FILES)
TRAIN_DS = ["MetroPT1", "MetroPT2"]    # used ONLY for training
TEST_DS = ["MetroPT3"]                 # the failures-removed file: used ONLY for testing
TAG = {"MetroPT1": "MetroPT1", "MetroPT2": "MetroPT2", "MetroPT3": "MetroPT3_failures_removed"}   # cache names (new tag so the cache of the ORIGINAL MetroPT3 file is never reused)
SAMPLE_SECONDS = {"MetroPT1": 1.0, "MetroPT2": 1.0, "MetroPT3": 10.0}   # the MetroPT-3 file is sampled every 10 s
BUFFER = pd.Timedelta("24h")    # normal data excludes [start-24h, end+24h] around every failure
LAM = 3000                      # L2 strength of the logistic regression

# Channels with consistent meaning across datasets. NOT used: Flowmeter, Pressure_switch, Oil_level, Caudal_impulses
# (MetroPT-2 logging artifact / constant in MetroPT-1) and Reservoirs (inconsistent scale).
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS"]
SCALED = {"TP2": "TP2_mean", "TP3": "TP3_mean", "H1": "H1_mean", "DVp": "DV_pressure_mean", "OilT": "Oil_temperature_mean",
          "MC": "Motor_current_mean", "TP3sd": "TP3_std", "MCsd": "Motor_current_std", "TP3min": "TP3_min", "TP3max": "TP3_max"}
RAW = {"DVe": "DV_eletric_mean", "MPG": "MPG_mean", "LPS": "LPS_mean", "TOW": "Towers_mean"}
SUSP = ["Flowmeter", "Pressure_switch", "Oil_level", "Caudal_impulses"]   # the four channels with the MetroPT-2 artifact (8 features of these are masked by SACG inside suspect episodes)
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
    out_path = CACHE_DIR / f"minutes_ext_{TAG[ds]}.csv"
    if out_path.exists():
        print(f"[step 1] {ds}: using cached per-minute file {out_path.name}", flush=True); return
    t0 = time.time(); path = DATA_DIR / FILES[ds]
    susp = [c for c in SUSP if c in pd.read_csv(path, nrows=0).columns]; use = ["timestamp"] + ANALOG + DIGITAL + susp; parts = []; total = 0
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
        for c in DIGITAL + susp: g[c] = ch[c].values; spec.update({c + "__sum": (c, "sum"), c + "__n": (c, "count")})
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
    for c in DIGITAL + susp: out[c + "_mean"] = m[c + "__sum"] / m[c + "__n"].replace(0, np.nan)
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
        d = pd.read_csv(CACHE_DIR / f"minutes_ext_{TAG[ds]}.csv", parse_dates=["minute"], index_col="minute")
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


# =====================================================================================================================
# SACG  -  the gate (label-free). Reference = first REF_DAYS days of each raw stream.
# =====================================================================================================================
RAW_FILES_CH = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current", "Flowmeter", "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
CH = RAW_FILES_CH
P_EXTREME, K_MIN, REF_DAYS, QUIET_THETA = 1e-4, 3, 7, 0.01
SCAN_DIR = CACHE_DIR.parent / "sacg_cache"; SCAN_DIR.mkdir(parents=True, exist_ok=True)


def _num(df, chs):
    return np.stack([pd.to_numeric(df[c], errors="coerce").values.astype(np.float64) if c in df.columns else np.zeros(len(df)) for c in chs], 1)


def fit_reference(ref, chs=CH, p=P_EXTREME):
    """Per-channel extreme-jump thresholds (99.99th percentile of one-step changes) + library of normal multi-channel switching patterns, from a reference period."""
    X = _num(ref, chs); D = np.abs(np.diff(X, axis=0)); D = np.nan_to_num(D, nan=0.0)
    theta = np.array([np.quantile(D[:, j], 1 - p) for j in range(len(chs))])
    S = np.sign(np.diff(X, axis=0)); ext = (D > theta) & np.isfinite(D); K = ext.sum(1); lib = set()
    for i in np.where(K >= 2)[0]: lib.add(frozenset((int(j), int(S[i, j])) for j in np.where(ext[i])[0]))
    return dict(theta=theta, library=lib, chs=list(chs), n_ref=len(X))


def scan_chunk(model, df, prev_row=None, k_min=K_MIN):
    """Flags = samples with >= k_min jumping channels whose pattern is NOT contained in a normal-switching library pattern."""
    X = _num(df, model["chs"])
    if prev_row is not None: X = np.vstack([prev_row, X]); off = 1
    else: off = 0
    Dl = np.diff(X, axis=0); D = np.nan_to_num(np.abs(Dl), nan=0.0); S = np.sign(np.nan_to_num(Dl, nan=0.0)); ext = (D > model["theta"])
    K = ext.sum(1); cand = np.where(K >= k_min)[0]; flags = []; n_lib_hit = 0
    for i in cand:
        pat = frozenset((int(j), int(S[i, j])) for j in np.where(ext[i])[0])
        if any(pat <= L for L in model["library"]): n_lib_hit += 1; continue
        flags.append((i + (0 if off else 1), pat))
    return flags, dict(n_k3=len(cand), n_normal_switching=n_lib_hit, n_k2=int((K >= 2).sum()))


def episodes(flags, theta, chs=CH, max_open_days=7, min_quiet=2):
    """Episode OPENS on a flag where >= min_quiet 'quiet' channels (never/rarely changing in the reference) jump together, CLOSES on a mirror-image flag."""
    quiet = {c for c, t in zip(chs, theta) if t <= QUIET_THETA}; isolated, inreg = [], 0; cur = None; eps = []
    parse = lambda p: [(x[:-1], 1 if x[-1] == "+" else -1) for x in p.split(";")]
    for _, f in flags.sort_values("ts").iterrows():
        pat = parse(f.pattern); q = {(c, s) for c, s in pat if c in quiet}
        if cur is not None and (f.ts - cur["open"]).total_seconds() > max_open_days * 86400: eps.append(dict(open=cur["open"], close=pd.NaT, quiet=cur["quiet"])); cur = None
        if cur is None:
            if len(q) >= min_quiet: cur = dict(open=f.ts, quiet=q)
            else: isolated.append(f)
        else:
            if sum(1 for (c, s) in q if (c, -s) in cur["quiet"]) >= 2: eps.append(dict(open=cur["open"], close=f.ts, quiet=cur["quiet"])); cur = None
            else: inreg += 1
    if cur is not None: eps.append(dict(open=cur["open"], close=pd.NaT, quiet=cur["quiet"]))
    return eps, isolated, inreg


def run_gate(ds, ref_start_day=0):
    """Fit the reference and scan the whole raw stream of dataset `ds`. Cached in SCAN_DIR."""
    cf = SCAN_DIR / f"{TAG[ds]}_ref{ref_start_day}d.json"
    if cf.exists():
        c = json.load(open(cf)); F = pd.DataFrame(c["flags"], columns=["ts", "K", "pattern"]); F["ts"] = pd.to_datetime(F["ts"]); c["flags"] = F; return c
    t0 = time.time(); path = DATA_DIR / FILES[ds]; USE = [c for c in CH if c in pd.read_csv(path, nrows=0).columns]; per_day = int(86400 / SAMPLE_SECONDS[ds]); kw = dict(usecols=["timestamp"] + USE)
    ref = pd.read_csv(path, nrows=REF_DAYS * per_day, **kw); model = fit_reference(ref)
    rows = []; tot = dict(n_k3=0, n_normal_switching=0, n_k2=0, samples=0, gap_skips=0); prev = None; prev_ts = None
    for ch in pd.read_csv(path, chunksize=1_000_000, dtype={"timestamp": str}, **kw):
        flags, st = scan_chunk(model, ch, prev); X = _num(ch, CH)
        for k in ("n_k3", "n_normal_switching", "n_k2"): tot[k] += st[k]
        tot["samples"] += len(ch)
        for i, pat in flags:
            ts = pd.Timestamp(ch.timestamp.iloc[i]); pts = pd.Timestamp(ch.timestamp.iloc[i - 1]) if i > 0 else prev_ts
            if pts is not None and (ts - pts).total_seconds() > 5 * SAMPLE_SECONDS[ds]: tot["gap_skips"] += 1; continue
            rows.append((str(ts), len(pat), ";".join(f"{CH[j]}{'+' if s > 0 else '-'}" for j, s in sorted(pat))))
        prev = X[-1]; prev_ts = pd.Timestamp(ch.timestamp.iloc[-1])
    print(f"[gate] {ds}: scanned {tot['samples']:,} raw samples, {len(rows)} flags, {time.time()-t0:.0f}s", flush=True)
    out = dict(theta=[float(x) for x in model["theta"]], flags=rows, **tot); json.dump(out, open(cf, "w"))
    F = pd.DataFrame(rows, columns=["ts", "K", "pattern"]); F["ts"] = pd.to_datetime(F["ts"]); out["flags"] = F; return out


# =====================================================================================================================
# PART 2  -  integration with the failure detector (causal per-window calibration, alpha = 1%)
#   96 features = 88 consistent features + 8 features of the 4 suspicious channels; inside SACG suspect episodes those 8 are replaced by the non-suspect
#   mean of the same dataset (no one has to name the columns). Trained on MetroPT-1 + MetroPT-2 only, tested only on the failures-removed MetroPT-3 file.
# =====================================================================================================================
def suspicious_block(M):
    """8 past-only features (15- and 60-minute means) of Flowmeter, Pressure_switch, Oil_level, Caudal_impulses for every row of M (zeros where a channel does not exist)."""
    parts = []
    for ds in DATASETS:
        d = pd.read_csv(CACHE_DIR / f"minutes_ext_{TAG[ds]}.csv", parse_dates=["minute"], index_col="minute"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="min")); F = {}
        for c in [s + "_mean" for s in SUSP]:
            s = (d[c] / 20.0 if c.startswith("Flow") else d[c]) if c in d.columns else pd.Series(0.0, index=d.index); s = s.shift(1)
            F[c + "_m15"] = s.rolling(15, min_periods=10).mean(); F[c + "_m60"] = s.rolling(60, min_periods=40).mean()
        parts.append(pd.DataFrame(F).reindex(M[M.ds == ds].ts.values).fillna(0.0).values)
    return np.vstack(parts).astype(np.float32)


def suspect_rows(M):
    """Rows of M inside SACG suspect episodes (found label-free in the raw streams; opening needs >= 3 quiet channels)."""
    suspect = np.zeros(len(M), bool); found = []
    for ds in DATASETS:
        r = run_gate(ds)
        if not len(r["flags"]): continue
        eps, _, _ = episodes(r["flags"], r["theta"], min_quiet=3)
        for e in eps:
            end = e["close"] if pd.notna(e["close"]) else pd.Timestamp("2100-01-01"); suspect |= ((M.ds == ds) & (M.ts >= e["open"]) & (M.ts <= end)).values; found.append((ds, str(e["open"]), str(e["close"])))
    return suspect, found


def train_scores(X, M, tr_idx, te_idx):
    y = M.y.values[tr_idx]; tr = np.sort(np.concatenate([tr_idx[y == 0][::3], tr_idx[y == 1]])); yt = M.y.values[tr].astype(float)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; w = np.where(yt == 1, (yt == 0).sum() / (yt == 1).sum(), 1.0); w = w * len(w) / w.sum()
    b = fit_lr(np.hstack([np.clip((X[tr] - mu) / sd, -8, 8), np.ones((len(tr), 1))]), yt, w, LAM, iters=10)
    return 1 / (1 + np.exp(-np.clip(np.hstack([np.clip((X[te_idx] - mu) / sd, -8, 8), np.ones((len(te_idx), 1))]) @ b, -30, 30)))


def judge(g, r, alpha=0.01):
    g = g.sort_values("ts").copy(); g["s"] = smooth5(g, "p"); prem = (g.y == 0) & (g.ts < r.start)
    if prem.sum() < 100: return None                                   # no healthy data before this window -> cannot calibrate
    pre = np.sort(g[prem].s.values); g["pc"] = np.searchsorted(pre, g.s.values, side="right") / len(pre)
    thr = np.quantile(g[prem].pc.values, 1 - alpha); gf = g[g.y == 1]; pf = gf.pc.values > thr; pp = g[(g.y == 0) & (g.ts > r.end)]; post = pp.pc.values
    return dict(n_fail_minutes=len(gf), n_pre=int(prem.sum()), n_post=len(post), detected=bool(len(gf) and max_run(gf.ts.values, pf)[0] >= 10), frac=float(pf.mean()) if len(gf) else float("nan"),
                tp=int(pf.sum()), fn=int((~pf).sum()), fp=int((post > thr).sum()) if len(post) else 0, tn=int((post <= thr).sum()) if len(post) else 0,
                post_longest_alarm_run=int(max_run(pp.ts.values, post > thr)[0]) if len(post) else 0)


def make_systems(X0, A8, M, suspect):
    """Returns the 96-feature matrix with the 8 artifact-channel features masked (system D) inside SACG suspect episodes."""
    X96m = np.hstack([X0, A8])
    for ds in DATASETS:
        ok = (M.ds == ds).values & ~suspect; bad = (M.ds == ds).values & suspect
        if bad.any(): X96m[bad, 88:] = X96m[ok, 88:].mean(0)
    return X96m


def run_failures_removed_test(X0, A8, M, ev, suspect, found):
    ALPHAS = (0.01, 0.02, 0.03, 0.05)
    print("\n" + "=" * 100); print("EXPERIMENT: SACG gate-masked detector, trained on MetroPT1 + MetroPT2, tested ONLY on MetroPT3_documented_failures_removed.csv"); print("=" * 100)
    print("Step 1  SACG scans the raw streams WITHOUT labels (reference = first 7 days) and finds suspect episodes:"); [print("        ", f) for f in found]
    print(f"        rows inside suspect episodes: {int(suspect.sum()):,} of {len(M):,}  -> inside them the 8 features of the 4 artifact channels are replaced by that dataset's non-suspect mean")
    print("Step 2  detector = class-balanced logistic regression on 88 consistent + 8 masked artifact-channel features (96), trained ONLY on MetroPT1 + MetroPT2")
    print("Step 3  causal per-window calibration at a false-alarm target alpha (threshold from the healthy data BEFORE each documented window; the failures themselves were removed from the test file)\n")
    X96m = make_systems(X0, A8, M, suspect); folds = []
    for ds in TEST_DS:
        t0 = time.time(); tr = np.where(M.ds.isin(TRAIN_DS).values)[0]; te = np.where(((M.ds == ds) & (M.near != "")).values)[0]
        p = train_scores(X96m, M, tr, te); G = M.iloc[te].copy(); G["p"] = p; n_in = int(((M.ds == ds) & (M.y == 1)).sum())
        for _, r in ev[ev.dataset == ds].iterrows(): folds.append((ds, r, G[(G.near == r.event_id).values]))
        print(f"[exp] train on {TRAIN_DS} ({len(tr):,} minutes, {int(M.y.values[tr].sum()):,} failure minutes) -> test on {ds} ({int((M.ds == ds).sum()):,} usable minutes; {n_in:,} usable minutes still lie inside the documented failure windows)  {time.time()-t0:.0f}s", flush=True)

    def metrics(items, alpha):
        res = [judge(g, r, alpha) for _, r, g in items]; ok = [x for x in res if x is not None]
        tp, fn, fp, tn = (sum(x[k] for x in ok) for k in ("tp", "fn", "fp", "tn")); rc = tp / max(tp + fn, 1); pr = tp / max(tp + fp, 1); fpr = fp / max(fp + tn, 1)
        return dict(failure_minutes_left=tp + fn, tp=tp, fn=fn, fp=fp, tn=tn, recall=100 * rc, precision=100 * pr, false_alarm_rate=100 * fpr, accuracy=100 * (tp + tn) / max(tp + tn + fp + fn, 1),
                    detected=sum(x["detected"] for x in ok), n=len(ok)), res
    h, res1 = metrics(folds, 0.01)
    print("\n" + "=" * 78); print("RESULTS  -  train MetroPT1 + MetroPT2 / test MetroPT3 with the documented failures removed (1% false-alarm target)"); print("=" * 78)
    print(f"  Documented windows in the test file            : {h['n']}")
    print(f"  Failure minutes still present (scorable)       : {h['failure_minutes_left']:,}   <- the removed file keeps only fragments of the windows")
    print(f"  Healthy minutes judged after the windows       : {h['fp'] + h['tn']:,}")
    print(f"  Alarmed healthy minutes (false alarms)         : {h['fp']:,}   = {h['false_alarm_rate']:.2f} %   (target was 1%)")
    print(f"  Failure minutes alarmed (true positives)       : {h['tp']:,} of {h['failure_minutes_left']:,}   = {h['recall']:.1f} %")
    print(f"  Windows 'detected' (>= 10 consecutive minutes) : {h['detected']}/{h['n']}")
    print(f"  Accuracy on the minutes judged                 : {h['accuracy']:.1f} %")
    rows = []
    for a in ALPHAS: m, _ = metrics(folds, a); rows.append({"alpha": a, "failure_min_left": m["failure_minutes_left"], "alarmed_failure_min": m["tp"], "false_alarms": m["fp"], "healthy_min": m["fp"] + m["tn"], "false_alarm_rate_%": round(m["false_alarm_rate"], 2), "windows_detected": f"{m['detected']}/{m['n']}"})
    print("\nSensitivity to the false-alarm target:"); print(pd.DataFrame(rows).to_string(index=False))
    per = []
    for (ds, r, g), x in zip(folds, res1):
        if x is None: per.append({"window": r.event_id, "note": "no healthy data before it -> cannot calibrate"}); continue
        per.append({"window": r.event_id, "failure_min_left": x["n_fail_minutes"], "alarmed_%_of_them": None if not x["n_fail_minutes"] else round(100 * x["frac"], 1), "detected": "YES" if x["detected"] else "no",
                    "healthy_min_after": x["n_post"], "false_alarm_rate_%": round(100 * x["fp"] / (x["fp"] + x["tn"]), 2) if x["fp"] + x["tn"] else None, "longest_false_alarm_run_min": x["post_longest_alarm_run"]})
    print("\nPer documented window (1% target):"); print(pd.DataFrame(per).to_string(index=False)); print("=" * 78)
    print("Caveats: (1) the test file has (almost) no failure minutes left, so recall / precision / F1 are not meaningful - the number that matters here is the false-alarm rate on healthy data and whether any")
    print("window is flagged; (2) the 24 h before/after each window is excluded from 'healthy' by the original logic; (3) the masked value is the mean of that dataset's non-suspect rows (not strictly causal);")
    print("(4) a rate near the 1% target on healthy data means the detector stays quiet when there is no failure; far above it would mean it fires on normal MetroPT-3 behaviour (dataset shift).")


def run_full_healthy_evaluation(X0, A8, M, suspect, alpha=0.01, calibration_fraction=0.20):
    """
    Additional full-test healthy evaluation.

    Scores every usable MetroPT-3 minute, then defines eligible healthy minutes as
    y == 0 and normal == True (the existing 24-hour event buffer and missing-feature
    filters have already been applied by make_dataset). The earliest fraction of
    eligible healthy minutes is used ONLY for threshold calibration; later eligible
    healthy minutes are used for the false-alarm evaluation.

    This is deliberately separate from the original per-event evaluation above.
    """
    print("\n" + "=" * 100)
    print("ADDITIONAL EVALUATION: FULL ELIGIBLE HEALTHY METROPT-3 TEST PERIOD")
    print("=" * 100)

    X96m = make_systems(X0, A8, M, suspect)
    tr = np.where(M.ds.isin(TRAIN_DS).values)[0]
    te = np.where((M.ds == "MetroPT3").values)[0]
    if len(te) == 0:
        print("No usable MetroPT-3 test minutes found.")
        return

    # Train only on MetroPT-1 + MetroPT-2; score every usable MetroPT-3 minute.
    p = train_scores(X96m, M, tr, te)
    G = M.iloc[te].copy().sort_values("ts")
    G["p"] = p[np.argsort(M.iloc[te]["ts"].values)]
    G["s"] = smooth5(G, "p")

    # These are the healthy records under the script's documented labeling rule:
    # outside every failure +/- 24-hour buffer, with all required features present.
    healthy = G[(G["y"] == 0) & G["normal"].astype(bool) & G["s"].notna()].copy()
    residual_failure = int((G["y"] == 1).sum())
    n_healthy = len(healthy)
    n_cal = int(np.floor(n_healthy * calibration_fraction))

    if n_cal < 100 or n_cal >= n_healthy:
        print(f"Not enough eligible healthy minutes for a separate calibration/evaluation split: {n_healthy:,} healthy minutes; {n_cal:,} calibration minutes.")
        return

    # Chronological holdout: earliest healthy minutes calibrate the threshold;
    # all later eligible healthy minutes are evaluated.
    healthy = healthy.sort_values("ts")
    calibration = healthy.iloc[:n_cal].copy()
    evaluation = healthy.iloc[n_cal:].copy()
    threshold = float(np.quantile(calibration["s"].values, 1.0 - alpha))
    evaluation["alarm"] = evaluation["s"] > threshold

    n_eval = len(evaluation)
    false_alarms = int(evaluation["alarm"].sum())
    true_negatives = n_eval - false_alarms
    far = 100.0 * false_alarms / max(n_eval, 1)
    specificity = 100.0 * true_negatives / max(n_eval, 1)

    print(f"Total usable MetroPT-3 test minutes       : {len(G):,}")
    print(f"Residual minutes inside documented events: {residual_failure:,}")
    print(f"Eligible healthy minutes (after existing filters): {n_healthy:,}")
    print(f"Healthy minutes used for threshold calibration ({calibration_fraction:.0%}): {len(calibration):,}")
    print(f"Healthy minutes evaluated (remaining {1-calibration_fraction:.0%}): {n_eval:,}")
    print(f"Calibration threshold (score, alpha={alpha:.1%}): {threshold:.8f}")
    print(f"False-alarm minutes                     : {false_alarms:,}")
    print(f"True-negative minutes                   : {true_negatives:,}")
    print(f"Full-period healthy false-alarm rate    : {far:.2f}%")
    print(f"Healthy specificity                     : {specificity:.2f}%")

    # Save an auditable summary and the individual evaluated healthy-minute scores.
    summary = {
        "test_dataset": "MetroPT3",
        "usable_test_minutes": int(len(G)),
        "residual_documented_failure_minutes": residual_failure,
        "eligible_healthy_minutes": int(n_healthy),
        "calibration_healthy_minutes": int(len(calibration)),
        "evaluated_healthy_minutes": int(n_eval),
        "alpha_target": float(alpha),
        "calibration_fraction": float(calibration_fraction),
        "score_threshold": threshold,
        "false_alarm_minutes": false_alarms,
        "true_negative_minutes": int(true_negatives),
        "false_alarm_rate_percent": far,
        "healthy_specificity_percent": specificity,
    }
    pd.DataFrame([summary]).to_csv(DATA_DIR / "metropt3_full_healthy_eval_summary.csv", index=False)
    evaluation[["ts", "s", "alarm"]].rename(columns={"s": "smoothed_score"}).to_csv(
        DATA_DIR / "metropt3_full_healthy_eval_predictions.csv", index=False
    )
    print("Saved: metropt3_full_healthy_eval_summary.csv")
    print("Saved: metropt3_full_healthy_eval_predictions.csv")
    print("Note: calibration minutes are not counted in the false-alarm denominator; the evaluation is chronological and uses only later healthy minutes.")
    print("Note: 'healthy' means eligible under the script's documented-event +/-24-hour exclusion rule, not independently verified fault-free operation.")
    print("=" * 100)


def main():
    T0 = time.time(); ev = load_events(); X0, M = make_dataset(ev); A8 = suspicious_block(M); suspect, found = suspect_rows(M)
    run_failures_removed_test(X0, A8, M, ev, suspect, found)
    run_full_healthy_evaluation(X0, A8, M, suspect, alpha=0.01, calibration_fraction=0.20)
    print(f"\nTotal run time: {time.time()-T0:.0f} s")


if __name__ == "__main__":
    main()
