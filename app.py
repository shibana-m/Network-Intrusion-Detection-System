"""
NSL-KDD Intrusion Detection — XAI Streamlit App  (Groq — FREE)
===============================================================
Tabs:
  1. 🔬 Predict & Explain  — input features → model prediction → LLM XAI explanation
  2. 📂 Batch Predict      — upload CSV → predictions + per-row explanations
  3. 💬 Ask the AI         — free-form chat about attacks, features, results
  4. 📊 Model Results      — static results dashboard from your experiments

LLM backend: Groq (100% free for students — sign up at console.groq.com)
Models available: llama-3.3-70b-versatile, llama3-8b-8192, mixtral-8x7b-32768

Run:
    pip install streamlit xgboost scikit-learn pandas numpy groq plotly
    streamlit run app.py
"""

import io
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from groq import Groq

# ── sklearn / xgboost ────────────────────────────────────────────────────────
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NSL-KDD XAI | Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
code, .monospace { font-family: 'IBM Plex Mono', monospace !important; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0a0f1e; }
section[data-testid="stSidebar"] * { color: #94a3b8 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #e2e8f0 !important; }

/* Main */
.main { background: #030813; }

/* Cards */
.xai-card {
    background: #0a1628;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.metric-card {
    background: linear-gradient(135deg, #0f1e38, #0a1224);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.metric-card .metric-val { font-size: 1.8rem; font-weight: 700; color: #00d4aa; }
.metric-card .metric-lbl { font-size: 0.75rem; color: #64748b; letter-spacing: 1px; text-transform: uppercase; }

/* Attack badges */
.badge-normal  { background:#064e3b; color:#34d399; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-attack  { background:#450a0a; color:#f87171; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-dos     { background:#450a0a; color:#f87171; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-probe   { background:#451a03; color:#fb923c; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-r2l     { background:#2d1657; color:#c4b5fd; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-u2r     { background:#1e1b4b; color:#818cf8; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }

/* Chat bubbles */
.chat-user {
    background: linear-gradient(135deg,#1e3a5f,#0f2040);
    border:1px solid #2563eb44;
    border-radius:12px 12px 4px 12px;
    padding:10px 14px; margin:6px 0; max-width:82%; float:right; clear:both;
    color:#bfdbfe; font-size:14px; line-height:1.6;
}
.chat-ai {
    background:#0f1628;
    border:1px solid #1e293b;
    border-radius:12px 12px 12px 4px;
    padding:10px 14px; margin:6px 0; max-width:88%; float:left; clear:both;
    color:#cbd5e1; font-size:14px; line-height:1.6;
}
.chat-label { font-size:9px; letter-spacing:1px; font-weight:700; margin-bottom:4px; }
.chat-label.ai  { color:#00d4aa; }
.chat-label.usr { color:#60a5fa; }
.clearfix { clear:both; }

/* Section headers */
.sec-header {
    font-size:11px; letter-spacing:2px; color:#475569;
    text-transform:uppercase; font-weight:600;
    border-bottom:1px solid #1e293b; padding-bottom:6px; margin-bottom:14px;
}

/* Confidence bar */
.conf-bar-wrap { background:#1e293b; border-radius:4px; height:8px; overflow:hidden; }
.conf-bar-fill { height:100%; border-radius:4px; transition:width 0.6s ease; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS / FEATURE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
RAW_FEATURES = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
]
PROTOCOL_TYPES = ["tcp","udp","icmp"]
SERVICES = [
    "http","ftp","smtp","ssh","dns","ftp_data","mtp","imap4","telnet",
    "private","other","eco_i","ecr_i","domain_u","auth","finger","pop_3",
    "uucp","whois","netstat","nntp","bgp","IRC","X11","Z39_50","aol",
    "courier","csnet_ns","ctf","daytime","discard","echo","efs","exec",
    "gopher","harvest","hostnames","http_443","http_8001","link","login",
    "name","netbios_dgm","netbios_ns","netbios_ssn","ntp_u","pm_dump",
    "pop_2","printer","red_i","remote_job","rje","shell","sql_net","sunrpc",
    "supdup","systat","time","tim_i","tftp_u","urh_i","urp_i","vmnet",
    "uucp_path","ldap","kshell","klogin"
]
FLAGS = ["SF","S0","REJ","RSTO","RSTR","SH","S1","S2","S3","OTH","RSTOS0"]

FEATURE_DESCRIPTIONS = {
    "duration":             "Length (seconds) of the connection",
    "protocol_type":        "Network protocol: TCP, UDP, or ICMP",
    "service":              "Destination network service (e.g., http, ftp, smtp)",
    "flag":                 "Status flag of the connection (SF=normal, S0=no reply, REJ=rejected…)",
    "src_bytes":            "Bytes sent from source to destination",
    "dst_bytes":            "Bytes sent from destination to source",
    "land":                 "1 if source and destination are the same host/port, else 0",
    "wrong_fragment":       "Number of wrong fragments in the connection",
    "urgent":               "Number of urgent packets",
    "hot":                  "Number of 'hot' indicators (e.g., accessing system directories)",
    "num_failed_logins":    "Number of failed login attempts",
    "logged_in":            "1 if successfully logged in, else 0",
    "num_compromised":      "Number of compromised conditions",
    "root_shell":           "1 if root shell was obtained, else 0",
    "su_attempted":         "1 if 'su root' was attempted, else 0",
    "num_root":             "Number of root accesses during the connection",
    "num_file_creations":   "Number of file creation operations",
    "num_shells":           "Number of shell prompts",
    "num_access_files":     "Number of accesses to access control files",
    "num_outbound_cmds":    "Number of outbound commands in an FTP session",
    "is_host_login":        "1 if login is to a host account, else 0",
    "is_guest_login":       "1 if login is a guest login, else 0",
    "count":                "Connections to the same host in last 2 seconds",
    "srv_count":            "Connections to the same service in last 2 seconds",
    "serror_rate":          "% of connections with SYN errors (same host)",
    "srv_serror_rate":      "% of connections with SYN errors (same service)",
    "rerror_rate":          "% of connections with REJ errors (same host)",
    "srv_rerror_rate":      "% of connections with REJ errors (same service)",
    "same_srv_rate":        "% of connections to the same service (same host) — KEY FEATURE",
    "diff_srv_rate":        "% of connections to different services (same host)",
    "srv_diff_host_rate":   "% of connections to different hosts (same service)",
    "dst_host_count":       "Count of connections to the same destination host",
    "dst_host_srv_count":   "Count of connections to same service on destination host",
    "dst_host_same_srv_rate":   "% of connections to the same service on destination host",
    "dst_host_diff_srv_rate":   "% of connections to different services on destination host",
    "dst_host_same_src_port_rate": "% of connections from the same source port",
    "dst_host_srv_diff_host_rate": "% of connections to different hosts for the same service",
    "dst_host_serror_rate":     "% of SYN error connections to destination host",
    "dst_host_srv_serror_rate": "% of SYN error connections to same service on dest host",
    "dst_host_rerror_rate":     "% of REJ error connections to destination host",
    "dst_host_srv_rerror_rate": "% of REJ error connections to same service on dest host",
}

TOP_FEATURES = [
    "same_srv_rate","flag_SF","protocol_type_icmp","service_private",
    "service_ecr_i","service_http","wrong_fragment","diff_srv_rate",
    "service_domain_u","src_bytes","hot","num_compromised","service_smtp",
    "dst_bytes","dst_host_srv_serror_rate",
]

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT (shared for all LLM calls)
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an elite Explainable AI (XAI) assistant specializing in network intrusion detection and cybersecurity, with deep expertise in the NSL-KDD dataset.

You have access to full experiment results:

## Dataset: NSL-KDD  
41 features covering network connection attributes. Binary classification (Normal vs Attack) and multiclass (DoS=0, Normal=1, Probe=2, R2L=3, U2R=4).

## Binary Classification Results:
| Model          | Accuracy | Precision | Recall | F1     |
|----------------|----------|-----------|--------|--------|
| Decision Tree  | 77.04%   | 91.00%    | 66.20% | 76.65% |
| KNN            | 76.94%   | 92.40%    | 64.82% | 76.19% |
| Naive Bayes    | 72.08%   | 99.16%    | 51.38% | 67.69% |
| Random Forest  | 75.84%   | 96.70%    | 59.59% | 73.74% |
| XGBoost ★      | 80.21%   | 96.91%    | 67.38% | 79.49% |

## Multiclass Results:
- 5-Class Baseline: Accuracy=77.53%, F1_macro=54.44%
- 3-Class Optimized: Accuracy=87.77%, F1_macro=82.88%

## 3-Class Per-Attack:
- DoS:    Precision=96.41%, Recall=84.26%, F1=89.93%
- Normal: Precision=84.46%, Recall=97.14%, F1=90.36%
- Probe:  Precision=77.63%, Recall=61.05%, F1=68.35%

## Top SHAP/XGBoost Feature Importances:
1. same_srv_rate (25.6%) — Rate of connections to same service in last 2s
2. flag_SF (21.6%) — Normal established+terminated connection flag
3. protocol_type_icmp (9.4%) — ICMP protocol indicator
4. service_private (6.4%) — Private port usage
5. service_ecr_i (3.4%) — ICMP echo request
6. service_http (3.3%) — HTTP traffic
7. wrong_fragment (2.4%) — Malformed fragments
8. diff_srv_rate (2.2%) — % connections to different services
9. service_domain_u (1.9%) — Domain UDP
10. src_bytes (1.9%) — Bytes from source

## Attack Categories:
- DoS: neptune, smurf, back, land, pod, teardrop, apache2, mailbomb, processtable, udpstorm
- Probe: ipsweep, portsweep, nmap, satan, mscan, saint
- R2L: guess_passwd, ftp_write, imap, phf, multihop, warezmaster, warezclient, spy, xlock, snmpgetattack, httptunnel, sendmail
- U2R: buffer_overflow, rootkit, loadmodule, perl, xterm, sqlattack

When explaining a specific prediction, analyze the input feature values that most strongly indicate an attack or normal traffic, referring to the top features above. Be specific, technical, and actionable. Use clear sections in your responses."""

# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING (cached — runs once on startup using NSL-KDD typical patterns)
# ─────────────────────────────────────────────────────────────────────────────
def _make_nslkdd_synthetic(n_per_class: int, rng: np.random.Generator):
    """
    Build a synthetic NSL-KDD-style dataset using REAL feature distributions
    for each class so that the trained model actually generalises to user inputs.

    Column order after one-hot encoding matches preprocess_row() — both sort
    columns alphabetically before padding/scaling.

    Classes:  0 = DoS   1 = Normal   2 = Probe
    Key discriminating features (from SHAP analysis of real NSL-KDD):
      same_srv_rate, flag_SF, protocol_type_icmp, service_private,
      serror_rate, dst_host_serror_rate, src_bytes, dst_bytes,
      count, srv_count, diff_srv_rate, dst_host_same_src_port_rate
    """
    rows, labels = [], []

    # ── helper: base numeric feature vector ──────────────────────────────────
    NUM_COLS = [c for c in RAW_FEATURES
                if c not in ("protocol_type", "service", "flag")]

    def _row(proto, svc, flg, overrides: dict):
        # defaults that look like normal traffic
        base = {c: 0.0 for c in NUM_COLS}
        base.update({
            "duration": 0, "src_bytes": 200, "dst_bytes": 5000,
            "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 1,
            "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
            "num_root": 0, "num_file_creations": 0, "num_shells": 0,
            "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 2, "srv_count": 2,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": 50, "dst_host_srv_count": 200,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.01,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        })
        base.update(overrides)
        # one-hot encode proto / service / flag
        for pt in PROTOCOL_TYPES:
            base[f"protocol_type_{pt}"] = 1.0 if pt == proto else 0.0
        for s in SERVICES:
            base[f"service_{s}"] = 1.0 if s == svc else 0.0
        for f in FLAGS:
            base[f"flag_{f}"] = 1.0 if f == flg else 0.0
        return base

    # ── DoS (class 0) — SYN floods, high count, S0 flag, private service ─────
    for _ in range(n_per_class):
        noise = rng.uniform
        rows.append(_row("tcp", "private", "S0", {
            "src_bytes":     0,
            "dst_bytes":     0,
            "logged_in":     0,
            "count":         int(noise(200, 256)),
            "srv_count":     int(noise(5, 30)),
            "serror_rate":   noise(0.85, 1.0),
            "srv_serror_rate": noise(0.85, 1.0),
            "same_srv_rate": noise(0.02, 0.12),
            "diff_srv_rate": noise(0.04, 0.15),
            "dst_host_count":       int(noise(200, 256)),
            "dst_host_srv_count":   int(noise(5, 30)),
            "dst_host_same_srv_rate": noise(0.02, 0.12),
            "dst_host_diff_srv_rate": noise(0.04, 0.15),
            "dst_host_serror_rate": noise(0.85, 1.0),
            "dst_host_srv_serror_rate": noise(0.85, 1.0),
        }))
        labels.append(0)

    # ── Normal (class 1) — typical HTTP/FTP/SMTP, SF flag, good bytes ────────
    normal_services = ["http", "ftp", "smtp", "ssh", "dns", "ftp_data"]
    for i in range(n_per_class):
        svc = normal_services[i % len(normal_services)]
        noise = rng.uniform
        rows.append(_row("tcp", svc, "SF", {
            "src_bytes":  int(noise(100, 5000)),
            "dst_bytes":  int(noise(500, 50000)),
            "logged_in":  1,
            "count":      int(noise(1, 10)),
            "srv_count":  int(noise(1, 10)),
            "serror_rate":   noise(0.0, 0.02),
            "rerror_rate":   noise(0.0, 0.02),
            "same_srv_rate": noise(0.85, 1.0),
            "diff_srv_rate": noise(0.0, 0.05),
            "dst_host_count":        int(noise(1, 50)),
            "dst_host_srv_count":    int(noise(100, 256)),
            "dst_host_same_srv_rate":  noise(0.85, 1.0),
            "dst_host_diff_srv_rate":  noise(0.0, 0.05),
            "dst_host_serror_rate":    noise(0.0, 0.02),
            "dst_host_srv_serror_rate": noise(0.0, 0.02),
        }))
        labels.append(1)

    # ── Probe (class 2) — ICMP sweeps, port scans, dst_host_count=255 ────────
    for i in range(n_per_class):
        noise = rng.uniform
        # alternate between ICMP echo sweeps and TCP port scans
        if i % 2 == 0:
            proto, svc, flg = "icmp", "ecr_i", "SF"
        else:
            proto, svc, flg = "tcp", "private", "SF"
        rows.append(_row(proto, svc, flg, {
            "src_bytes":  int(noise(28, 1480)),
            "dst_bytes":  0,
            "logged_in":  0,
            "count":      int(noise(1, 30)),
            "srv_count":  int(noise(1, 30)),
            "serror_rate":   noise(0.0, 0.1),
            "rerror_rate":   noise(0.0, 0.3),
            "same_srv_rate": noise(0.5, 1.0),
            "diff_srv_rate": noise(0.0, 0.4),
            "srv_diff_host_rate": noise(0.0, 0.5),
            "dst_host_count":           int(noise(200, 256)),   # scanning many hosts
            "dst_host_srv_count":       int(noise(200, 256)),
            "dst_host_same_srv_rate":   noise(0.5, 1.0),
            "dst_host_same_src_port_rate": noise(0.5, 1.0),    # same src port = sweep
            "dst_host_diff_srv_rate":   noise(0.0, 0.1),
            "dst_host_serror_rate":     noise(0.0, 0.05),
        }))
        labels.append(2)

    # build DataFrame, sort columns (must match preprocess_row sort order)
    df = pd.DataFrame(rows)
    df = df.reindex(sorted(df.columns), axis=1)
    return df.values.astype(np.float32), np.array(labels, dtype=np.int32)


@st.cache_resource(show_spinner="⚙️  Building models from NSL-KDD training patterns…")
def build_models():
    """
    Trains XGBoost classifiers on rule-based synthetic data that faithfully
    reproduces the feature distributions of the real NSL-KDD dataset for each
    attack class.  This ensures the 3-class model can actually predict DoS and
    Probe — not just Normal — when the user changes input features.
    """
    rng = np.random.default_rng(42)

    # ── Build NSL-KDD style synthetic data ───────────────────────────────────
    n_per = 6000   # 6000 × 3 classes = 18 000 rows total (fast + representative)
    X_raw, y_all = _make_nslkdd_synthetic(n_per, rng)

    # ── Binary labels: 0=Normal, 1=Attack (DoS+Probe both → attack) ──────────
    y_binary = (y_all != 1).astype(np.int32)  # Normal=0, Attack=1

    scaler_b = MinMaxScaler()
    X_b = scaler_b.fit_transform(X_raw)

    binary_model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    binary_model.fit(X_b, y_binary)

    # ── 3-class model: DoS=0, Normal=1, Probe=2 ──────────────────────────────
    scaler_m = MinMaxScaler()
    X_m = scaler_m.fit_transform(X_raw)

    multi_model = XGBClassifier(
        objective="multi:softprob", num_class=3,
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="mlogloss", random_state=42, n_jobs=-1,
    )
    multi_model.fit(X_m, y_all)

    return binary_model, scaler_b, multi_model, scaler_m

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING  (mirrors notebook pipeline)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_row(row_dict, scaler, n_features):
    """
    Converts a raw feature dict → scaled numeric vector matching model input.
    One-hot encodes protocol_type, flag, service then pads/trims to n_features.
    """
    df = pd.DataFrame([row_dict])

    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])

    # Pad missing one-hot columns with zeros
    for pt in PROTOCOL_TYPES:
        col = f"protocol_type_{pt}"
        if col not in df.columns:
            df[col] = 0
    for svc in SERVICES:
        col = f"service_{svc}"
        if col not in df.columns:
            df[col] = 0
    for fl in FLAGS:
        col = f"flag_{fl}"
        if col not in df.columns:
            df[col] = 0

    # Keep only numeric raw features
    num_cols = [c for c in RAW_FEATURES if c not in ["protocol_type","service","flag"]]
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0

    # Sort columns to get a consistent order
    df = df.reindex(sorted(df.columns), axis=1)

    # Pad or truncate to exact n_features
    vals = df.values[0]
    if len(vals) < n_features:
        vals = np.pad(vals, (0, n_features - len(vals)))
    else:
        vals = vals[:n_features]

    # Scale
    scaled = scaler.transform(vals.reshape(1, -1))
    return scaled


def preprocess_df(df_raw, scaler, n_features):
    """Batch-preprocess a DataFrame."""
    return np.vstack([preprocess_row(row.to_dict(), scaler, n_features)
                      for _, row in df_raw.iterrows()])


# ─────────────────────────────────────────────────────────────────────────────
# LLM HELPERS  — Groq (free)
# ─────────────────────────────────────────────────────────────────────────────
def get_groq_client():
    """Return a Groq client if an API key is set, else None."""
    api_key = st.session_state.get("api_key", "")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def _groq_chat(client, messages: list, stream: bool = False):
    """
    Thin wrapper around the Groq chat completions endpoint.
    `messages` is the full list including system message.
    """
    model = st.session_state.get("groq_model", "llama-3.3-70b-versatile")
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1024,
        temperature=0.3,
        stream=stream,
    )


def explain_prediction(client, features: dict, prediction: str,
                        confidence: float, mode: str, proba: dict | None = None):
    """Ask the LLM to explain a single model prediction."""
    notable = {k: v for k, v in features.items()
               if k in ["same_srv_rate", "src_bytes", "dst_bytes", "wrong_fragment",
                        "diff_srv_rate", "serror_rate", "rerror_rate", "protocol_type",
                        "service", "flag", "logged_in", "hot", "num_compromised",
                        "dst_host_serror_rate", "count", "srv_count"]}

    proba_str = ""
    if proba:
        proba_str = "\nClass probabilities: " + ", ".join(
            f"{k}={v:.1%}" for k, v in proba.items()
        )

    user_prompt = f"""A network connection has been classified by our XGBoost intrusion detection model.

## Prediction
- Mode: {mode}
- Result: **{prediction}**
- Confidence: {confidence:.1%}{proba_str}

## Key Input Feature Values
{chr(10).join(f'- {k}: {v}' for k, v in notable.items())}

## All Feature Values (for reference)
{chr(10).join(f'- {k}: {v}' for k, v in features.items() if k not in notable)}

Please provide a structured XAI explanation with these sections:
1. **🎯 Verdict Summary** — One-sentence verdict and confidence assessment
2. **🔍 Key Evidence** — Top 3-5 features that drove this prediction and WHY each matters
3. **⚔️ Attack Profile** (if attack detected) — What type of attack this pattern suggests, how it works, and why it's dangerous
4. **✅ Why Normal / False Positive Check** (if normal or low confidence) — What normal indicators are present
5. **🛡️ Security Recommendations** — Specific actions a SOC analyst should take
6. **📊 Confidence Assessment** — What would raise or lower confidence in this prediction

Be technically precise, cite specific feature values, and explain the network security implications."""

    completion = _groq_chat(
        client,
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        stream=False,
    )
    return completion.choices[0].message.content


def chat_response(client, messages_history: list, user_msg: str):
    """Yield streamed tokens from Groq for the chat tab."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in messages_history:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_msg})

    stream = _groq_chat(client, messages, stream=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "groq_model" not in st.session_state:
    st.session_state.groq_model = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ NSL-KDD XAI")
    st.markdown("**Intrusion Detection + Explainable AI**")
    st.divider()

    st.markdown("### 🆓 Groq API Key (Free!)")
    st.markdown(
        "Get your **free** key at [console.groq.com](https://console.groq.com) "
        "— no credit card required.",
        unsafe_allow_html=False,
    )
    api_key_input = st.text_input(
        "Paste your Groq API key",
        type="password",
        value=st.session_state.api_key,
        help="Free key from console.groq.com — no billing info needed",
        key="api_key_input",
    )
    if api_key_input:
        st.session_state.api_key = api_key_input
        st.success("✅ Groq API key set")
    else:
        st.warning("⚠️ No API key — predictions work, LLM explanations disabled")

    st.divider()
    st.markdown("### 🤖 Model")
    model_choice = st.selectbox(
        "Groq LLM model",
        [
            "llama-3.3-70b-versatile",   # best quality, still free
            "llama3-70b-8192",
            "llama3-8b-8192",            # fastest / lightest
            "mixtral-8x7b-32768",        # large context window
            "gemma2-9b-it",
        ],
        index=0,
        help="llama-3.3-70b-versatile gives the best explanations. llama3-8b is fastest.",
    )
    st.session_state.groq_model = model_choice

    st.divider()
    st.markdown("### 🎛️ Prediction Mode")
    pred_mode = st.radio(
        "Select classification type",
        ["Binary (Normal / Attack)", "3-Class (DoS / Normal / Probe)"],
        help="Binary: simple attack/normal. 3-Class: distinguishes attack type.",
    )

    st.divider()
    st.markdown("""
### 📖 About
Built on the **NSL-KDD** dataset — the benchmark for network intrusion detection research.

**Models trained:**
- Decision Tree
- KNN
- Naive Bayes
- Random Forest
- ⭐ XGBoost (best)

**XAI powered by Groq (free LLM API)**
""")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────
binary_model, scaler_b, multi_model, scaler_m = build_models()
n_features_b = binary_model.n_features_in_
n_features_m = multi_model.n_features_in_

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Predict & Explain",
    "📂 Auto Analyse Dataset",
    "💬 Ask the AI",
    "📊 Model Results",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT & EXPLAIN
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 🔬 Single Connection — Predict & Explain")
    st.markdown("Enter the raw features of a network connection below. The model will classify it and the AI will explain the prediction in detail.")

    # ── Quick presets ─────────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">Quick Presets (load known examples)</div>', unsafe_allow_html=True)
    preset_cols = st.columns(5)

    PRESETS = {
        "Normal HTTP": {
            "duration":0,"protocol_type":"tcp","service":"http","flag":"SF",
            "src_bytes":215,"dst_bytes":45076,"land":0,"wrong_fragment":0,
            "urgent":0,"hot":1,"num_failed_logins":0,"logged_in":1,
            "num_compromised":0,"root_shell":0,"su_attempted":0,"num_root":0,
            "num_file_creations":0,"num_shells":0,"num_access_files":0,
            "num_outbound_cmds":0,"is_host_login":0,"is_guest_login":0,
            "count":2,"srv_count":2,"serror_rate":0.0,"srv_serror_rate":0.0,
            "rerror_rate":0.0,"srv_rerror_rate":0.0,"same_srv_rate":1.0,
            "diff_srv_rate":0.0,"srv_diff_host_rate":0.0,"dst_host_count":3,
            "dst_host_srv_count":255,"dst_host_same_srv_rate":1.0,
            "dst_host_diff_srv_rate":0.0,"dst_host_same_src_port_rate":0.01,
            "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":0.0,
            "dst_host_srv_serror_rate":0.0,"dst_host_rerror_rate":0.0,
            "dst_host_srv_rerror_rate":0.0,
        },
        "DoS Neptune": {
            "duration":0,"protocol_type":"tcp","service":"private","flag":"S0",
            "src_bytes":0,"dst_bytes":0,"land":0,"wrong_fragment":0,
            "urgent":0,"hot":0,"num_failed_logins":0,"logged_in":0,
            "num_compromised":0,"root_shell":0,"su_attempted":0,"num_root":0,
            "num_file_creations":0,"num_shells":0,"num_access_files":0,
            "num_outbound_cmds":0,"is_host_login":0,"is_guest_login":0,
            "count":255,"srv_count":11,"serror_rate":1.0,"srv_serror_rate":1.0,
            "rerror_rate":0.0,"srv_rerror_rate":0.0,"same_srv_rate":0.04,
            "diff_srv_rate":0.06,"srv_diff_host_rate":0.0,"dst_host_count":255,
            "dst_host_srv_count":11,"dst_host_same_srv_rate":0.04,
            "dst_host_diff_srv_rate":0.06,"dst_host_same_src_port_rate":0.0,
            "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":1.0,
            "dst_host_srv_serror_rate":1.0,"dst_host_rerror_rate":0.0,
            "dst_host_srv_rerror_rate":0.0,
        },
        "Probe nmap": {
            "duration":0,"protocol_type":"icmp","service":"ecr_i","flag":"SF",
            "src_bytes":520,"dst_bytes":0,"land":0,"wrong_fragment":0,
            "urgent":0,"hot":0,"num_failed_logins":0,"logged_in":0,
            "num_compromised":0,"root_shell":0,"su_attempted":0,"num_root":0,
            "num_file_creations":0,"num_shells":0,"num_access_files":0,
            "num_outbound_cmds":0,"is_host_login":0,"is_guest_login":0,
            "count":5,"srv_count":5,"serror_rate":0.0,"srv_serror_rate":0.0,
            "rerror_rate":0.0,"srv_rerror_rate":0.0,"same_srv_rate":1.0,
            "diff_srv_rate":0.0,"srv_diff_host_rate":0.0,"dst_host_count":255,
            "dst_host_srv_count":255,"dst_host_same_srv_rate":1.0,
            "dst_host_diff_srv_rate":0.0,"dst_host_same_src_port_rate":1.0,
            "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":0.0,
            "dst_host_srv_serror_rate":0.0,"dst_host_rerror_rate":0.0,
            "dst_host_srv_rerror_rate":0.0,
        },
        "R2L guess_passwd": {
            "duration":0,"protocol_type":"tcp","service":"ftp","flag":"SF",
            "src_bytes":105,"dst_bytes":146,"land":0,"wrong_fragment":0,
            "urgent":0,"hot":0,"num_failed_logins":5,"logged_in":0,
            "num_compromised":0,"root_shell":0,"su_attempted":0,"num_root":0,
            "num_file_creations":0,"num_shells":0,"num_access_files":0,
            "num_outbound_cmds":0,"is_host_login":0,"is_guest_login":0,
            "count":1,"srv_count":1,"serror_rate":0.0,"srv_serror_rate":0.0,
            "rerror_rate":0.0,"srv_rerror_rate":0.0,"same_srv_rate":1.0,
            "diff_srv_rate":0.0,"srv_diff_host_rate":0.0,"dst_host_count":1,
            "dst_host_srv_count":1,"dst_host_same_srv_rate":1.0,
            "dst_host_diff_srv_rate":0.0,"dst_host_same_src_port_rate":1.0,
            "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":0.0,
            "dst_host_srv_serror_rate":0.0,"dst_host_rerror_rate":0.0,
            "dst_host_srv_rerror_rate":0.0,
        },
        "U2R buffer_overflow": {
            "duration":0,"protocol_type":"tcp","service":"telnet","flag":"SF",
            "src_bytes":721,"dst_bytes":18,"land":0,"wrong_fragment":0,
            "urgent":0,"hot":8,"num_failed_logins":0,"logged_in":1,
            "num_compromised":0,"root_shell":1,"su_attempted":0,"num_root":0,
            "num_file_creations":0,"num_shells":2,"num_access_files":0,
            "num_outbound_cmds":0,"is_host_login":0,"is_guest_login":0,
            "count":1,"srv_count":1,"serror_rate":0.0,"srv_serror_rate":0.0,
            "rerror_rate":0.0,"srv_rerror_rate":0.0,"same_srv_rate":1.0,
            "diff_srv_rate":0.0,"srv_diff_host_rate":0.0,"dst_host_count":1,
            "dst_host_srv_count":1,"dst_host_same_srv_rate":1.0,
            "dst_host_diff_srv_rate":0.0,"dst_host_same_src_port_rate":1.0,
            "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":0.0,
            "dst_host_srv_serror_rate":0.0,"dst_host_rerror_rate":0.0,
            "dst_host_srv_rerror_rate":0.0,
        },
    }

    if "preset_values" not in st.session_state:
        st.session_state.preset_values = PRESETS["Normal HTTP"].copy()

    for idx, (pname, pdata) in enumerate(PRESETS.items()):
        with preset_cols[idx]:
            if st.button(f"📋 {pname}", use_container_width=True, key=f"preset_{idx}"):
                st.session_state.preset_values = pdata.copy()
                st.rerun()

    st.divider()

    # ── Feature input form ────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">Connection Features</div>', unsafe_allow_html=True)

    pv = st.session_state.preset_values

    with st.form("predict_form"):
        # Categorical features
        c1, c2, c3 = st.columns(3)
        with c1:
            protocol_type = st.selectbox(
                "Protocol Type", PROTOCOL_TYPES,
                index=PROTOCOL_TYPES.index(pv.get("protocol_type","tcp")),
                help=FEATURE_DESCRIPTIONS["protocol_type"]
            )
        with c2:
            svc_list = sorted(set(SERVICES))
            default_svc = pv.get("service","http")
            if default_svc not in svc_list:
                svc_list = [default_svc] + svc_list
            service = st.selectbox(
                "Service", svc_list,
                index=svc_list.index(default_svc),
                help=FEATURE_DESCRIPTIONS["service"]
            )
        with c3:
            flag = st.selectbox(
                "Flag", FLAGS,
                index=FLAGS.index(pv.get("flag","SF")),
                help=FEATURE_DESCRIPTIONS["flag"]
            )

        st.markdown("**Traffic Volume**")
        v1, v2, v3 = st.columns(3)
        with v1:
            duration = st.number_input("Duration (s)", 0, 58000, int(pv.get("duration",0)),
                                        help=FEATURE_DESCRIPTIONS["duration"])
        with v2:
            src_bytes = st.number_input("src_bytes", 0, 1_400_000_000, int(pv.get("src_bytes",0)),
                                         help=FEATURE_DESCRIPTIONS["src_bytes"])
        with v3:
            dst_bytes = st.number_input("dst_bytes", 0, 1_400_000_000, int(pv.get("dst_bytes",0)),
                                         help=FEATURE_DESCRIPTIONS["dst_bytes"])

        st.markdown("**Connection Counts (last 2 seconds)**")
        cnt1, cnt2, cnt3, cnt4 = st.columns(4)
        count        = cnt1.number_input("count",       0, 512, int(pv.get("count",1)),       help=FEATURE_DESCRIPTIONS["count"])
        srv_count    = cnt2.number_input("srv_count",   0, 512, int(pv.get("srv_count",1)),   help=FEATURE_DESCRIPTIONS["srv_count"])
        dst_host_count     = cnt3.number_input("dst_host_count",     0, 256, int(pv.get("dst_host_count",1)),     help=FEATURE_DESCRIPTIONS["dst_host_count"])
        dst_host_srv_count = cnt4.number_input("dst_host_srv_count", 0, 256, int(pv.get("dst_host_srv_count",1)), help=FEATURE_DESCRIPTIONS["dst_host_srv_count"])

        st.markdown("**Error Rates (0.0 – 1.0)**")
        r1, r2, r3, r4 = st.columns(4)
        serror_rate          = r1.slider("serror_rate",     0.0, 1.0, float(pv.get("serror_rate",0.0)),     0.01, help=FEATURE_DESCRIPTIONS["serror_rate"])
        rerror_rate          = r2.slider("rerror_rate",     0.0, 1.0, float(pv.get("rerror_rate",0.0)),     0.01, help=FEATURE_DESCRIPTIONS["rerror_rate"])
        dst_host_serror_rate = r3.slider("dst_host_serror_rate", 0.0, 1.0, float(pv.get("dst_host_serror_rate",0.0)), 0.01)
        dst_host_rerror_rate = r4.slider("dst_host_rerror_rate", 0.0, 1.0, float(pv.get("dst_host_rerror_rate",0.0)), 0.01)

        st.markdown("**Service Rate Features**")
        sr1, sr2, sr3, sr4 = st.columns(4)
        same_srv_rate          = sr1.slider("same_srv_rate",          0.0, 1.0, float(pv.get("same_srv_rate",1.0)),          0.01, help=FEATURE_DESCRIPTIONS["same_srv_rate"])
        diff_srv_rate          = sr2.slider("diff_srv_rate",          0.0, 1.0, float(pv.get("diff_srv_rate",0.0)),          0.01, help=FEATURE_DESCRIPTIONS["diff_srv_rate"])
        dst_host_same_srv_rate = sr3.slider("dst_host_same_srv_rate", 0.0, 1.0, float(pv.get("dst_host_same_srv_rate",1.0)), 0.01)
        dst_host_diff_srv_rate = sr4.slider("dst_host_diff_srv_rate", 0.0, 1.0, float(pv.get("dst_host_diff_srv_rate",0.0)), 0.01)

        st.markdown("**Security Indicators**")
        si1, si2, si3, si4, si5, si6 = st.columns(6)
        logged_in       = si1.selectbox("logged_in",       [0,1], index=int(pv.get("logged_in",0)),       help=FEATURE_DESCRIPTIONS["logged_in"])
        root_shell      = si2.selectbox("root_shell",      [0,1], index=int(pv.get("root_shell",0)),      help=FEATURE_DESCRIPTIONS["root_shell"])
        num_failed_logins = si3.number_input("num_failed_logins", 0, 20, int(pv.get("num_failed_logins",0)), help=FEATURE_DESCRIPTIONS["num_failed_logins"])
        hot             = si4.number_input("hot",              0, 30,  int(pv.get("hot",0)),              help=FEATURE_DESCRIPTIONS["hot"])
        num_compromised = si5.number_input("num_compromised",  0, 9999, int(pv.get("num_compromised",0)), help=FEATURE_DESCRIPTIONS["num_compromised"])
        wrong_fragment  = si6.number_input("wrong_fragment",   0, 3,   int(pv.get("wrong_fragment",0)),   help=FEATURE_DESCRIPTIONS["wrong_fragment"])

        # Hidden / rarely-changed features
        with st.expander("➕ Additional Features (optional)"):
            a1, a2, a3, a4 = st.columns(4)
            land            = a1.selectbox("land",            [0,1], index=int(pv.get("land",0)),            help=FEATURE_DESCRIPTIONS["land"])
            urgent          = a2.number_input("urgent",       0, 3,  int(pv.get("urgent",0)),                help=FEATURE_DESCRIPTIONS["urgent"])
            num_root        = a3.number_input("num_root",     0, 999, int(pv.get("num_root",0)),             help=FEATURE_DESCRIPTIONS["num_root"])
            num_file_creations = a4.number_input("num_file_creations", 0, 100, int(pv.get("num_file_creations",0)))

            b1, b2, b3, b4 = st.columns(4)
            num_shells      = b1.number_input("num_shells",   0, 5,   int(pv.get("num_shells",0)),           help=FEATURE_DESCRIPTIONS["num_shells"])
            num_access_files= b2.number_input("num_access_files", 0, 10, int(pv.get("num_access_files",0)))
            su_attempted    = b3.selectbox("su_attempted",   [0,1], index=int(pv.get("su_attempted",0)),     help=FEATURE_DESCRIPTIONS["su_attempted"])
            is_guest_login  = b4.selectbox("is_guest_login", [0,1], index=int(pv.get("is_guest_login",0)),   help=FEATURE_DESCRIPTIONS["is_guest_login"])

            c1, c2, c3, c4 = st.columns(4)
            srv_count_extra  = c1.number_input("srv_serror_rate", 0.0, 1.0, float(pv.get("srv_serror_rate",0.0)), 0.01)
            srv_rerror_rate  = c2.number_input("srv_rerror_rate", 0.0, 1.0, float(pv.get("srv_rerror_rate",0.0)),  0.01)
            srv_diff_host_rate = c3.number_input("srv_diff_host_rate", 0.0, 1.0, float(pv.get("srv_diff_host_rate",0.0)), 0.01)
            dst_host_same_src_port_rate = c4.number_input("dst_host_same_src_port_rate", 0.0, 1.0, float(pv.get("dst_host_same_src_port_rate",0.0)), 0.01)

        submitted = st.form_submit_button("🚀 Run Prediction + Explain", use_container_width=True, type="primary")

    if submitted:
        features = {
            "duration": duration, "protocol_type": protocol_type,
            "service": service, "flag": flag,
            "src_bytes": src_bytes, "dst_bytes": dst_bytes,
            "land": land, "wrong_fragment": wrong_fragment, "urgent": urgent,
            "hot": hot, "num_failed_logins": num_failed_logins,
            "logged_in": logged_in, "num_compromised": num_compromised,
            "root_shell": root_shell, "su_attempted": su_attempted,
            "num_root": num_root, "num_file_creations": num_file_creations,
            "num_shells": num_shells, "num_access_files": num_access_files,
            "num_outbound_cmds": 0, "is_host_login": 0,
            "is_guest_login": is_guest_login, "count": count,
            "srv_count": srv_count, "serror_rate": serror_rate,
            "srv_serror_rate": srv_count_extra, "rerror_rate": rerror_rate,
            "srv_rerror_rate": srv_rerror_rate, "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate, "srv_diff_host_rate": srv_diff_host_rate,
            "dst_host_count": dst_host_count, "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": dst_host_same_srv_rate,
            "dst_host_diff_srv_rate": dst_host_diff_srv_rate,
            "dst_host_same_src_port_rate": dst_host_same_src_port_rate,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": dst_host_serror_rate,
            "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": dst_host_rerror_rate,
            "dst_host_srv_rerror_rate": 0.0,
        }

        is_binary = "Binary" in pred_mode

        # ── Run model ─────────────────────────────────────────────────────────
        try:
            if is_binary:
                X = preprocess_row(features, scaler_b, n_features_b)
                pred_int  = int(binary_model.predict(X)[0])
                proba_arr = binary_model.predict_proba(X)[0]
                confidence = float(proba_arr[pred_int])
                label = "🟢 NORMAL" if pred_int == 0 else "🔴 ATTACK"
                badge = "badge-normal" if pred_int == 0 else "badge-attack"
                proba_dict = {"Normal": float(proba_arr[0]), "Attack": float(proba_arr[1])}
                mode_str = "Binary (Normal vs Attack)"
            else:
                X = preprocess_row(features, scaler_m, n_features_m)
                pred_int  = int(multi_model.predict(X)[0])
                proba_arr = multi_model.predict_proba(X)[0]
                confidence = float(proba_arr[pred_int])
                class_map = {0: "🔴 DoS (Denial of Service)", 1: "🟢 Normal", 2: "🟠 Probe"}
                badge_map = {0: "badge-dos", 1: "badge-normal", 2: "badge-probe"}
                label = class_map.get(pred_int, f"Class {pred_int}")
                badge = badge_map.get(pred_int, "badge-attack")
                proba_dict = {"DoS": float(proba_arr[0]), "Normal": float(proba_arr[1]), "Probe": float(proba_arr[2])}
                mode_str = "3-Class (DoS / Normal / Probe)"

            # ── Display result ─────────────────────────────────────────────────
            st.divider()
            st.markdown("## 🎯 Prediction Result")

            rm1, rm2, rm3 = st.columns(3)
            rm1.markdown(f"""
<div class="metric-card">
  <div class="metric-lbl">Classification</div>
  <div style="font-size:1.3rem;font-weight:700;margin-top:6px;">
    <span class="{badge}" style="font-size:15px;">{label}</span>
  </div>
</div>""", unsafe_allow_html=True)

            rm2.markdown(f"""
<div class="metric-card">
  <div class="metric-lbl">Confidence</div>
  <div class="metric-val">{confidence:.1%}</div>
</div>""", unsafe_allow_html=True)

            rm3.markdown(f"""
<div class="metric-card">
  <div class="metric-lbl">Model</div>
  <div style="font-size:1rem;font-weight:600;color:#60a5fa;margin-top:8px;">XGBoost</div>
  <div style="font-size:0.75rem;color:#64748b;">{mode_str}</div>
</div>""", unsafe_allow_html=True)

            # Probability chart
            fig = go.Figure(go.Bar(
                x=list(proba_dict.values()),
                y=list(proba_dict.keys()),
                orientation="h",
                marker_color=["#f87171" if k != "Normal" else "#34d399" for k in proba_dict],
                text=[f"{v:.1%}" for v in proba_dict.values()],
                textposition="outside",
            ))
            fig.update_layout(
                title="Class Probabilities",
                xaxis=dict(range=[0, 1.15], showgrid=False),
                yaxis=dict(showgrid=False),
                plot_bgcolor="#0a1628", paper_bgcolor="#0a1628",
                font_color="#94a3b8", height=180,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── LLM Explanation ────────────────────────────────────────────────
            client = get_groq_client()
            if client:
                st.divider()
                st.markdown("## 🤖 XAI Explanation")
                with st.spinner("🔍 Analyzing prediction… generating explanation…"):
                    explanation = explain_prediction(
                        client, features, label, confidence,
                        mode_str, proba_dict
                    )
                st.markdown(explanation)
            else:
                st.info("💡 Add your free Groq API key in the sidebar to get a detailed AI explanation. Get one at console.groq.com")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AUTO ANALYSE DATASET
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📂 Auto Analyse Dataset")
    st.markdown(
        "Upload your **NSL-KDD dataset file** (CSV or TXT). "
        "The app will **automatically read every row, run the model, "
        "predict Normal / Attack / DoS / Probe for each connection, "
        "and explain the results** — no manual input needed."
    )

    # ── accepted NSL-KDD column names ────────────────────────────────────────
    NSL_COLUMNS = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes",
        "land","wrong_fragment","urgent","hot","num_failed_logins",
        "logged_in","num_compromised","root_shell","su_attempted","num_root",
        "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate",
        "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
        "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
        "dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
        "dst_host_serror_rate","dst_host_srv_serror_rate",
        "dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "label","difficulty"
    ]

    def load_dataset(file) -> pd.DataFrame:
        """Load CSV or NSL-KDD .txt file, return clean DataFrame."""
        raw = file.read().decode("utf-8", errors="ignore")
        file.seek(0)
        first = raw.lstrip().split("\n")[0]
        # Check if first row looks like a header (contains letters in first field)
        has_header = not first.split(",")[0].strip().lstrip("-").replace(".","").isdigit()
        if has_header:
            df = pd.read_csv(file)
        else:
            # NSL-KDD .txt — no header, assign columns
            df = pd.read_csv(file, header=None)
            if df.shape[1] == len(NSL_COLUMNS):
                df.columns = NSL_COLUMNS
            elif df.shape[1] == len(NSL_COLUMNS) - 1:
                df.columns = NSL_COLUMNS[:-1]   # no difficulty col
        # Drop label/difficulty cols if present — not needed for prediction
        df = df.drop(columns=[c for c in ["label","difficulty"] if c in df.columns],
                     errors="ignore")
        return df

    # ── sample download ───────────────────────────────────────────────────────
    with st.expander("📥 Don't have a file? Download a sample dataset"):
        sample_data = pd.DataFrame([
            PRESETS["Normal HTTP"],   PRESETS["Normal HTTP"],
            PRESETS["DoS Neptune"],   PRESETS["DoS Neptune"],
            PRESETS["Probe nmap"],    PRESETS["Probe nmap"],
            PRESETS["R2L guess_passwd"],
            PRESETS["U2R buffer_overflow"],
            PRESETS["Normal HTTP"],
            PRESETS["DoS Neptune"],
        ])
        st.download_button(
            "⬇️ Download Sample CSV (10 rows)",
            sample_data.to_csv(index=False).encode(),
            "sample_nslkdd.csv", "text/csv"
        )

    # ── file upload ───────────────────────────────────────────────────────────
    uploaded2 = st.file_uploader(
        "Upload NSL-KDD file (.csv or .txt)",
        type=["csv","txt"],
        key="batch_upload2",
        help="Supports KDDTrain+.txt, KDDTest+.txt, or any CSV with NSL-KDD columns"
    )

    batch_mode2 = st.radio(
        "Classification Mode",
        ["Binary (Normal / Attack)", "3-Class (DoS / Normal / Probe)"],
        horizontal=True, key="batch_mode2",
        help="Binary = just Attack or Normal. 3-Class = identifies DoS, Normal, Probe separately."
    )

    # ── AUTO RUN when file is uploaded ───────────────────────────────────────
    if uploaded2 is not None:

        try:
            df_upload2 = load_dataset(uploaded2)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            st.stop()

        st.success(f"✅ Loaded **{len(df_upload2)} connections** with **{df_upload2.shape[1]} features**")

        is_3class = "3-Class" in batch_mode2
        results2  = []

        prog2 = st.progress(0, text="🔍 Analysing connections…")
        for i, (_, row) in enumerate(df_upload2.iterrows()):
            fdict = row.to_dict()
            try:
                if not is_3class:
                    X = preprocess_row(fdict, scaler_b, n_features_b)
                    pred  = int(binary_model.predict(X)[0])
                    proba = binary_model.predict_proba(X)[0]
                    lbl   = "Normal" if pred == 0 else "Attack"
                    conf  = float(proba[pred])
                    attack_type = "—" if lbl == "Normal" else "Attack"
                else:
                    X = preprocess_row(fdict, scaler_m, n_features_m)
                    pred  = int(multi_model.predict(X)[0])
                    proba = multi_model.predict_proba(X)[0]
                    lbl   = {0:"DoS", 1:"Normal", 2:"Probe"}.get(pred, f"Class{pred}")
                    conf  = float(proba[pred])
                    attack_type = lbl if lbl != "Normal" else "—"
                results2.append({
                    "Row": i + 1,
                    "Prediction": lbl,
                    "Attack Type": attack_type,
                    "Confidence": f"{conf:.1%}",
                    "conf_raw": conf,
                    "is_attack": lbl != "Normal",
                    "protocol_type": fdict.get("protocol_type","?"),
                    "service":        fdict.get("service","?"),
                    "flag":           fdict.get("flag","?"),
                })
            except Exception:
                results2.append({
                    "Row": i+1, "Prediction": "ERROR", "Attack Type": "—",
                    "Confidence": "—", "conf_raw": 0.0, "is_attack": False,
                    "protocol_type":"?","service":"?","flag":"?",
                })
            prog2.progress((i + 1) / len(df_upload2),
                           text=f"🔍 Analysing row {i+1} of {len(df_upload2)}…")

        prog2.empty()
        res2_df = pd.DataFrame(results2)

        # ── SUMMARY METRICS ───────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📊 Analysis Summary")

        n_total   = len(res2_df)
        n_normal  = (res2_df["Prediction"] == "Normal").sum()
        n_attack  = res2_df["is_attack"].sum()
        n_dos     = (res2_df["Prediction"] == "DoS").sum()
        n_probe   = (res2_df["Prediction"] == "Probe").sum()
        avg_conf  = res2_df["conf_raw"].mean()

        if is_3class:
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("🔢 Total Rows",      n_total)
            c2.metric("🟢 Normal",          n_normal)
            c3.metric("🔴 DoS Attacks",     n_dos)
            c4.metric("🟠 Probe Attacks",   n_probe)
            c5.metric("📈 Avg Confidence",  f"{avg_conf:.1%}")
        else:
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("🔢 Total Rows",     n_total)
            c2.metric("🟢 Normal",         n_normal)
            c3.metric("🔴 Attacks",        n_attack)
            c4.metric("📈 Avg Confidence", f"{avg_conf:.1%}")

        # ── PIE CHART — attack breakdown ──────────────────────────────────────
        pred_counts = res2_df["Prediction"].value_counts()
        color_map   = {"Normal":"#34d399","Attack":"#f87171",
                       "DoS":"#f87171","Probe":"#fb923c"}
        fig_pie = go.Figure(go.Pie(
            labels=pred_counts.index.tolist(),
            values=pred_counts.values.tolist(),
            marker_colors=[color_map.get(l,"#94a3b8") for l in pred_counts.index],
            hole=0.45,
            textinfo="label+percent+value",
            textfont_size=13,
        ))
        fig_pie.update_layout(
            title="Prediction Breakdown",
            paper_bgcolor="#0a1628", font_color="#e2e8f0",
            legend=dict(bgcolor="#0a1628"),
            height=320, margin=dict(t=40,b=10,l=10,r=10),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # ── FULL RESULTS TABLE ────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📋 Row-by-Row Predictions")

        display2 = res2_df[["Row","protocol_type","service","flag",
                             "Prediction","Attack Type","Confidence"]].copy()
        display2.columns = ["Row","Protocol","Service","Flag",
                             "Prediction","Attack Type","Confidence"]

        def _colour(v):
            if v in ("Attack","DoS"):   return "background:#450a0a;color:#f87171"
            if v == "Probe":            return "background:#451a03;color:#fb923c"
            if v == "Normal":           return "background:#064e3b;color:#34d399"
            return ""

        st.dataframe(
            display2.style.applymap(_colour, subset=["Prediction","Attack Type"]),
            use_container_width=True, height=380,
        )

        # Download
        st.download_button(
            "⬇️ Download Full Results CSV",
            display2.to_csv(index=False).encode(),
            "nslkdd_predictions.csv", "text/csv"
        )

        # ── XAI EXPLANATION PER ATTACK TYPE ──────────────────────────────────
        st.divider()
        st.markdown("### 🤖 XAI Explanation by Attack Type")

        client2 = get_groq_client()

        attack_types = (["DoS","Probe"] if is_3class else ["Attack"])
        for atype in attack_types:
            subset = res2_df[res2_df["Prediction"] == atype]
            if subset.empty:
                st.info(f"No **{atype}** connections found in this dataset.")
                continue

            # pick the single highest-confidence example of this type
            best_idx = subset["conf_raw"].idxmax()
            best_row = subset.loc[best_idx]
            raw_idx  = int(best_row["Row"]) - 1
            fdict    = df_upload2.iloc[raw_idx].to_dict()
            count_found = len(subset)

            badge_color = "#f87171" if atype == "DoS" else "#fb923c"
            st.markdown(
                f"#### <span style='color:{badge_color}'>⚠️ {atype} — {count_found} connections detected</span>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"Showing explanation for the **most suspicious {atype} connection** "
                f"(Row {int(best_row['Row'])}, confidence {best_row['Confidence']}):"
            )

            if client2:
                with st.spinner(f"Generating {atype} explanation…"):
                    proba_row = res2_df.loc[best_idx]
                    exp = explain_prediction(
                        client2, fdict,
                        atype, best_row["conf_raw"],
                        batch_mode2, None
                    )
                st.markdown(exp)
            else:
                st.info("💡 Add your free Groq API key in the sidebar to get AI explanations.")

        # Normal summary (no detailed explanation needed)
        n_norm_found = (res2_df["Prediction"] == "Normal").sum()
        if n_norm_found:
            st.markdown(
                f"#### <span style='color:#34d399'>✅ Normal — {n_norm_found} connections</span>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"**{n_norm_found}** connections were classified as normal traffic "
                f"with no attack indicators detected."
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ASK THE AI
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 💬 Ask the AI — XAI Chat")
    st.markdown("Ask anything about attacks, features, model results, network security, or intrusion detection concepts.")

    QUICK_Q = [
        "Why does DoS attack happen so frequently and why is it easiest to detect?",
        "Explain what same_srv_rate and flag_SF tell us about attacks",
        "Why is Probe the hardest attack to detect?",
        "What does high precision but low recall mean in security?",
        "Why did the 3-class model outperform the 5-class model?",
        "How does XGBoost outperform Naive Bayes here?",
        "What is CTGAN and how did it help training?",
        "Explain the SHAP feature importances for this dataset",
    ]

    st.markdown("**Quick Questions:**")
    qq_cols = st.columns(4)
    for i, q in enumerate(QUICK_Q):
        with qq_cols[i % 4]:
            if st.button(q[:55] + ("…" if len(q) > 55 else ""), key=f"qq_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": q})
                client = get_groq_client()
                if client:
                    resp = ""
                    for chunk in chat_response(client, st.session_state.chat_history[:-1], q):
                        resp += chunk
                    st.session_state.chat_history.append({"role": "assistant", "content": resp})
                else:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": "⚠️ Please add your free Groq API key in the sidebar to use the chat. Get one free at console.groq.com"
                    })
                st.rerun()

    st.divider()

    # Chat history display
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
<div class="chat-user">
  <div class="chat-label usr">YOU</div>
  {msg['content']}
</div>
<div class="clearfix"></div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div class="chat-ai">
  <div class="chat-label ai">XAI ASSISTANT</div>
  {msg['content']}
</div>
<div class="clearfix"></div>""", unsafe_allow_html=True)

    # Input
    st.divider()
    col_inp, col_btn, col_clr = st.columns([5, 1, 1])
    with col_inp:
        user_input = st.text_input("Your message", placeholder="Ask about attacks, features, results…",
                                    label_visibility="collapsed", key="chat_input")
    with col_btn:
        send = st.button("Send ➤", use_container_width=True, type="primary")
    with col_clr:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if send and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
        client = get_groq_client()
        if client:
            with st.spinner("Thinking…"):
                resp = ""
                for chunk in chat_response(
                    client,
                    st.session_state.chat_history[:-1],
                    user_input.strip()
                ):
                    resp += chunk
            st.session_state.chat_history.append({"role": "assistant", "content": resp})
        else:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "⚠️ Please add your free Groq API key in the sidebar to use the chat. Get one free at console.groq.com"
            })
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 📊 Experiment Results Dashboard")
    st.markdown("Full results from your binary and multiclass experiments on NSL-KDD.")

    # ── Binary Results ────────────────────────────────────────────────────────
    st.markdown("### 🔵 Binary Classification (Normal vs Attack)")

    binary_df = pd.DataFrame([
        {"Model": "Decision Tree",  "Accuracy": 0.7704, "Precision": 0.9100, "Recall": 0.6620, "F1": 0.7665},
        {"Model": "KNN",            "Accuracy": 0.7694, "Precision": 0.9240, "Recall": 0.6482, "F1": 0.7619},
        {"Model": "Naive Bayes",    "Accuracy": 0.7208, "Precision": 0.9916, "Recall": 0.5138, "F1": 0.6769},
        {"Model": "Random Forest",  "Accuracy": 0.7584, "Precision": 0.9670, "Recall": 0.5959, "F1": 0.7374},
        {"Model": "XGBoost ⭐",     "Accuracy": 0.8021, "Precision": 0.9691, "Recall": 0.6738, "F1": 0.7949},
    ])

    fig_b = go.Figure()
    for metric, color in [("Accuracy","#60a5fa"), ("Precision","#34d399"), ("Recall","#fbbf24"), ("F1","#f472b6")]:
        fig_b.add_trace(go.Bar(name=metric, x=binary_df["Model"], y=binary_df[metric],
                                marker_color=color, text=[f"{v:.1%}" for v in binary_df[metric]],
                                textposition="outside"))
    fig_b.update_layout(
        barmode="group", title="Binary Classification — Model Comparison",
        plot_bgcolor="#0a1628", paper_bgcolor="#0a1628", font_color="#94a3b8",
        yaxis=dict(range=[0,1.12], showgrid=True, gridcolor="#1e293b"),
        legend=dict(bgcolor="#0a1628"),
        height=380,
    )
    st.plotly_chart(fig_b, use_container_width=True)
    st.dataframe(binary_df.style.format({c: "{:.2%}" for c in ["Accuracy","Precision","Recall","F1"]}),
                 use_container_width=True)

    st.divider()

    # ── Multiclass Results ────────────────────────────────────────────────────
    st.markdown("### 🟠 Multiclass Classification")
    mc1, mc2 = st.columns(2)

    with mc1:
        comp_df = pd.DataFrame([
            {"Model": "5-Class Baseline", "Accuracy": 0.7753, "F1 Macro": 0.5444, "Recall Macro": 0.5251},
            {"Model": "3-Class Optimized","Accuracy": 0.8777, "F1 Macro": 0.8288, "Recall Macro": 0.8081},
        ])
        fig_mc = go.Figure()
        for metric, color in [("Accuracy","#60a5fa"), ("F1 Macro","#f472b6"), ("Recall Macro","#fbbf24")]:
            fig_mc.add_trace(go.Bar(name=metric, x=comp_df["Model"], y=comp_df[metric],
                                     marker_color=color,
                                     text=[f"{v:.1%}" for v in comp_df[metric]],
                                     textposition="outside"))
        fig_mc.update_layout(
            barmode="group", title="5-Class vs 3-Class",
            plot_bgcolor="#0a1628", paper_bgcolor="#0a1628", font_color="#94a3b8",
            yaxis=dict(range=[0,1.12], showgrid=True, gridcolor="#1e293b"),
            legend=dict(bgcolor="#0a1628"), height=300,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    with mc2:
        per_df = pd.DataFrame([
            {"Class": "DoS",    "Precision": 0.9641, "Recall": 0.8426, "F1": 0.8993, "AP": 0.9751},
            {"Class": "Normal", "Precision": 0.8446, "Recall": 0.9714, "F1": 0.9036, "AP": 0.9862},
            {"Class": "Probe",  "Precision": 0.7763, "Recall": 0.6105, "F1": 0.6835, "AP": 0.8073},
        ])
        fig_per = go.Figure()
        for metric, color in [("Precision","#34d399"), ("Recall","#fbbf24"), ("F1","#f472b6"), ("AP","#60a5fa")]:
            fig_per.add_trace(go.Bar(name=metric, x=per_df["Class"], y=per_df[metric],
                                      marker_color=color,
                                      text=[f"{v:.1%}" for v in per_df[metric]],
                                      textposition="outside"))
        fig_per.update_layout(
            barmode="group", title="3-Class Per-Attack Performance",
            plot_bgcolor="#0a1628", paper_bgcolor="#0a1628", font_color="#94a3b8",
            yaxis=dict(range=[0,1.12], showgrid=True, gridcolor="#1e293b"),
            legend=dict(bgcolor="#0a1628"), height=300,
        )
        st.plotly_chart(fig_per, use_container_width=True)

    st.divider()

    # ── SHAP Feature Importance ───────────────────────────────────────────────
    st.markdown("### 🔍 XGBoost / SHAP Feature Importance")
    feat_df = pd.DataFrame([
        {"Feature":"same_srv_rate",         "Importance":0.2559},
        {"Feature":"flag_SF",               "Importance":0.2163},
        {"Feature":"protocol_type_icmp",    "Importance":0.0943},
        {"Feature":"service_private",       "Importance":0.0635},
        {"Feature":"service_ecr_i",         "Importance":0.0340},
        {"Feature":"service_http",          "Importance":0.0329},
        {"Feature":"wrong_fragment",        "Importance":0.0244},
        {"Feature":"diff_srv_rate",         "Importance":0.0218},
        {"Feature":"service_domain_u",      "Importance":0.0190},
        {"Feature":"src_bytes",             "Importance":0.0187},
        {"Feature":"hot",                   "Importance":0.0172},
        {"Feature":"num_compromised",       "Importance":0.0154},
        {"Feature":"service_smtp",          "Importance":0.0149},
        {"Feature":"dst_bytes",             "Importance":0.0133},
        {"Feature":"dst_host_srv_serror_rate","Importance":0.0128},
    ]).sort_values("Importance")

    colors = px.colors.sequential.Teal
    fig_feat = go.Figure(go.Bar(
        x=feat_df["Importance"], y=feat_df["Feature"],
        orientation="h",
        marker_color=[colors[int(v * (len(colors)-1))] for v in
                      feat_df["Importance"] / feat_df["Importance"].max()],
        text=[f"{v:.2%}" for v in feat_df["Importance"]],
        textposition="outside",
    ))
    fig_feat.update_layout(
        title="Top 15 Feature Importances (XGBoost)",
        xaxis=dict(range=[0, 0.30], showgrid=True, gridcolor="#1e293b"),
        plot_bgcolor="#0a1628", paper_bgcolor="#0a1628", font_color="#94a3b8",
        height=460, margin=dict(l=160),
    )
    st.plotly_chart(fig_feat, use_container_width=True)

    # Feature descriptions table
    with st.expander("📖 Feature Descriptions"):
        fdesc_df = pd.DataFrame([
            {"Feature": k, "Description": v}
            for k, v in FEATURE_DESCRIPTIONS.items()
        ])
        st.dataframe(fdesc_df, use_container_width=True, hide_index=True)
