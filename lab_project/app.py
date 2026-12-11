"""Aplikasi Streamlit: Prediksi Niat Pembelian Pengunjung Toko Online.
"""
import html
import json
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import auc, precision_recall_curve, roc_curve

BASE = Path(__file__).parent
OUT = BASE / "outputs"
ART = OUT / "artifacts"

st.set_page_config(page_title="Prediksi Niat Pembelian", page_icon="🛒", layout="wide",
                   initial_sidebar_state="expanded")

_css = BASE / "style.css"
if _css.exists():
    # Markdown Streamlit memotong blok HTML di baris kosong, jadi komentar dan baris kosong dibuang dulu.
    _txt = re.sub(r"/\*.*?\*/", "", _css.read_text(encoding="utf-8"), flags=re.S)
    _txt = "\n".join(line for line in _txt.splitlines() if line.strip())
    st.markdown(f"<style>\n{_txt}\n</style>", unsafe_allow_html=True)

DT, KNN, SVM = "Decision Tree", "KNN", "SVM (RBF)"
COLORS = {DT: "#4f46e5", KNN: "#f59e0b", SVM: "#0d9488"}
SHORT = {DT: "dt", KNN: "knn", SVM: "svm"}
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]
SPECIAL = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# ------------------------------------------------------------------ memuat artefak
REQUIRED = [ART / "all_models.joblib", ART / "training_artifacts.json", ART / "test_scores.csv",
            OUT / "sample_for_app.csv"]
if any(not p.exists() for p in REQUIRED):
    st.error("Artefak hasil training belum lengkap di folder `outputs/`.")
    st.info("Jalankan seluruh sel `mini_project_online_shoppers.ipynb` (Run All) dengan file "
            "`online_shoppers_intention.csv` di folder yang sama sampai bagian **9b**, lalu muat ulang halaman ini.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(ART / "all_models.joblib")


@st.cache_data
def load_art():
    return json.loads((ART / "training_artifacts.json").read_text(encoding="utf-8"))


@st.cache_data
def load_scores():
    return pd.read_csv(ART / "test_scores.csv")


@st.cache_data
def load_sample():
    return pd.read_csv(OUT / "sample_for_app.csv")


bundle = load_bundle()
MODELS = bundle["models"]
NAMES = list(MODELS)
CHOSEN = bundle["chosen"]
INPUT_COLS = bundle["input_columns"]
CAT, NUM, BIN = bundle["cat_cols"], bundle["num_cols"], bundle["bin_cols"]
art = load_art()
TM = pd.DataFrame(art["test_metrics"]).set_index("Model")
TS = load_scores()


# ------------------------------------------------------------------ util tampilan
def idn(x, nd=2):
    """Format angka gaya Indonesia: 1.234,56"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def esc(s):
    return html.escape(str(s))


def md(h):
    st.markdown(h, unsafe_allow_html=True)


def kpi(label, value, sub="", tone=""):
    cls = f"kpi kpi-{tone}" if tone else "kpi"
    return (f'<div class="{cls}"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def badge(text, kind):
    return f'<span class="badge badge-{kind}">{esc(text)}</span>'


def section(title, sub=""):
    md(f'<div class="section-title">{esc(title)}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""))


def note(text, kind=""):
    md(f'<div class="note {kind}">{text}</div>')


def step(n, title, body=""):
    md(f'<div class="step"><div class="step-no">{n}</div><div><div class="step-title">{esc(title)}</div>'
       f'<div class="step-body">{body}</div></div></div>')


def style_fig(fig, h=360):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0f172a"),
                      legend=dict(orientation="h", y=-0.22), title_font_size=15,
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def pc(fig, key):
    st.plotly_chart(fig, width="stretch", key=key)


def df_show(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


# ------------------------------------------------------------------ logika model
def norm_df(df):
    d = df.copy()
    for c in CAT:
        d[c] = d[c].astype(str)
    return d


def build_row(values):
    """Satu baris input persis seperti saat training (termasuk 3 fitur bentukan)."""
    r = dict(values)
    r["TotalPages"] = r["Administrative"] + r["Informational"] + r["ProductRelated"]
    r["TotalDuration"] = r["Administrative_Duration"] + r["Informational_Duration"] + r["ProductRelated_Duration"]
    r["AvgTimePerPage"] = r["TotalDuration"] / r["TotalPages"] if r["TotalPages"] > 0 else np.nan
    for c in CAT:
        r[c] = str(r[c])
    r["Weekend"] = int(r["Weekend"])
    return pd.DataFrame([r])[INPUT_COLS]


def native_score(name, X):
    """Skor asli model: probabilitas (DT, KNN) atau margin f(x) (SVM)."""
    m = MODELS[name]
    return m.decision_function(X) if name == SVM else m.predict_proba(X)[:, 1]


def status_of(name, label, native):
    strong = native >= 1.0 if name == SVM else native >= 0.75
    mid = native > -1.0 if name == SVM else native >= 0.25
    if label == 1 and strong:
        return "Sangat berpotensi membeli", "hot"
    if label == 1:
        return "Berpotensi membeli", "warm"
    if mid:
        return "Peluang kecil", "cool"
    return "Kecil kemungkinan membeli", "cold"


ACTIONS = {
    "hot": "Sesi hampir pasti berujung pembelian. Permudah jalur checkout (tombol beli cepat, pengingat keranjang) "
           "dan hindari memberi diskon besar yang tidak perlu.",
    "warm": "Sesi menunjukkan minat. Tampilkan rekomendasi produk terkait atau tawarkan chat bantuan untuk mendorong ke checkout.",
    "cool": "Minat masih rendah. Pertimbangkan intervensi ringan, misalnya pop-up saat pengunjung akan keluar atau pengingat lewat remarketing.",
    "cold": "Peluang pembelian rendah. Tidak perlu intervensi khusus; sumber daya promosi lebih baik diarahkan ke sesi lain.",
}


def run_all(row):
    out = {}
    for n, m in MODELS.items():
        label = int(m.predict(row)[0])
        native = float(native_score(n, row)[0])
        text, kind = status_of(n, label, native)
        out[n] = dict(label=label, native=native, text=text, kind=kind)
    return out


def score_txt(name, native):
    return f"f(x) = {native:+.2f}".replace(".", ",") if name == SVM else f"{idn(native * 100, 1)}%"


# ------------------------------------------------------------------ perhitungan rinci
def preprocess_view(m, row):
    prep = m.named_steps["prep"]
    num_pipe = prep.named_transformers_["num"]
    imp, sc = num_pipe.named_steps["imputer"], num_pipe.named_steps["scaler"]
    raw = row[NUM].iloc[0].astype(float).values
    used = np.where(np.isnan(raw), imp.statistics_, raw)
    z = (used - sc.mean_) / sc.scale_
    num_df = pd.DataFrame({"fitur": NUM, "raw": raw, "used": used, "mean": sc.mean_, "std": sc.scale_, "z": z})
    cat_enc = prep.named_transformers_["cat"].named_steps["onehot"]
    cat_rows = []
    for col, cats in zip(CAT, cat_enc.categories_):
        v = str(row[col].iloc[0])
        cat_rows.append({"Kolom": col, "Nilai input": v, "Kolom one-hot aktif": f"{col}_{v}" if v in list(cats) else "(tidak dikenal, semua 0)",
                         "Jumlah kategori": len(cats)})
    Xt = np.asarray(prep.transform(row), dtype=float)
    return num_df, pd.DataFrame(cat_rows), Xt, list(prep.get_feature_names_out())


def split_text(fname, thr, xz, left, num_df):
    kind, col = fname.split("__", 1)
    if kind == "num":
        r = num_df.set_index("fitur").loc[col]
        thr_raw, x_raw = thr * r["std"] + r["mean"], xz * r["std"] + r["mean"]
        rule = f"{col} ≤ {idn(thr_raw)}"
        return rule, f"{col} = {idn(x_raw)}", left
    base = next((c for c in CAT if col.startswith(c + "_")), col)
    val = col[len(base) + 1:] if base in CAT else col
    if kind == "bin":
        base, val = col, "1"
    rule = f"{base} = {val} ?"
    # skala one-hot: nilai 1 berarti kategori itu aktif, jadi cabang kanan (>0,5) = "ya"
    return rule, f"{base} = {val}: {'tidak' if xz <= thr else 'ya'}", not left


def calc_dt(m, Xt, names, num_df):
    clf = m.named_steps["clf"]
    tree = clf.tree_
    path = clf.decision_path(Xt).indices
    rows, bullets = [], []
    dot = ['digraph P {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.4;',
           'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#6366f1", fillcolor="#eef2ff"];',
           'edge [color="#64748b", fontname="Helvetica", fontsize=10];']
    for i, nid in enumerate(path[:-1]):
        f, thr = tree.feature[nid], tree.threshold[nid]
        xz = Xt[0, f]
        left = xz <= thr
        rule, shown, yes = split_text(names[f], thr, xz, left, num_df)
        if names[f].startswith("num__"):
            answer = "Ya" if left else "Tidak"
        else:
            answer = "Ya" if yes else "Tidak"
        rows.append({"Node": int(nid), "Pertanyaan": rule, "Nilai sesi ini": shown, "Jawaban": answer,
                     "Lanjut ke node": int(tree.children_left[nid] if left else tree.children_right[nid])})
        bullets.append(f"{shown} → pertanyaan “{rule}” dijawab <b>{answer}</b>")
        dot.append(f'n{i} [label="{rule}\\n{shown}"];')
        dot.append(f'n{i} -> n{i + 1} [label="{answer}"];')
    leaf = int(path[-1])
    v = tree.value[leaf][0]
    v = v / v.sum()
    p_manual = float(v[list(clf.classes_).index(1)])
    p_model = float(clf.predict_proba(Xt)[0, 1])
    tone = "#bbf7d0" if p_model > 0.5 else "#e2e8f0"
    dot.append(f'n{len(rows)} [label="Daun #{leaf}\\nP(beli) = {idn(p_manual * 100, 1)}%\\n{int(tree.n_node_samples[leaf])} sampel latih", '
               f'fillcolor="{tone}", color="#16a34a", penwidth=2];')
    dot.append("}")
    return dict(kind=DT, rows=pd.DataFrame(rows), dot="\n".join(dot), leaf=leaf, n_leaf=int(tree.n_node_samples[leaf]),
                p_manual=p_manual, p_model=p_model, bullets=bullets, native=p_model, diff=abs(p_manual - p_model))


def calc_knn(m, Xt):
    clf = m.named_steps["clf"]
    k = clf.n_neighbors
    dist, idx = clf.kneighbors(Xt, n_neighbors=k)
    d, idx = dist[0], idx[0]
    labels = clf.classes_[clf._y[idx]]
    if clf.weights == "distance":
        w = (d == 0).astype(float) if (d == 0).any() else 1.0 / d
    else:
        w = np.ones(k)
    p_manual = float((w * (labels == 1)).sum() / w.sum())
    p_model = float(clf.predict_proba(Xt)[0, 1])
    df = pd.DataFrame({"Peringkat": np.arange(1, k + 1), "Jarak Euclidean": d, "Label tetangga": np.where(labels == 1, "Beli", "Tidak beli"),
                       "Bobot w": w, "Kontribusi ke 'Beli'": w * (labels == 1)})
    bullets = [f"{int((labels == 1).sum())} dari {k} tetangga terdekat berlabel <b>Beli</b>; jarak terdekat {idn(d[0])} di ruang {Xt.shape[1]} dimensi",
               f"Pembobotan: <b>{'1/jarak (tetangga lebih dekat lebih berpengaruh)' if clf.weights == 'distance' else 'seragam'}</b>"]
    return dict(kind=KNN, table=df, k=k, weights=clf.weights, p_manual=p_manual, p_model=p_model,
                bullets=bullets, native=p_model, diff=abs(p_manual - p_model), labels=labels, d=d, w=w)


def calc_svm(m, Xt):
    clf = m.named_steps["clf"]
    sv, a, b = clf.support_vectors_, clf.dual_coef_[0], float(clf.intercept_[0])
    gamma = float(getattr(clf, "_gamma", clf.gamma if not isinstance(clf.gamma, str) else 1.0))
    d2 = ((sv - Xt) ** 2).sum(axis=1)
    kern = np.exp(-gamma * d2)
    contrib = a * kern
    f_manual = float(contrib.sum() + b)
    f_model = float(clf.decision_function(Xt)[0])
    pos, neg = float(contrib[contrib > 0].sum()), float(contrib[contrib < 0].sum())
    order = np.argsort(-np.abs(contrib))[:10]
    df = pd.DataFrame({"SV ke-": order + 1, "Kelas SV": np.where(a[order] > 0, "Beli", "Tidak beli"), "α·y": a[order],
                       "‖x_i − x‖²": d2[order], "K = exp(−γ·‖·‖²)": kern[order], "Kontribusi α·y·K": contrib[order]})
    bullets = [f"Jumlah kontribusi positif (mendukung ‘Beli’) = <b>{idn(pos)}</b>, negatif = <b>{idn(neg)}</b>, intercept b = <b>{idn(b)}</b>",
               f"f(x) = {idn(pos)} + ({idn(neg)}) + ({idn(b)}) = <b>{idn(f_manual)}</b> → {'positif, kelas Beli' if f_manual > 0 else 'negatif, kelas Tidak beli'}"]
    return dict(kind=SVM, table=df, gamma=gamma, b=b, n_sv=len(a), pos=pos, neg=neg, f_manual=f_manual, f_model=f_model,
                bullets=bullets, native=f_model, diff=abs(f_manual - f_model), top=contrib[order], top_a=a[order])


def calc_model(name, row):
    m = MODELS[name]
    num_df, cat_df, Xt, names = preprocess_view(m, row)
    if name == DT:
        c = calc_dt(m, Xt, names, num_df)
    elif name == KNN:
        c = calc_knn(m, Xt)
    else:
        c = calc_svm(m, Xt)
    c.update(num_df=num_df, cat_df=cat_df, Xt=Xt, names=names, dim=Xt.shape[1])
    return c


# ------------------------------------------------------------------ input & presets
DEFAULTS = {
    "Administrative": 0, "Administrative_Duration": 0.0, "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 10, "ProductRelated_Duration": 300.0, "BounceRates": 0.02, "ExitRates": 0.04,
    "PageValues": 0.0, "SpecialDay": 0.0, "Month": "Nov", "VisitorType": "Returning_Visitor", "Weekend": False,
    "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
}
INT_FIELDS = {"Administrative", "Informational", "ProductRelated", "OperatingSystems", "Browser", "Region", "TrafficType"}
FLOAT_FIELDS = {"Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "BounceRates",
                "ExitRates", "PageValues", "SpecialDay"}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(f"f_{_k}", _v)
st.session_state.setdefault("actual", None)


def apply_preset(row):
    for k in DEFAULTS:
        v = row[k]
        if k in INT_FIELDS:
            v = int(v)
        elif k in FLOAT_FIELDS:
            v = float(v)
        elif k == "Weekend":
            v = bool(int(v))
        else:
            v = str(v)
        st.session_state[f"f_{k}"] = v
    st.session_state["actual"] = int(row["Revenue"]) if "Revenue" in row else None


def apply_random():
    s = load_sample()
    apply_preset(s.iloc[random.randrange(len(s))].to_dict())


def reset_form():
    for k, v in DEFAULTS.items():
        st.session_state[f"f_{k}"] = v
    st.session_state["actual"] = None


def clear_actual():
    st.session_state["actual"] = None


@st.cache_data
def pick_presets():
    s = norm_df(load_sample())
    p = native_score(CHOSEN, s[INPUT_COLS])
    s = s.assign(_p=p)
    pos = s[s["Revenue"] == 1].sort_values("_p", ascending=False)
    strong = pos[pos["_p"] >= 0.6]
    pos_row = (strong if len(strong) else pos).iloc[len(strong if len(strong) else pos) // 2]
    neg = s[s["Revenue"] == 0].sort_values("_p")
    neg_row = neg.iloc[len(neg) // 4]
    return pos_row.to_dict(), neg_row.to_dict()


@st.cache_data
def batch_eval():
    s = norm_df(load_sample())
    X = s[INPUT_COLS]
    out = s[["Month", "VisitorType", "PageValues", "ExitRates", "Revenue"]].copy().rename(columns={"Revenue": "aktual"})
    for n, m in MODELS.items():
        out[f"label_{SHORT[n]}"] = m.predict(X).astype(int)
        out[f"score_{SHORT[n]}"] = native_score(n, X)
    return out.reset_index(drop=True)


def confusion_tag(actual, pred):
    if actual == 1 and pred == 1:
        return "TP", "Benar: pembeli terdeteksi", "ok"
    if actual == 0 and pred == 0:
        return "TN", "Benar: bukan pembeli", "ok"
    if actual == 0 and pred == 1:
        return "FP", "Alarm palsu: diprediksi beli, ternyata tidak", "bad"
    return "FN", "Terlewat: pembeli tidak terdeteksi", "bad"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    md('<div class="brand"><div class="brand-logo">🛒</div><div><div class="brand-title">Niat Pembelian</div>'
       '<div class="brand-sub">Mini Project Machine Learning</div></div></div>')
    PAGES = ["🏠  Ringkasan", "🧪  Training Model", "🎛️  Simulasi & Perhitungan", "📈  Evaluasi Model", "ℹ️  Tentang"]
    page = st.radio("Navigasi", PAGES, label_visibility="collapsed", key="page")
    st.divider()
    r = TM.loc[CHOSEN]
    md(f'<div class="side-card"><b>Model terpilih</b><br>{esc(CHOSEN)}<br>'
       f'F1 test {idn(r["F1"], 3)} · Recall {idn(r["Recall"], 3)}<br>'
       f'<span style="opacity:.75">dipilih dari F1 cross-validation, bukan dari test set</span></div>')


# ================================================================== HALAMAN
def page_ringkasan():
    d = art["data"]
    md('<div class="hero"><h1>Prediksi Niat Pembelian Pengunjung Toko Online</h1>'
       '<p>Membandingkan tiga algoritma (Decision Tree, KNN, SVM) untuk memprediksi apakah satu sesi kunjungan '
       'berakhir dengan pembelian. Lengkap dengan diagram proses training, perhitungan langkah demi langkah, dan simulasi.</p>'
       '<div class="chips"><span class="chip">Dataset: Online Shoppers Purchasing Intention</span>'
       '<span class="chip">Target: Revenue</span><span class="chip">Pipeline + GridSearchCV</span></div></div>')
    c = st.columns(4)
    c[0].markdown(kpi("Sesi setelah dibersihkan", idn(d["n_clean"], 0), f'{idn(d["n_dup"], 0)} duplikat dibuang dari {idn(d["n_raw"], 0)}'), unsafe_allow_html=True)
    c[1].markdown(kpi("Sesi berakhir membeli", f'{idn(d["pos_rate"] * 100, 1)}%', f'{idn(d["n_pos"], 0)} sesi · kelas tidak seimbang', "amber"), unsafe_allow_html=True)
    c[2].markdown(kpi("Fitur dipakai", str(len(d["num_cols"]) + len(d["cat_cols"]) + len(d["bin_cols"])), "17 asli + 3 fitur bentukan", "teal"), unsafe_allow_html=True)
    c[3].markdown(kpi("F1 terbaik (test)", idn(TM["F1"].max(), 3), f'{esc(TM["F1"].idxmax())} · recall {idn(TM.loc[TM["F1"].idxmax(), "Recall"], 3)}', "violet"), unsafe_allow_html=True)

    section("Mengenal data", "Empat diagram berikut menjelaskan mengapa masalah ini menantang dan fitur mana yang paling informatif.")
    e = art["eda"]
    g1, g2 = st.columns(2)
    with g1:
        fig = go.Figure(go.Pie(labels=["Tidak membeli", "Membeli"], values=[d["n_clean"] - d["n_pos"], d["n_pos"]], hole=0.62,
                               marker=dict(colors=["#cbd5e1", "#4f46e5"]), textinfo="label+percent", sort=False))
        fig.update_layout(title="Distribusi kelas (target Revenue)", showlegend=False)
        pc(style_fig(fig, 340), "eda_donut")
    with g2:
        fig = go.Figure(go.Bar(x=[x["group"] for x in e["pagevalues"]], y=[x["rate"] * 100 for x in e["pagevalues"]],
                               marker_color="#4f46e5", text=[f'{x["n"]:,} sesi'.replace(",", ".") for x in e["pagevalues"]], textposition="outside"))
        fig.update_layout(title="Tingkat pembelian menurut PageValues", yaxis_title="% sesi membeli", xaxis_title="Rentang PageValues")
        fig.update_yaxes(range=[0, 100])
        pc(style_fig(fig, 340), "eda_pv")
    g3, g4 = st.columns(2)
    with g3:
        fig = go.Figure(go.Bar(x=[x["group"] for x in e["month"]], y=[x["rate"] * 100 for x in e["month"]],
                               marker_color=["#f59e0b" if x["group"] == "Nov" else "#a5b4fc" for x in e["month"]]))
        fig.update_layout(title="Tingkat pembelian per bulan", yaxis_title="% sesi membeli")
        pc(style_fig(fig, 320), "eda_month")
    with g4:
        fig = go.Figure(go.Bar(x=[x["group"] for x in e["visitor"]], y=[x["rate"] * 100 for x in e["visitor"]],
                               marker_color="#0d9488", text=[f'{x["n"]:,} sesi'.replace(",", ".") for x in e["visitor"]], textposition="outside"))
        fig.update_layout(title="Tingkat pembelian per tipe pengunjung", yaxis_title="% sesi membeli")
        fig.update_yaxes(range=[0, 40])
        pc(style_fig(fig, 320), "eda_visitor")

    note("<b>Cara membaca.</b> Sesi dengan PageValues = 0 hampir tidak pernah membeli, sedangkan sesi dengan PageValues tinggi "
         "sebagian besar membeli. Itu sebabnya fitur ini mendominasi model, tetapi nilainya baru terisi setelah pengunjung melihat "
         "halaman bernilai (potensi leakage untuk prediksi real-time).", "warn")

    section("Menu aplikasi")
    cc = st.columns(4)
    cards = [("🧪 Training Model", "Alur training, hasil grid search, learning curve, skor per fold, dan struktur pohon."),
             ("🎛️ Simulasi & Perhitungan", "Isi data sesi, lihat status prediksi, dan telusuri perhitungan tiap model."),
             ("📈 Evaluasi Model", "Perbandingan metrik, kurva ROC/PR, confusion matrix, dan simulasi ambang."),
             ("ℹ️ Tentang", "Ringkasan data, metode, dan keterbatasan untuk laporan.")]
    for col, (t, s) in zip(cc, cards):
        col.markdown(f'<div class="card"><h4>{t}</h4><p>{s}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ training
def flow_dot():
    d, tun = art["data"], art["tuning"]
    n = lambda x: idn(x, 0)
    L = ['digraph G {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.45; ranksep=0.4;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=15, margin="0.14,0.08", color="#6366f1", fillcolor="#eef2ff", penwidth=1.5];',
         'edge [color="#64748b", fontname="Helvetica", fontsize=13];',
         f'clean [label="Dataset {n(d["n_raw"])} sesi\\n{n(d["n_dup"])} duplikat dibuang\\n= {n(d["n_clean"])} sesi"];',
         'split [label="Split stratified\\n80 : 20", fillcolor="#fef3c7", color="#f59e0b"];',
         f'train [label="Train\\n{n(d["n_train"])} sesi\\n{idn(d["train_pos_rate"] * 100, 1)}% pembeli"];',
         f'test [label="Test (disimpan)\\n{n(d["n_test"])} sesi\\n{idn(d["test_pos_rate"] * 100, 1)}% pembeli", fillcolor="#fef3c7", color="#f59e0b"];',
         'prep [label="Preprocessing\\nmedian / modus\\nStandardScaler · one-hot", fillcolor="#ccfbf1", color="#0d9488"];']
    for nm, key in [(DT, "dt"), (KNN, "knn"), (SVM, "svm")]:
        strat = {"baseline": "tanpa penyeimbangan", "class_weight": "class weight", "smote": "SMOTE"}[tun[nm]["strategy"]]
        L.append(f'{key} [label="{nm}\\nstrategi: {strat}", fillcolor="{ {DT: "#e0e7ff", KNN: "#fef3c7", SVM: "#ccfbf1"}[nm] }"];')
    L += ['gs [label="GridSearchCV\\nStratified 5-Fold, skor F1\\n→ model terbaik (refit)", fillcolor="#fce7f3", color="#db2777"];',
          'eval [label="Evaluasi test\\n(satu kali)", fillcolor="#dcfce7", color="#16a34a"];',
          'clean -> split; split -> train; split -> test [style=dashed];',
          'train -> prep; prep -> dt; prep -> knn; prep -> svm; dt -> gs; knn -> gs; svm -> gs;',
          'gs -> eval; test -> eval [style=dashed];', '}']
    return "\n".join(L)


def page_training():
    md('<div class="page-title">🧪 Training Model</div><div class="page-sub">Bagaimana ketiga model dilatih, dipilih parameternya, dan diperiksa stabilitasnya. Semua diagram dibuat dari hasil training sungguhan.</div>')
    t1, t2, t3, t4, t5 = st.tabs(["Alur", "Data & Imbalance", "Tuning", "Stabilitas & Learning Curve", "Struktur Pohon"])
    d, tun = art["data"], art["tuning"]

    with t1:
        section("Alur training", "Preprocessing dan penyeimbangan kelas dilakukan di dalam pipeline, hanya pada data latih di setiap fold (tanpa kebocoran ke test).")
        st.graphviz_chart(flow_dot())
        rows = []
        for n in NAMES:
            t = tun[n]
            rows.append({"Model": n, "Strategi imbalance": t["strategy"], "Parameter terbaik": ", ".join(f"{k}={v}" for k, v in t["best_params"].items()),
                         "F1 CV (rata-rata ± SD)": f'{idn(t["cv_mean"], 3)} ± {idn(t["cv_sd"], 3)}'})
        df_show(pd.DataFrame(rows))

    with t2:
        section("Pembagian data", "Stratified: proporsi pembeli sama di train dan test.")
        fig = go.Figure()
        for lbl, col, key in [("Tidak membeli", "#cbd5e1", 0), ("Membeli", "#4f46e5", 1)]:
            vals = []
            for nrow, rate in [(d["n_train"], d["train_pos_rate"]), (d["n_test"], d["test_pos_rate"])]:
                vals.append(round(nrow * (rate if key else 1 - rate)))
            fig.add_bar(name=lbl, x=["Train", "Test"], y=vals, marker_color=col, text=[idn(v, 0) for v in vals], textposition="inside")
        fig.update_layout(barmode="stack", title="Jumlah sesi per kelas", yaxis_title="Sesi")
        pc(style_fig(fig, 340), "tr_split")

        section("Eksperimen penanganan imbalance", "Parameter bawaan, dinilai dengan Stratified 5-Fold CV pada data latih. Strategi dengan F1 tertinggi dipakai saat tuning.")
        imb = pd.DataFrame(art["imbalance"])
        fig = make_subplots(rows=1, cols=3, subplot_titles=["F1 (CV)", "Recall (CV)", "Precision (CV)"], shared_yaxes=True)
        scol = {"baseline": "#94a3b8", "class_weight": "#4f46e5", "smote": "#f59e0b"}
        for j, metric in enumerate(["F1 (CV)", "Recall (CV)", "Precision (CV)"], start=1):
            for strat, g in imb.groupby("Strategi", sort=False):
                fig.add_bar(x=g["Model"], y=g[metric], name=strat, marker_color=scol.get(strat), showlegend=(j == 1),
                            legendgroup=strat, row=1, col=j)
        fig.update_layout(barmode="group")
        pc(style_fig(fig, 360), "tr_imb")
        show = imb.copy()
        for c in ["F1 (CV)", "Recall (CV)", "Precision (CV)"]:
            show[c] = show[c].map(lambda v: idn(v, 3))
        show["Waktu (s)"] = show["Waktu (s)"].map(lambda v: idn(v, 1))
        df_show(show)
        note("Pada Decision Tree selisih antar strategi sangat kecil (kurang dari 0,01 F1), jadi pemenang SMOTE di sini hampir seri. "
             "Pada SVM, class weight dan SMOTE sama-sama memperbaiki F1 jauh dari baseline.")

    with t3:
        section("Hasil grid search", "Setiap sel/titik adalah rata-rata F1 dari 5 fold. Bintang menandai kombinasi terbaik.")
        g = pd.DataFrame(tun[DT]["grid"])
        g["max_depth"] = g["max_depth"].astype(str)
        depth_order = [x for x in ["3", "5", "7", "10", "None"] if x in set(g["max_depth"])]
        piv = g.pivot(index="max_depth", columns="min_samples_leaf", values="mean").reindex(depth_order)
        best = tun[DT]["best_params"]
        text = [[f"{v:.3f}" + (" ★" if (str(i) == str(best["max_depth"]) and int(c) == int(best["min_samples_leaf"])) else "") for c, v in zip(piv.columns, rowv)]
                for i, rowv in zip(piv.index, piv.values)]
        fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns], y=list(piv.index), text=text, texttemplate="%{text}",
                                   colorscale="Viridis", colorbar=dict(title="F1")))
        fig.update_layout(title="Decision Tree: max_depth × min_samples_leaf", xaxis_title="min_samples_leaf", yaxis_title="max_depth")
        fig.update_xaxes(type="category"); fig.update_yaxes(type="category", autorange="reversed")
        pc(style_fig(fig, 340), "tr_grid_dt")

        c1, c2 = st.columns(2)
        with c1:
            gk = pd.DataFrame(tun[KNN]["grid"])
            fig = go.Figure()
            for w, gg in gk.groupby("weights"):
                gg = gg.sort_values("n_neighbors")
                fig.add_scatter(x=gg["n_neighbors"], y=gg["mean"], mode="lines+markers", name=f"weights = {w}")
            bk = tun[KNN]["best_params"]
            fig.add_scatter(x=[bk["n_neighbors"]], y=[tun[KNN]["cv_mean"]], mode="markers", name="terbaik",
                            marker=dict(symbol="star", size=16, color="#e11d48"))
            fig.update_layout(title="KNN: jumlah tetangga (k)", xaxis_title="k", yaxis_title="F1 CV")
            pc(style_fig(fig, 340), "tr_grid_knn")
        with c2:
            gs_ = pd.DataFrame(tun[SVM]["grid"])
            gs_["gamma"] = gs_["gamma"].astype(str)
            pv = gs_.pivot(index="C", columns="gamma", values="mean").sort_index()
            bs = tun[SVM]["best_params"]
            text = [[f"{v:.3f}" + (" ★" if (float(i) == float(bs["C"]) and str(c) == str(bs["gamma"])) else "") for c, v in zip(pv.columns, rowv)]
                    for i, rowv in zip(pv.index, pv.values)]
            fig = go.Figure(go.Heatmap(z=pv.values, x=list(pv.columns), y=[str(i) for i in pv.index], text=text, texttemplate="%{text}",
                                       colorscale="Viridis", colorbar=dict(title="F1")))
            fig.update_layout(title="SVM RBF: C × gamma", xaxis_title="gamma", yaxis_title="C")
            fig.update_yaxes(type="category", autorange="reversed")
            pc(style_fig(fig, 340), "tr_grid_svm")

    with t4:
        section("Skor F1 per fold", "Sebaran skor 5 fold pada parameter terbaik. Kotak sempit berarti model stabil.")
        fig = go.Figure()
        for n in NAMES:
            fig.add_box(y=tun[n]["folds"], name=n, boxpoints="all", jitter=0.4, pointpos=0, marker_color=COLORS[n], line_color=COLORS[n])
        fig.update_layout(title="F1 per fold (Stratified 5-Fold)", yaxis_title="F1", showlegend=False)
        pc(style_fig(fig, 340), "tr_folds")

        section("Learning curve", "Jarak antara garis train dan validasi menunjukkan overfitting; garis yang masih naik berarti tambahan data masih membantu.")
        fig = make_subplots(rows=1, cols=3, subplot_titles=NAMES, shared_yaxes=True)
        for j, n in enumerate(NAMES, start=1):
            lc = art["learning_curve"][n]
            sizes = lc["sizes"]
            for key, label, col in [("train", "Train", "#4f46e5"), ("val", "Validasi (CV)", "#f59e0b")]:
                arr = np.array(lc[key])
                mu, sd = arr.mean(axis=1), arr.std(axis=1)
                fig.add_scatter(x=sizes, y=mu + sd, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", row=1, col=j)
                fig.add_scatter(x=sizes, y=mu - sd, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=("rgba(79,70,229,.15)" if key == "train" else "rgba(245,158,11,.18)"),
                                showlegend=False, hoverinfo="skip", row=1, col=j)
                fig.add_scatter(x=sizes, y=mu, mode="lines+markers", name=label, line=dict(color=col), showlegend=(j == 1), legendgroup=key, row=1, col=j)
            fig.update_xaxes(title_text="Jumlah data latih", row=1, col=j)
        fig.update_yaxes(title_text="F1 (kelas pembeli)", row=1, col=1)
        pc(style_fig(fig, 380), "tr_lc")
        gap = {n: np.mean(art["learning_curve"][n]["train"][-1]) - np.mean(art["learning_curve"][n]["val"][-1]) for n in NAMES}
        worst = max(gap, key=gap.get)
        note(f"Selisih train–validasi pada data terbanyak: " + ", ".join(f"<b>{n}</b> {idn(v, 3)}" for n, v in gap.items()) +
             f". <b>{worst}</b> paling overfit (menghafal data latih), sedangkan Decision Tree dan SVM jauh lebih seimbang.", "warn" if gap[worst] > 0.2 else "")

    with t5:
        section("Struktur Decision Tree (3 level teratas)", "Warna biru = cenderung ‘Beli’, oranye = ‘Tidak beli’. Ambang pada fitur numerik berada pada skala z-score (setelah StandardScaler).")
        st.graphviz_chart(art["tree_dot"])
        st.caption(f'Pohon penuh: kedalaman {art["tree_depth"]}, {art["tree_leaves"]} daun. "samples" dalam persen karena memakai proporsi; '
                   'jumlah sampel mencakup data sintetis hasil SMOTE.')
        fi = pd.Series(art["feature_importance"]).sort_values().tail(10)
        fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h", marker_color="#4f46e5"))
        fig.update_layout(title="10 fitur terpenting (Decision Tree)", xaxis_title="Importance")
        pc(style_fig(fig, 380), "tr_imp")


# ------------------------------------------------------------------ simulasi
def sweep_values(feature, base):
    spec = {"PageValues": (0, 100), "ExitRates": (0, 0.2), "BounceRates": (0, 0.2), "ProductRelated": (0, 200),
            "ProductRelated_Duration": (0, 8000), "Administrative": (0, 20), "Informational": (0, 10)}
    if feature == "Month":
        return MONTHS
    if feature == "VisitorType":
        return VISITORS
    lo, hi = spec[feature]
    grid = np.linspace(lo, hi, 41)
    return np.unique(np.round(grid).astype(int)) if feature in INT_FIELDS else grid


def page_simulasi():
    md('<div class="page-title">🎛️ Simulasi & Perhitungan</div><div class="page-sub">Isi data satu sesi kunjungan, lihat status prediksi dari tiga model, lalu telusuri perhitungannya langkah demi langkah.</div>')
    pos_ex, neg_ex = pick_presets()
    b1, b2, b3, b4, _ = st.columns([1.5, 1.6, 1.6, 0.8, 1])
    b1.button("🎯 Contoh: calon pembeli", on_click=apply_preset, args=(pos_ex,))
    b2.button("🚪 Contoh: bukan pembeli", on_click=apply_preset, args=(neg_ex,))
    b3.button("🎲 Sesi acak (data test)", on_click=apply_random)
    b4.button("↺ Reset", on_click=reset_form)

    W = dict(on_change=clear_actual)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Aktivitas halaman**")
            st.number_input("Halaman administrasi dikunjungi", min_value=0, step=1, key="f_Administrative", **W)
            st.number_input("Durasi administrasi (detik)", min_value=0.0, step=10.0, key="f_Administrative_Duration", **W)
            st.number_input("Halaman informasi dikunjungi", min_value=0, step=1, key="f_Informational", **W)
            st.number_input("Durasi informasi (detik)", min_value=0.0, step=10.0, key="f_Informational_Duration", **W)
            st.number_input("Halaman produk dikunjungi", min_value=0, step=1, key="f_ProductRelated", **W)
            st.number_input("Durasi produk (detik)", min_value=0.0, step=10.0, key="f_ProductRelated_Duration", **W)
        with c2:
            st.markdown("**Metrik sesi**")
            st.number_input("Bounce rate", min_value=0.0, max_value=1.0, step=0.005, format="%.3f", key="f_BounceRates",
                            help="Proporsi pengunjung yang keluar setelah satu halaman.", **W)
            st.number_input("Exit rate", min_value=0.0, max_value=1.0, step=0.005, format="%.3f", key="f_ExitRates",
                            help="Proporsi keluar dari halaman-halaman yang dilihat.", **W)
            st.number_input("Page value", min_value=0.0, step=1.0, key="f_PageValues", **W,
                            help="Rata-rata nilai halaman yang dilihat sebelum transaksi (metrik Google Analytics). Fitur paling berpengaruh.")
            st.selectbox("Kedekatan hari spesial", SPECIAL, key="f_SpecialDay", **W,
                         help="Mendekati 1 = dekat hari spesial (mis. Valentine).")
        with c3:
            st.markdown("**Konteks pengunjung**")
            st.selectbox("Bulan", MONTHS, key="f_Month", **W)
            st.selectbox("Tipe pengunjung", VISITORS, key="f_VisitorType", **W)
            st.checkbox("Akhir pekan", key="f_Weekend", **W)
            st.number_input("Kode sistem operasi", min_value=1, max_value=8, step=1, key="f_OperatingSystems", **W)
            st.number_input("Kode browser", min_value=1, max_value=13, step=1, key="f_Browser", **W)
            st.number_input("Kode wilayah", min_value=1, max_value=9, step=1, key="f_Region", **W)
            st.number_input("Kode tipe trafik", min_value=1, max_value=20, step=1, key="f_TrafficType", **W)

    values = {k: st.session_state[f"f_{k}"] for k in DEFAULTS}
    row = build_row(values)
    res = run_all(row)
    main = st.radio("Model utama untuk penjelasan dan perhitungan", NAMES, index=NAMES.index(CHOSEN), horizontal=True, key="main_model")
    calc = calc_model(main, row)

    tab_hasil, tab_calc, tab_sweep, tab_batch = st.tabs(["✅ Hasil & Status", "🧮 Proses Perhitungan", "📉 Simulasi Sensitivitas", "🧪 Simulasi Massal"])

    # ---------------- hasil
    with tab_hasil:
        r = res[main]
        left, right = st.columns([1.25, 1])
        with left:
            label_txt = "MEMBELI" if r["label"] == 1 else "TIDAK MEMBELI"
            sub = "skor keyakinan model" if main == DT else ("skor probabilitas" if main == KNN else "margin ke batas keputusan")
            bullets = "".join(f"<li>{b}</li>" for b in calc["bullets"])
            md(f'<div class="result-card {r["kind"]}"><div class="result-model">{esc(main)} · prediksi: {label_txt}</div>'
               f'<div class="result-title">{esc(r["text"])}</div>'
               f'<div class="result-score">{score_txt(main, r["native"])}<small>{sub}</small></div>'
               f'<div class="result-action"><b>Saran tindak lanjut:</b> {ACTIONS[r["kind"]]}</div></div>')
            section("Keterangan hasil")
            md(f'<div class="card"><p>Alasan model {esc(main)} mengambil keputusan ini:</p><ul style="color:#475569;font-size:.92rem;line-height:1.7;margin:.4rem 0 0 0;">{bullets}</ul></div>')
        with right:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=(r["native"] if main == SVM else r["native"] * 100),
                number=dict(suffix="" if main == SVM else "%", valueformat=".2f" if main == SVM else ".1f"),
                title=dict(text="Margin f(x), batas keputusan = 0" if main == SVM else "Skor model, batas keputusan = 50%"),
                gauge=dict(axis=dict(range=[-3, 3] if main == SVM else [0, 100]), bar=dict(color=COLORS[main]),
                           steps=([dict(range=[-3, 0], color="#fee2e2"), dict(range=[0, 3], color="#dcfce7")] if main == SVM else
                                  [dict(range=[0, 25], color="#f1f5f9"), dict(range=[25, 50], color="#fef3c7"), dict(range=[50, 75], color="#ecfccb"), dict(range=[75, 100], color="#bbf7d0")]),
                           threshold=dict(line=dict(color="#0f172a", width=4), thickness=0.85, value=0 if main == SVM else 50))))
            pc(style_fig(fig, 330), "sim_gauge")

        section("Perbandingan tiga model", "Setiap model memakai aturan keputusan aslinya (DT dan KNN: probabilitas > 0,5; SVM: margin > 0).")
        cols = st.columns(3)
        for col, n in zip(cols, NAMES):
            rr = res[n]
            act = " active" if n == main else ""
            col.markdown(f'<div class="mini{act}"><div class="m-name"><span class="dot" style="background:{COLORS[n]}"></span>{esc(n)}</div>'
                         f'<div class="m-score">{score_txt(n, rr["native"])}</div>{badge(rr["text"], rr["kind"])}'
                         f'<div style="font-size:.8rem;color:#475569;margin-top:.45rem;">Prediksi: <b>{"Membeli" if rr["label"] else "Tidak membeli"}</b></div></div>',
                         unsafe_allow_html=True)
        votes = sum(res[n]["label"] for n in NAMES)
        if votes == 3:
            cons = "Konsensus: ketiga model memprediksi <b>membeli</b>."
        elif votes == 0:
            cons = "Konsensus: ketiga model memprediksi <b>tidak membeli</b>."
        else:
            cons = f"Model tidak sepakat: <b>{votes} dari 3</b> model memprediksi membeli. Sesi ini berada di wilayah abu-abu, perlu pertimbangan tambahan."
        md(f'<div class="consensus">{cons}</div>')

        if st.session_state.get("actual") is not None:
            a = st.session_state["actual"]
            tag, desc, kind = confusion_tag(a, res[main]["label"])
            md(f'<div class="note {"ok" if kind == "ok" else "warn"}"><b>Perbandingan dengan kenyataan.</b> Sesi ini diambil dari test set '
               f'(aktual: <b>{"membeli" if a else "tidak membeli"}</b>). {esc(main)} memprediksi <b>{"membeli" if res[main]["label"] else "tidak membeli"}</b> '
               f'→ {badge(tag, kind)} {esc(desc)}. Mengubah input akan melepas perbandingan ini.</div>')

    # ---------------- perhitungan
    with tab_calc:
        v = row.iloc[0]
        step(1, "Fitur bentukan", "Tiga fitur dihitung dari input. Fitur ini dihitung per baris, tanpa statistik dari data lain, sehingga aman dari kebocoran data.")
        pages = int(v["TotalPages"])
        avg = "tidak terdefinisi (halaman = 0), nanti diisi median" if pd.isna(v["AvgTimePerPage"]) else idn(v["AvgTimePerPage"])
        md('<div class="formula">'
           f'<b>TotalPages</b>      = Administrative + Informational + ProductRelated<br>'
           f'                = {int(values["Administrative"])} + {int(values["Informational"])} + {int(values["ProductRelated"])} = <b>{pages}</b><br>'
           f'<b>TotalDuration</b>   = {idn(values["Administrative_Duration"], 1)} + {idn(values["Informational_Duration"], 1)} + {idn(values["ProductRelated_Duration"], 1)} = <b>{idn(v["TotalDuration"], 1)} detik</b><br>'
           f'<b>AvgTimePerPage</b>  = TotalDuration / TotalPages = {idn(v["TotalDuration"], 1)} / {pages} = <b>{avg}</b></div>')

        step(2, "Preprocessing (memakai statistik data latih)",
             "Fitur numerik: nilai kosong diisi median, lalu distandarkan. Fitur kategorikal: diubah menjadi kolom one-hot (0/1).")
        st.latex(r"z = \dfrac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}")
        nd = calc["num_df"]
        show = pd.DataFrame({"Fitur": nd["fitur"], "x mentah": nd["raw"].map(lambda x: idn(x, 3)), "x dipakai": nd["used"].map(lambda x: idn(x, 3)),
                             "μ train": nd["mean"].map(lambda x: idn(x, 3)), "σ train": nd["std"].map(lambda x: idn(x, 3)),
                             "z": nd["z"].map(lambda x: idn(x, 3))})
        st.caption("x dipakai = x mentah, atau median train bila kosong. μ dan σ adalah rata-rata dan simpangan baku data latih.")
        cc1, cc2 = st.columns([1.75, 1])
        with cc1:
            df_show(show, height=460)
        with cc2:
            order = nd.reindex(nd["z"].abs().sort_values(ascending=True).index)
            fig = go.Figure(go.Bar(x=order["z"], y=order["fitur"], orientation="h",
                                   marker_color=["#4f46e5" if z >= 0 else "#f59e0b" for z in order["z"]]))
            fig.update_layout(title="z-score tiap fitur numerik", xaxis_title="z (jumlah σ dari rata-rata)")
            pc(style_fig(fig, 460), "calc_z")
        df_show(calc["cat_df"])
        st.caption(f'Hasil akhir preprocessing: vektor dengan <b>{calc["dim"]}</b> dimensi (13 numerik + 1 biner + kolom one-hot).'.replace("<b>", "").replace("</b>", ""))

        step(3, f"Perhitungan model: {main}", "")
        if main == DT:
            st.latex(r"P(\text{beli}) = \dfrac{\text{proporsi kelas ‘Beli’ pada daun tempat sesi berhenti}}{1}")
            md("Sesi menelusuri pohon dari akar ke daun. Setiap node mengajukan satu pertanyaan tentang fitur:")
            df_show(calc["rows"])
            st.graphviz_chart(calc["dot"])
            md(f'<div class="formula">Daun #{calc["leaf"]} → P(beli) = <b>{idn(calc["p_manual"], 4)}</b> ({idn(calc["p_manual"] * 100, 1)}%)<br>'
               f'predict_proba model = {idn(calc["p_model"], 4)} <span class="ok">✓ selisih {calc["diff"]:.1e}</span></div>')
            note("Karena Decision Tree dilatih dengan SMOTE, proporsi di daun dihitung dari data latih yang sudah diperbanyak secara sintetis. "
                 "Angkanya adalah skor untuk meranking sesi, bukan peluang pembelian sebenarnya.")
        elif main == KNN:
            st.latex(r"d(\mathbf{x},\mathbf{x}') = \sqrt{\sum_{j}(x_j - x'_j)^2} \qquad w_i = \dfrac{1}{d_i} \qquad P(\text{beli}) = \dfrac{\sum_i w_i\,[y_i = \text{Beli}]}{\sum_i w_i}")
            md(f"Jarak dihitung di ruang {calc['dim']} dimensi hasil preprocessing terhadap seluruh data latih. Diambil <b>k = {calc['k']}</b> tetangga terdekat.")
            tb = calc["table"].copy()
            tb["Jarak Euclidean"] = tb["Jarak Euclidean"].map(lambda x: idn(x, 4))
            tb["Bobot w"] = tb["Bobot w"].map(lambda x: idn(x, 4))
            tb["Kontribusi ke 'Beli'"] = tb["Kontribusi ke 'Beli'"].map(lambda x: idn(x, 4))
            df_show(tb)
            fig = go.Figure(go.Bar(x=[f"Tetangga {i}" for i in range(1, calc["k"] + 1)], y=calc["d"],
                                   marker_color=["#4f46e5" if l == 1 else "#cbd5e1" for l in calc["labels"]],
                                   text=["Beli" if l == 1 else "Tidak beli" for l in calc["labels"]], textposition="outside"))
            fig.update_layout(title="Jarak ke tetangga terdekat (biru = berlabel Beli)", yaxis_title="Jarak")
            pc(style_fig(fig, 320), "calc_knn")
            num = float(calc["table"]["Kontribusi ke 'Beli'"].sum())
            den = float(calc["w"].sum())
            md(f'<div class="formula">P(beli) = Σ(w·[Beli]) / Σw = {idn(num, 4)} / {idn(den, 4)} = <b>{idn(calc["p_manual"], 4)}</b><br>'
               f'predict_proba model = {idn(calc["p_model"], 4)} <span class="ok">✓ selisih {calc["diff"]:.1e}</span></div>')
        else:
            st.latex(r"f(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i \, e^{-\gamma \lVert \mathbf{x}_i - \mathbf{x} \rVert^2} + b")
            md(f"Model memiliki <b>{calc['n_sv']}</b> support vector. Parameter: γ = <b>{idn(calc['gamma'], 4)}</b>, b = <b>{idn(calc['b'], 4)}</b>. "
               f"Berikut 10 support vector dengan kontribusi terbesar terhadap f(x):")
            tb = calc["table"].copy()
            for c in ["α·y", "‖x_i − x‖²", "K = exp(−γ·‖·‖²)", "Kontribusi α·y·K"]:
                tb[c] = tb[c].map(lambda x: idn(x, 4))
            df_show(tb)
            fig = go.Figure(go.Bar(x=[f"SV {i}" for i in calc["table"]["SV ke-"]], y=calc["top"], marker_color=["#4f46e5" if c > 0 else "#f59e0b" for c in calc["top"]]))
            fig.update_layout(title="Kontribusi support vector terbesar (biru mendukung ‘Beli’)", yaxis_title="α·y·K")
            pc(style_fig(fig, 320), "calc_svm")
            md(f'<div class="formula">f(x) = Σ positif + Σ negatif + b = {idn(calc["pos"], 4)} + ({idn(calc["neg"], 4)}) + ({idn(calc["b"], 4)}) = <b>{idn(calc["f_manual"], 4)}</b><br>'
               f'decision_function model = {idn(calc["f_model"], 4)} <span class="ok">✓ selisih {calc["diff"]:.1e}</span></div>')

        step(4, "Keputusan dan status",
             "Aturan keputusan: " + ("probabilitas &gt; 0,5 → Membeli." if main != SVM else "f(x) &gt; 0 → Membeli."))
        r = res[main]
        thr_txt = f"{score_txt(main, r['native'])} {'>' if r['label'] else '≤'} {'0' if main == SVM else '50%'}"
        md(f'<div class="formula">{thr_txt}  →  prediksi = <b>{"MEMBELI" if r["label"] else "TIDAK MEMBELI"}</b></div>')
        md("Status: " + badge(r["text"], r["kind"]) + "&nbsp; Ambang status: ‘sangat berpotensi’ jika skor ≥ 75% (SVM: f ≥ 1), ‘peluang kecil’ jika skor ≥ 25% tetapi diprediksi tidak membeli (SVM: f &gt; −1).")

    # ---------------- sensitivitas
    with tab_sweep:
        section("Simulasi sensitivitas", "Ubah satu fitur sepanjang rentangnya, fitur lain tetap seperti di formulir. Garis putus-putus = batas keputusan, garis tegak = nilai saat ini.")
        feat = st.selectbox("Fitur yang diubah", ["PageValues", "ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration",
                                                   "Administrative", "Informational", "Month", "VisitorType"], key="sweep_feat")
        grid = sweep_values(feat, values)
        rows = []
        for g in grid:
            vv = dict(values)
            vv[feat] = (int(g) if feat in INT_FIELDS else (float(g) if feat in FLOAT_FIELDS else g))
            rows.append(build_row(vv))
        Xs = pd.concat(rows, ignore_index=True)
        fig = make_subplots(rows=1, cols=3, subplot_titles=NAMES)
        flips = {}
        for j, n in enumerate(NAMES, start=1):
            sc = native_score(n, Xs)
            lab = MODELS[n].predict(Xs)
            fig.add_scatter(x=list(grid), y=sc, mode="lines+markers", line=dict(color=COLORS[n], width=3), marker=dict(size=5), showlegend=False, row=1, col=j)
            fig.add_hline(y=0 if n == SVM else 0.5, line_dash="dash", line_color="#64748b", row=1, col=j)
            if feat not in ("Month", "VisitorType"):
                fig.add_vline(x=values[feat], line_color="#e11d48", opacity=.7, row=1, col=j)
            if n != SVM:
                fig.update_yaxes(range=[0, 1], row=1, col=j)
            change = [i for i in range(1, len(lab)) if lab[i] != lab[i - 1]]
            flips[n] = [(grid[i], int(lab[i - 1]), int(lab[i])) for i in change]
        fig.update_layout(title=f"Skor model saat {feat} diubah")
        if feat in ("Month", "VisitorType"):
            fig.update_xaxes(type="category")
        style_fig(fig, 400)
        fig.update_layout(margin=dict(l=10, r=10, t=95, b=10))
        pc(fig, "sim_sweep")
        lines = []
        for n in NAMES:
            if flips[n]:
                g0, a0, b0 = flips[n][0]
                lines.append(f"<b>{esc(n)}</b>: keputusan berubah dari {'membeli' if a0 else 'tidak membeli'} menjadi {'membeli' if b0 else 'tidak membeli'} di sekitar {feat} = <b>{idn(g0, 2) if not isinstance(g0, str) else g0}</b>"
                             + (f" (dan {len(flips[n]) - 1} perubahan lagi)" if len(flips[n]) > 1 else ""))
            else:
                lines.append(f"<b>{esc(n)}</b>: keputusan tidak berubah pada rentang ini (selalu {'membeli' if res[n]['label'] else 'tidak membeli'} bila fitur lain tetap).")
        if len(flips[SVM]) > 1 and feat not in ("Month", "VisitorType"):
            lines.append("<i>Catatan: kurva SVM RBF kembali turun saat nilai fitur sangat jauh dari data latih, karena pengaruh support vector "
                         "meluruh dan skor mendekati intercept. Itu perilaku ekstrapolasi kernel RBF, bukan pola bisnis yang nyata.</i>")
        note("<br>".join(lines))

    # ---------------- massal
    with tab_batch:
        section("Simulasi massal pada 200 sesi sampel dari test set", "Setiap sesi dijalankan ke model utama; status dibandingkan dengan kenyataan (confusion matrix).")
        be = batch_eval()
        k = SHORT[main]
        be = be.assign(pred=be[f"label_{k}"], skor=be[f"score_{k}"])
        tags = [confusion_tag(a, p) for a, p in zip(be["aktual"], be["pred"])]
        be["tag"] = [t[0] for t in tags]
        be["Status"] = [t[1] for t in tags]
        cnt = be["tag"].value_counts()
        tp, tn, fp, fn = [int(cnt.get(x, 0)) for x in ["TP", "TN", "FP", "FN"]]
        acc = (tp + tn) / len(be)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        kc = st.columns(4)
        kc[0].markdown(kpi("Akurasi sampel", f"{idn(acc * 100, 1)}%", f"{tp + tn} benar dari {len(be)}"), unsafe_allow_html=True)
        kc[1].markdown(kpi("Precision", f"{idn(prec, 2)}", f"{tp} benar dari {tp + fp} prediksi beli", "teal"), unsafe_allow_html=True)
        kc[2].markdown(kpi("Recall", f"{idn(rec, 2)}", f"{tp} dari {tp + fn} pembeli terdeteksi", "amber"), unsafe_allow_html=True)
        kc[3].markdown(kpi("Alarm palsu / terlewat", f"{fp} / {fn}", "FP / FN", "violet"), unsafe_allow_html=True)
        cA, cB = st.columns([0.85, 1.7])
        with cA:
            fig = go.Figure(go.Heatmap(z=[[tn, fp], [fn, tp]], x=["Prediksi: tidak", "Prediksi: beli"], y=["Aktual: tidak", "Aktual: beli"],
                                       text=[[f"TN<br>{tn}", f"FP<br>{fp}"], [f"FN<br>{fn}", f"TP<br>{tp}"]], texttemplate="%{text}",
                                       colorscale=[[0, "#eef2ff"], [1, "#4f46e5"]], showscale=False))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title=f"Confusion matrix ({main})")
            pc(style_fig(fig, 340), "batch_cm")
        with cB:
            flt = st.radio("Tampilkan", ["Semua", "Benar", "Salah", "Alarm palsu (FP)", "Terlewat (FN)"], horizontal=True, key="batch_filter")
            sub = be
            if flt == "Benar":
                sub = be[be["tag"].isin(["TP", "TN"])]
            elif flt == "Salah":
                sub = be[be["tag"].isin(["FP", "FN"])]
            elif flt.startswith("Alarm"):
                sub = be[be["tag"] == "FP"]
            elif flt.startswith("Terlewat"):
                sub = be[be["tag"] == "FN"]
            view = pd.DataFrame({"No": sub.index + 1, "Bulan": sub["Month"], "Pengunjung": sub["VisitorType"], "PageValues": sub["PageValues"].map(lambda x: idn(x, 1)),
                                 "Aktual": np.where(sub["aktual"] == 1, "Beli", "Tidak"), "Prediksi": np.where(sub["pred"] == 1, "Beli", "Tidak"),
                                 "Skor": sub["skor"].map(lambda x: idn(x, 3)),
                                 "Status": sub["tag"].map({"TP": "TP · Benar (beli)", "TN": "TN · Benar (tidak)", "FP": "FP · Alarm palsu", "FN": "FN · Terlewat"})})
            df_show(view, height=300)


# ------------------------------------------------------------------ evaluasi
def thr_metrics(y, s, thr):
    pred = s > thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r, f1=f1, acc=(tp + tn) / len(y))


def page_evaluasi():
    md('<div class="page-title">📈 Evaluasi Model</div><div class="page-sub">Hasil di test set (dipakai satu kali), kurva ROC/PR, confusion matrix, dan simulasi ambang keputusan.</div>')
    y = TS["y_true"].values
    t1, t2, t3 = st.tabs(["Perbandingan metrik", "Kurva & Confusion Matrix", "Simulasi Ambang"])
    with t1:
        metrics = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
        fig = go.Figure()
        for n in NAMES:
            fig.add_bar(name=n, x=metrics, y=[TM.loc[n, m] for m in metrics], marker_color=COLORS[n],
                        text=[idn(TM.loc[n, m], 3) for m in metrics], textposition="outside")
        fig.update_layout(barmode="group", title="Metrik di test set", yaxis_range=[0, 1.05])
        pc(style_fig(fig, 400), "ev_bar")
        show = TM[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "F1 CV (mean)", "F1 CV (SD)", "Gap F1 (train-test)", "Waktu prediksi test (s)"]].copy()
        show = show.map(lambda v: idn(v, 3)).reset_index()
        df_show(show)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_bar(name="F1 train", x=NAMES, y=[TM.loc[n, "F1 train"] for n in NAMES], marker_color="#a5b4fc")
            fig.add_bar(name="F1 test", x=NAMES, y=[TM.loc[n, "F1"] for n in NAMES], marker_color="#4f46e5")
            fig.update_layout(barmode="group", title="Train vs test: indikasi overfitting", yaxis_range=[0, 1.05])
            pc(style_fig(fig, 340), "ev_gap")
        with c2:
            fig = go.Figure(go.Bar(x=NAMES, y=[TM.loc[n, "Waktu prediksi test (s)"] for n in NAMES], marker_color=[COLORS[n] for n in NAMES],
                                   text=[idn(TM.loc[n, "Waktu prediksi test (s)"], 3) + " s" for n in NAMES], textposition="outside"))
            fig.update_layout(title="Waktu prediksi seluruh test set", yaxis_title="detik")
            pc(style_fig(fig, 340), "ev_time")
        best = TM["F1"].idxmax()
        note(f"<b>{esc(best)}</b> memiliki F1 tertinggi di test ({idn(TM.loc[best, 'F1'], 3)}). Model dipilih dari F1 cross-validation di data latih, "
             f"bukan dari test set. Ketiga skor test hanya dilaporkan satu kali.")

    with t2:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Kurva ROC", "Kurva Precision-Recall"])
        for n in NAMES:
            s = TS[f"score_{SHORT[n]}"].values
            fpr, tpr, _ = roc_curve(y, s)
            pr, rc, _ = precision_recall_curve(y, s)
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{n} (AUC {auc(fpr, tpr):.3f})", line=dict(color=COLORS[n], width=3), legendgroup=n, row=1, col=1)
            fig.add_scatter(x=rc, y=pr, mode="lines", name=n, line=dict(color=COLORS[n], width=3), legendgroup=n, showlegend=False, row=1, col=2)
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748b"), name="tebakan acak", row=1, col=1)
        fig.add_hline(y=float(y.mean()), line_dash="dash", line_color="#64748b", row=1, col=2)
        fig.update_xaxes(title_text="False Positive Rate", row=1, col=1); fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
        fig.update_xaxes(title_text="Recall", row=1, col=2); fig.update_yaxes(title_text="Precision", row=1, col=2)
        pc(style_fig(fig, 420), "ev_curves")
        st.caption(f"Garis putus-putus pada kurva PR = prevalensi pembeli ({idn(y.mean(), 3)}), yaitu precision model tebakan acak.")
        cols = st.columns(3)
        for col, n in zip(cols, NAMES):
            cm = thr_metrics(y, TS[f"score_{SHORT[n]}"].values, 0.0 if n == SVM else 0.5)
            fig = go.Figure(go.Heatmap(z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], x=["Pred: tidak", "Pred: beli"], y=["Aktual: tidak", "Aktual: beli"],
                                       text=[[f"TN<br>{cm['tn']}", f"FP<br>{cm['fp']}"], [f"FN<br>{cm['fn']}", f"TP<br>{cm['tp']}"]], texttemplate="%{text}",
                                       colorscale=[[0, "#eef2ff"], [1, COLORS[n]]], showscale=False))
            fig.update_yaxes(autorange="reversed"); fig.update_layout(title=n)
            with col:
                pc(style_fig(fig, 320), f"ev_cm_{SHORT[n]}")

    with t3:
        section("Simulasi ambang keputusan", "Geser ambang untuk melihat trade-off precision dan recall (materi Pertemuan 7). Perubahan dihitung langsung dari skor di test set.")
        n = st.radio("Model", NAMES, horizontal=True, index=NAMES.index(CHOSEN), key="thr_model")
        s = TS[f"score_{SHORT[n]}"].values
        native_thr = 0.0 if n == SVM else 0.5
        lo, hi = (float(np.floor(s.min() * 20) / 20), float(np.ceil(s.max() * 20) / 20)) if n == SVM else (0.0, 1.0)
        thr = st.slider("Ambang skor", lo, hi, native_thr, 0.05 if n == SVM else 0.01, key=f"thr_{SHORT[n]}")
        now, base = thr_metrics(y, s, thr), thr_metrics(y, s, native_thr)
        kc = st.columns(4)
        for c_, key, label, tone in [(kc[0], "precision", "Precision", "teal"), (kc[1], "recall", "Recall", "amber"), (kc[2], "f1", "F1", "violet"), (kc[3], "acc", "Akurasi", "")]:
            dlt = now[key] - base[key]
            c_.markdown(kpi(label, idn(now[key], 3), f"{'▲' if dlt > 0.0005 else ('▼' if dlt < -0.0005 else '•')} {idn(dlt, 3)} dari ambang bawaan", tone), unsafe_allow_html=True)
        grid = np.linspace(lo, hi, 101)
        mm = [thr_metrics(y, s, g) for g in grid]
        fig = go.Figure()
        for key, label, col in [("precision", "Precision", "#0d9488"), ("recall", "Recall", "#f59e0b"), ("f1", "F1", "#4f46e5")]:
            fig.add_scatter(x=grid, y=[m[key] for m in mm], mode="lines", name=label, line=dict(color=col, width=3))
        fig.add_vline(x=thr, line_color="#e11d48", annotation_text="ambang dipilih", annotation_position="top")
        fig.add_vline(x=native_thr, line_dash="dash", line_color="#64748b", annotation_text="bawaan", annotation_position="bottom")
        fig.update_layout(title=f"Precision, Recall, F1 terhadap ambang ({n})", xaxis_title="Ambang skor", yaxis_range=[0, 1.02])
        pc(style_fig(fig, 380), "ev_thr")
        if abs(thr - native_thr) < 1e-9:
            head = f"Pada ambang bawaan ({idn(thr, 2)}), recall = <b>{idn(now['recall'], 3)}</b> dan precision = <b>{idn(now['precision'], 3)}</b>."
        else:
            direction = "naik" if now["recall"] > base["recall"] else ("turun" if now["recall"] < base["recall"] else "tetap")
            head = (f"Pada ambang {idn(thr, 2)}, recall {direction} menjadi <b>{idn(now['recall'], 3)}</b> (bawaan {idn(base['recall'], 3)}) "
                    f"dan precision menjadi <b>{idn(now['precision'], 3)}</b> (bawaan {idn(base['precision'], 3)}).")
        note(f"{head} Alarm palsu: {now['fp']}, pembeli terlewat: {now['fn']}. "
             "Jika calon pembeli yang terlewat lebih mahal daripada alarm palsu, ambang yang lebih rendah layak dipertimbangkan.")


# ------------------------------------------------------------------ tentang
def page_tentang():
    d = art["data"]
    md('<div class="page-title">ℹ️ Tentang Data & Metode</div><div class="page-sub">Ringkasan untuk laporan dan presentasi.</div>')
    c1, c2 = st.columns(2)
    c1.markdown(f'<div class="card"><h4>Data</h4><p>Online Shoppers Purchasing Intention (UCI / Kaggle): {idn(d["n_raw"], 0)} sesi, 17 fitur, target <code>Revenue</code>. '
                f'{idn(d["n_dup"], 0)} baris duplikat dibuang sebelum split. Hanya sekitar {idn(d["pos_rate"] * 100, 0)}% sesi berakhir dengan pembelian, '
                'sehingga accuracy saja menyesatkan dan evaluasi berfokus pada recall, F1, dan PR-AUC.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>Metode</h4><p>Split stratified 80:20, test dipakai satu kali. Pipeline + ColumnTransformer (median + StandardScaler, modus + one-hot). '
                'Fitur bentukan TotalPages, TotalDuration, AvgTimePerPage. Tiga algoritma: Decision Tree (CART + pruning), KNN, SVM RBF, '
                'dituning dengan GridSearchCV Stratified 5-Fold dan skor F1.</p></div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    c3.markdown('<div class="card"><h4>Keterbatasan</h4><p>PageValues sangat berpengaruh tetapi baru terisi setelah pengunjung melihat halaman bernilai, '
                'sehingga pemakaian real-time perlu dikaji. Data hanya satu periode, sesi dianggap independen, dan biaya promo tidak dimodelkan. '
                'Skor Decision Tree berasal dari model yang dilatih dengan SMOTE, jadi bukan peluang pembelian sebenarnya. '
                'SMOTE standar juga menginterpolasi kolom one-hot sehingga nilai dummy sintetis bisa pecahan; SMOTENC adalah alternatif yang lebih tepat untuk fitur campuran.</p></div>', unsafe_allow_html=True)
    c4.markdown('<div class="card"><h4>Pengembangan</h4><p>Ablation tanpa PageValues, penentuan ambang berbasis biaya, kalibrasi probabilitas, '
                'dan penambahan Naive Bayes (Pertemuan 6) sebagai pembanding. Aplikasi ini untuk pembelajaran, bukan sistem produksi.</p></div>', unsafe_allow_html=True)


PAGE_FUNCS = {PAGES[0]: page_ringkasan, PAGES[1]: page_training, PAGES[2]: page_simulasi, PAGES[3]: page_evaluasi, PAGES[4]: page_tentang}
PAGE_FUNCS[page]()
