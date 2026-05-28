"""
Smart News Feed  —  LinearSVC classifier  +  DQN recommender
Fetches live articles from BBC & The Guardian RSS feeds.
"""
import streamlit as st
import pandas as pd
import numpy as np
import re, random, requests
import xml.etree.ElementTree as ET
import torch, torch.nn as nn, torch.optim as optim
from collections import deque
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV

# ── Colour / label maps ───────────────────────────────────────────────────────
CAT  = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
CLR  = {"World": "#4A90D9", "Sports": "#27AE60",
        "Business": "#E67E22", "Sci/Tech": "#8E44AD"}
ICO  = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🔬"}

# ── RSS sources ───────────────────────────────────────────────────────────────
FEEDS = [
    ("https://feeds.bbci.co.uk/news/world/rss.xml",       "BBC World"),
    ("https://feeds.bbci.co.uk/sport/rss.xml",            "BBC Sport"),
    ("https://feeds.bbci.co.uk/news/business/rss.xml",    "BBC Business"),
    ("https://feeds.bbci.co.uk/news/technology/rss.xml",  "BBC Technology"),
    ("https://www.theguardian.com/world/rss",             "Guardian World"),
    ("https://www.theguardian.com/sport/rss",             "Guardian Sport"),
    ("https://www.theguardian.com/business/rss",          "Guardian Business"),
    ("https://www.theguardian.com/technology/rss",        "Guardian Tech"),
]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text).lower())
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def cog_load(text: str, scaler: MinMaxScaler):
    words = text.split()
    f = [len(words),
         np.mean([len(w) for w in words]) if words else 0.0,
         len(text),
         len(set(words)) / max(len(words), 1)]
    n = scaler.transform([f])[0]
    score = float(np.clip(0.35*n[0] + 0.25*n[1] + 0.25*n[2] + 0.15*n[3], 0, 1))
    return score, {"Words": int(f[0]), "Avg word len": round(f[1],2),
                   "Characters": int(f[2]), "Lexical diversity": round(f[3],2)}

# ═════════════════════════════════════════════════════════════════════════════
#  RL  (QNetwork  ▸  ReplayBuffer  ▸  DQNAgent  ▸  NewsEnv)
# ═════════════════════════════════════════════════════════════════════════════
class QNet(nn.Module):
    def __init__(self, s=10, a=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s,h), nn.ReLU(),
                                 nn.Linear(h,h), nn.ReLU(),
                                 nn.Linear(h,a))
    def forward(self, x): return self.net(x)

class Replay:
    def __init__(self, cap=10_000): self.b = deque(maxlen=cap)
    def push(self, *t):             self.b.append(t)
    def sample(self, n):
        s,a,r,ns,d = zip(*random.sample(self.b, n))
        return (np.array(s), np.array(a), np.array(r),
                np.array(ns), np.array(d))
    def __len__(self):              return len(self.b)

class DQN:
    def __init__(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q   = QNet().to(self.dev)
        self.qt  = QNet().to(self.dev)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt  = optim.Adam(self.q.parameters(), lr=1e-3)
        self.buf  = Replay()
        self.eps  = 1.0
        self._t   = 0

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randint(0, 1)
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.dev)
            return self.q(t).argmax(1).item()

    def qv(self, state):
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.dev)
            return self.q(t).cpu().numpy()[0]

    def learn(self):
        if len(self.buf) < 64: return
        s,a,r,ns,d = self.buf.sample(64)
        s  = torch.FloatTensor(s).to(self.dev)
        a  = torch.LongTensor(a).to(self.dev)
        r  = torch.FloatTensor(r).to(self.dev)
        ns = torch.FloatTensor(ns).to(self.dev)
        d  = torch.FloatTensor(d).to(self.dev)
        cq = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            tq = r + 0.99 * self.qt(ns).max(1)[0] * (1-d)
        loss = nn.MSELoss()(cq, tq)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._t += 1
        if self._t % 10 == 0:
            self.qt.load_state_dict(self.q.state_dict())
        self.eps = max(0.05, self.eps * 0.995)

class Env:
    def __init__(self, df, cap=1.0):
        self.df, self.cap = df.reset_index(drop=True), cap
        self.reset()

    def reset(self):
        self.prefs = np.random.dirichlet(np.ones(4))
        self.load  = 0.0; self.t = 0
        self.q     = np.random.permutation(len(self.df)); self.i = 0
        return self._s()

    def _oh_load(self, i):
        row = self.df.iloc[i]
        oh  = np.zeros(4); oh[int(row["label"]) - 1] = 1.0
        return oh, float(row["cognitive_load"])

    def _s(self):
        if self.i >= len(self.q): return np.zeros(10, dtype=np.float32)
        oh, cl = self._oh_load(self.q[self.i])
        return np.concatenate([self.prefs, [self.load/self.cap], oh, [cl]]).astype(np.float32)

    def step(self, action):
        if self.i >= len(self.q): return self._s(), 0., True, {}
        oh, cl = self._oh_load(self.q[self.i])
        cat = int(np.argmax(oh)); rel = self.prefs[cat]
        if action == 1:
            nr = (self.load + cl) / self.cap
            r  = rel*2. if nr<=.7 else (rel*(1-(nr-.7)/.3) if nr<=1. else -(nr-1.))
            self.load += cl
        else:
            r = -0.1 * rel
        self.t += 1; self.i += 1
        done = self.t >= 50 or self.i >= len(self.q) or self.load > self.cap*1.5
        return self._s(), r, done, {}

# ═════════════════════════════════════════════════════════════════════════════
#  TRAIN  (cached — runs once per server start)
# ═════════════════════════════════════════════════════════════════════════════
st.cache_resource.clear()

@st.cache_resource(show_spinner=False)
def train_models():
    # ── SVC: full dataset (120 k rows) — matches INTERNSHIP.ipynb exactly ──
    df_full = pd.read_csv("train.csv")
    df_full.columns = ["label", "title", "description"]
    df_full["text"] = (df_full["title"].fillna("") + " " + df_full["description"].fillna("")).apply(clean)

    vec  = TfidfVectorizer(max_features=5000, stop_words="english")
    X    = vec.fit_transform(df_full["text"])
    Xtr, Xte, ytr, yte = train_test_split(X, df_full["label"], test_size=.2,
                                            random_state=42, stratify=df_full["label"])

    # ── Hyperparameter tuning with GridSearchCV (5-fold CV on training data) ──
    svc_params = {"C": [0.01, 0.1, 1.0, 10.0],
                  "loss": ["hinge", "squared_hinge"],
                  "max_iter": [2000]}
    svc_grid = GridSearchCV(LinearSVC(random_state=42), svc_params,
                            cv=5, scoring="accuracy", n_jobs=-1)
    svc_grid.fit(Xtr, ytr)
    svc  = svc_grid.best_estimator_
    best_params = svc_grid.best_params_
    cv_acc  = round(svc_grid.best_score_ * 100, 2)
    test_acc = round((svc.predict(Xte) == yte).mean() * 100, 2)

    # ── DQN: smaller subset for fast environment training ──
    df_rl = df_full.sample(8_000, random_state=42).reset_index(drop=True)
    df_rl["wc"]  = df_rl["text"].apply(lambda x: len(x.split()))
    df_rl["awl"] = df_rl["text"].apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0.)
    df_rl["tl"]  = df_rl["text"].apply(len)
    df_rl["ld"]  = df_rl["text"].apply(lambda x: len(set(x.split()))/max(len(x.split()),1))

    sc   = MinMaxScaler()
    norm = sc.fit_transform(df_rl[["wc","awl","tl","ld"]])
    df_rl["cognitive_load"] = 0.35*norm[:,0]+0.25*norm[:,1]+0.25*norm[:,2]+0.15*norm[:,3]

    env   = Env(df_rl)
    agent = DQN()
    for _ in range(40):
        s = env.reset(); done = False
        while not done:
            a = agent.act(s); ns,r,done,_ = env.step(a)
            agent.buf.push(s,a,r,ns,done); agent.learn(); s = ns
    agent.eps = 0.0

    return vec, svc, sc, agent, test_acc, cv_acc, best_params

# ═════════════════════════════════════════════════════════════════════════════
#  RSS  (cached 10 min)
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=600, show_spinner=False)
def fetch():
    arts = []
    for url, src in FEEDS:
        try:
            r = requests.get(url, headers=UA, timeout=8); r.raise_for_status()
            for item in ET.fromstring(r.content).findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                desc  = re.sub(r"<[^>]+>"," ", item.findtext("description") or "").strip()
                link  = (item.findtext("link")  or "").strip()
                if title: arts.append({"title":title,"desc":desc,"link":link,"src":src})
        except Exception: pass
    return arts

# ═════════════════════════════════════════════════════════════════════════════
#  PIPELINE  —  classify + cognitive load + RL decision
# ═════════════════════════════════════════════════════════════════════════════
def run_pipeline(arts, vec, svc, sc, agent, prefs, cap):
    cum = 0.0; out = []
    for a in arts:
        txt     = clean(a["title"] + " " + a["desc"])
        if not txt: continue
        tf      = vec.transform([txt])
        label   = int(svc.predict(tf)[0])
        scores  = svc.decision_function(tf)[0]
        exp_s   = np.exp(scores - scores.max())
        conf    = exp_s / exp_s.sum()
        load, feats = cog_load(txt, sc)
        oh = np.zeros(4, dtype=np.float32); oh[label-1] = 1.
        state   = np.concatenate([prefs.astype(np.float32),
                                   [np.float32(cum/cap)], oh, [np.float32(load)]])
        action  = agent.act(state, greedy=True)
        qvals   = agent.qv(state)
        rec     = action == 1
        if rec: cum += load
        out.append({**a, "cat":CAT[label], "label":label, "conf":conf,
                    "load":load, "feats":feats, "rec":rec,
                    "qs":float(qvals[0]), "qr":float(qvals[1])})
    return out

# ═════════════════════════════════════════════════════════════════════════════
#  CARD RENDERER
# ═════════════════════════════════════════════════════════════════════════════
def card(a):
    with st.container():
        col_badge, col_title = st.columns([1,5])
        with col_badge:
            st.markdown(
                f"<span style='background:{CLR[a['cat']]};color:#fff;padding:4px 12px;"
                f"border-radius:14px;font-size:13px;font-weight:700'>"
                f"{ICO[a['cat']]} {a['cat']}</span>",
                unsafe_allow_html=True)
        with col_title:
            st.markdown(f"**[{a['title']}]({a['link']})**" if a["link"] else f"**{a['title']}**")
        st.caption(f"🗞 {a['src']}")
        if a["desc"]:
            st.write((a["desc"][:230]+"…") if len(a["desc"])>230 else a["desc"])

        m1, m2, m3 = st.columns(3)

        with m1:
            lbl = "🟢 Easy" if a["load"]<.33 else ("🟡 Moderate" if a["load"]<.66 else "🔴 Heavy")
            st.markdown("**🧠 Cognitive Load**")
            st.progress(float(a["load"]))
            st.caption(f"{lbl}  ·  score `{a['load']:.3f}`")

        with m2:
            st.markdown("**🤖 RL Decision**")
            if a["rec"]:
                st.markdown("<div style='background:#27AE60;color:#fff;padding:8px;"
                            "border-radius:8px;text-align:center;font-weight:700;font-size:16px'>"
                            "✅ RECOMMEND</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='background:#C0392B;color:#fff;padding:8px;"
                            "border-radius:8px;text-align:center;font-weight:700;font-size:16px'>"
                            "⛔ SKIP</div>", unsafe_allow_html=True)

        with m3:
            with st.expander("🔍 Details"):
                st.write(f"Q(skip) `{a['qs']:.4f}`  ·  Q(show) `{a['qr']:.4f}`")
                st.markdown("**Category confidence**")
                for i,n in enumerate(["World","Sports","Business","Sci/Tech"]):
                    st.write(f"{ICO[n]} {n}: {a['conf'][i]:.1%}")
                st.markdown("**Text stats**")
                for k,v in a["feats"].items():
                    st.write(f"- {k}: `{v}`")

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  &  SESSION STATE
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Smart News Feed", page_icon="📰", layout="wide")

ss = st.session_state
if "ready"    not in ss: ss.ready    = False
if "prefs"    not in ss: ss.prefs    = None
if "cap"      not in ss: ss.cap      = 1.0

# Always load / train first (cached)
with st.spinner("⏳ Training models on first launch (~30 s)…"):
    vec, svc, sc, agent, test_acc, cv_acc, best_params = train_models()

# ═════════════════════════════════════════════════════════════════════════════
#  ONBOARDING  PAGE
# ═════════════════════════════════════════════════════════════════════════════
if not ss.ready:
    st.title("📰 Smart News Feed")
    st.markdown(
        "This app combines two AI models to deliver a personalised news experience:\n\n"
        "- **Linear SVC (Support Vector Classifier)** — reads the text of each article "
        "and predicts which of four categories it belongs to: World, Sports, Business, or Sci/Tech.\n"
        "- **Deep Q-Network (DQN) Reinforcement Learning agent** — acts as a smart filter. "
        "It learns to balance your topic preferences against your cognitive reading capacity, "
        "deciding for each article whether to **recommend** or **skip** it."
    )

    st.info(
        f"**SVC Test Accuracy: {test_acc}%** (after GridSearchCV hyperparameter tuning)  \n"
        f"Cross-validation accuracy: {cv_acc}%  \n"
        f"Best parameters: `{best_params}`  \n"
        f"Measured on 24,000 held-out test articles from the AG News dataset "
        f"(4 categories · 96,000 training samples)."
    )

    st.divider()
    st.subheader("Two quick questions to personalise your feed")

    with st.form("onboard"):
        st.markdown("#### 1 · Which topics interest you most?")
        st.markdown("Drag the sliders from **0** (not interested) to **5** (love it). "
                    "These weights are normalised and passed directly to the RL agent as your preference vector.")
        c1, c2, c3, c4 = st.columns(4)
        w  = c1.slider("🌍 World",    0, 5, 3)
        sp = c2.slider("⚽ Sports",   0, 5, 2)
        bz = c3.slider("💼 Business", 0, 5, 2)
        sc_= c4.slider("🔬 Sci/Tech", 0, 5, 4)

        st.markdown("#### 2 · How much reading time do you have today?")
        st.info(
            "**What is Cognitive Capacity?**  \n"
            "This slider simulates a user's mental processing capacity. "
            "Lower values represent users with limited attention capacity, "
            "while higher values represent users capable of processing more complex information. "
            "The RL agent uses this as a budget — once the cumulative cognitive load of "
            "recommended articles reaches this limit, it switches to skipping further articles."
        )
        cap_label = st.radio(
            "Select your reading capacity — this sets the cognitive load budget for the RL agent:",
            ["⚡ Quick — just a few articles",
             "☕ Moderate — normal reading session",
             "📚 Deep — I want a lot of content"],
            index=1, horizontal=True)

        submitted = st.form_submit_button("Show My Feed")

    if submitted:
        raw = np.array([w, sp, bz, sc_], dtype=float)
        ss.prefs = raw / raw.sum() if raw.sum() > 0 else np.ones(4)/4
        ss.cap   = {"⚡ Quick — just a few articles": 0.5,
                    "☕ Moderate — normal reading session": 1.0,
                    "📚 Deep — I want a lot of content": 2.0}[cap_label]
        ss.ready = True
        st.rerun()

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN  FEED  PAGE
# ═════════════════════════════════════════════════════════════════════════════
else:
    prefs = ss.prefs
    cap   = ss.cap

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("📰 Your Smart News Feed")
    st.markdown(
        "Each article below is fetched live, classified by the **Linear SVC** model, "
        "scored for cognitive load, then passed to the **DQN agent** which decides "
        "whether to recommend or skip it based on your preferences and capacity."
    )

    h1, h2, h3 = st.columns(3)
    h1.metric("SVC Accuracy (Tuned)", f"{test_acc}%",
              help=(f"GridSearchCV-tuned LinearSVC scored {test_acc}% on 24,000 test articles. "
                    f"CV accuracy: {cv_acc}% - Best params: {best_params}"))
    cap_label = {0.5:"Quick (5 min)", 1.0:"Moderate (15 min)", 2.0:"Deep (30+ min)"}.get(cap, f"{cap:.1f}")
    h2.metric("Cognitive Capacity", cap_label,
              help=("This simulates your mental processing capacity. "
                    "Lower values = limited attention (fewer articles recommended). "
                    "Higher values = deep reader (more articles recommended)."))
    top = CAT[int(np.argmax(prefs)) + 1]
    h3.metric("Top Interest", f"{top}")

    st.markdown("**Your interests:** " + "  ·  ".join(
        f"{ICO[CAT[i+1]]} {CAT[i+1]}: `{v:.0%}`" for i,v in enumerate(prefs)))

    b1, b2 = st.columns(2)
    with b1:
        if st.button("🔄 Refresh Feed", use_container_width=True):
            st.cache_data.clear(); st.rerun()
    with b2:
        if st.button("⚙️ Change Preferences", use_container_width=True):
            ss.ready = False; st.rerun()

    st.divider()

    # ── Fetch ─────────────────────────────────────────────────────────────────
    with st.spinner("📡 Fetching latest articles…"):
        raw = fetch()
    if not raw:
        st.error("Could not reach any news feed. Check your internet connection, then click Refresh.")
        st.stop()

    # ── Pipeline ──────────────────────────────────────────────────────────────
    with st.spinner("🤖 Classifying articles and running RL agent…"):
        arts = run_pipeline(raw, vec, svc, sc, agent, prefs, cap)

    # ── Stats ─────────────────────────────────────────────────────────────────
    n_rec  = sum(1 for a in arts if a["rec"])
    n_skip = len(arts) - n_rec

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Fetched",   len(arts))
    s2.metric("Recommended",     n_rec)
    s3.metric("Skipped",         n_skip)
    s4.metric("Recommend Rate",  f"{n_rec/max(len(arts),1):.0%}")

    st.divider()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    t1, t2, t3 = st.tabs([f"✅ Recommended ({n_rec})",
                           f"⛔ Skipped ({n_skip})",
                           f"All ({len(arts)})"])
    with t1:
        lst = [a for a in arts if a["rec"]]
        if lst:
            for a in lst:
                card(a)
        else:
            st.info("No articles recommended.")
    with t2:
        lst = [a for a in arts if not a["rec"]]
        if lst:
            for a in lst:
                card(a)
        else:
            st.info("All articles were recommended!")
    with t3:
        for a in arts:
            card(a)
