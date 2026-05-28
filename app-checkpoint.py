import streamlit as st
import pandas as pd
import numpy as np
import re
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import requests
import xml.etree.ElementTree as ET
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ─── Constants ────────────────────────────────────────────────────────────────
LABEL_NAMES  = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
LABEL_COLORS = {"World": "#4A90D9", "Sports": "#27AE60",
                "Business": "#E67E22", "Sci/Tech": "#8E44AD"}
LABEL_ICONS  = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🔬"}

RSS_FEEDS = [
    {"url": "https://feeds.bbci.co.uk/news/world/rss.xml",       "source": "BBC World"},
    {"url": "https://feeds.bbci.co.uk/sport/rss.xml",            "source": "BBC Sport"},
    {"url": "https://feeds.bbci.co.uk/news/business/rss.xml",    "source": "BBC Business"},
    {"url": "https://feeds.bbci.co.uk/news/technology/rss.xml",  "source": "BBC Technology"},
    {"url": "https://www.theguardian.com/world/rss",             "source": "Guardian World"},
    {"url": "https://www.theguardian.com/sport/rss",             "source": "Guardian Sport"},
    {"url": "https://www.theguardian.com/business/rss",          "source": "Guardian Business"},
    {"url": "https://www.theguardian.com/technology/rss",        "source": "Guardian Tech"},
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# ─── Text helpers ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def cognitive_load(text: str, scaler: MinMaxScaler):
    words = text.split()
    feats = [
        len(words),
        np.mean([len(w) for w in words]) if words else 0.0,
        len(text),
        len(set(words)) / max(len(words), 1),
    ]
    norm = scaler.transform([feats])[0]
    load = float(np.clip(0.35*norm[0] + 0.25*norm[1] + 0.25*norm[2] + 0.15*norm[3], 0, 1))
    return load, {"Words": int(feats[0]), "Avg word len": round(feats[1], 2),
                  "Characters": int(feats[2]), "Lexical diversity": round(feats[3], 2)}

# ─── RL Models ────────────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    def __init__(self, state_dim=10, action_dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),   nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
    def forward(self, x): return self.net(x)

class ReplayBuffer:
    def __init__(self, cap=10_000):
        self.buf = deque(maxlen=cap)
    def push(self, *t): self.buf.append(t)
    def sample(self, n):
        s, a, r, ns, d = zip(*random.sample(self.buf, n))
        return np.array(s), np.array(a), np.array(r), np.array(ns), np.array(d)
    def __len__(self): return len(self.buf)

class DQNAgent:
    def __init__(self, state_dim=10, action_dim=2):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q   = QNetwork(state_dim, action_dim).to(self.dev)
        self.qt  = QNetwork(state_dim, action_dim).to(self.dev)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt     = optim.Adam(self.q.parameters(), lr=1e-3)
        self.buf     = ReplayBuffer()
        self.eps     = 1.0
        self.gamma   = 0.99
        self.bs      = 64
        self._step   = 0

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randint(0, 1)
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.dev)
            return self.q(t).argmax(1).item()

    def q_vals(self, state):
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.dev)
            return self.q(t).cpu().numpy()[0]

    def learn(self):
        if len(self.buf) < self.bs: return
        s, a, r, ns, d = self.buf.sample(self.bs)
        s  = torch.FloatTensor(s).to(self.dev)
        a  = torch.LongTensor(a).to(self.dev)
        r  = torch.FloatTensor(r).to(self.dev)
        ns = torch.FloatTensor(ns).to(self.dev)
        d  = torch.FloatTensor(d).to(self.dev)
        cq = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            tq = r + self.gamma * self.qt(ns).max(1)[0] * (1 - d)
        loss = nn.MSELoss()(cq, tq)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        if self._step % 10 == 0:
            self.qt.load_state_dict(self.q.state_dict())
        self.eps = max(0.05, self.eps * 0.995)

class NewsEnv:
    def __init__(self, df, capacity=1.0):
        self.df  = df.reset_index(drop=True)
        self.cap = capacity
        self.reset()

    def reset(self):
        self.prefs = np.random.dirichlet(np.ones(4))
        self.load  = 0.0
        self.t     = 0
        self.q     = np.random.permutation(len(self.df))
        self.i     = 0
        return self._state()

    def _feats(self, i):
        row = self.df.iloc[i]
        oh  = np.zeros(4); oh[int(row["label"]) - 1] = 1.0
        return oh, float(row["cognitive_load"])

    def _state(self):
        if self.i >= len(self.q): return np.zeros(10, dtype=np.float32)
        oh, cl = self._feats(self.q[self.i])
        return np.concatenate([self.prefs, [self.load / self.cap], oh, [cl]]).astype(np.float32)

    def step(self, action):
        if self.i >= len(self.q): return self._state(), 0.0, True, {}
        oh, cl = self._feats(self.q[self.i])
        cat = int(np.argmax(oh))
        rel = self.prefs[cat]
        if action == 1:
            nr = (self.load + cl) / self.cap
            if   nr <= 0.7: reward =  rel * 2.0
            elif nr <= 1.0: reward =  rel * (1 - (nr - 0.7) / 0.3)
            else:           reward = -(nr - 1.0)
            self.load += cl
        else:
            reward = -0.1 * rel
        self.t += 1; self.i += 1
        done = self.t >= 50 or self.i >= len(self.q) or self.load > self.cap * 1.5
        return self._state(), reward, done, {}

# ─── Train (cached) ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_and_train():
    df = pd.read_csv("train.csv", header=0)
    df.columns = ["label", "title", "description"]
    df = df.sample(n=20_000, random_state=42).reset_index(drop=True)
    df["text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).apply(clean_text)

    df["word_count"]        = df["text"].apply(lambda x: len(x.split()))
    df["avg_word_length"]   = df["text"].apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0.0)
    df["text_length"]       = df["text"].apply(len)
    df["lexical_diversity"] = df["text"].apply(lambda x: len(set(x.split())) / max(len(x.split()), 1))

    scaler = MinMaxScaler()
    norm = scaler.fit_transform(df[["word_count", "avg_word_length", "text_length", "lexical_diversity"]])
    df["cognitive_load"] = 0.35*norm[:,0] + 0.25*norm[:,1] + 0.25*norm[:,2] + 0.15*norm[:,3]

    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    X   = vec.fit_transform(df["text"])
    Xtr, Xv, ytr, yv = train_test_split(X, df["label"], test_size=0.2, random_state=42)
    svc = LinearSVC(max_iter=2000, random_state=42)
    svc.fit(Xtr, ytr)
    val_acc = round((svc.predict(Xv) == yv).mean() * 100, 2)

    env   = NewsEnv(df)
    agent = DQNAgent()
    for _ in range(200):
        state = env.reset(); done = False
        while not done:
            action         = agent.act(state)
            ns, r, done, _ = env.step(action)
            agent.buf.push(state, action, r, ns, done)
            agent.learn()
            state = ns
    agent.eps = 0.0

    return vec, svc, scaler, agent, val_acc

# ─── RSS fetch (cached 10 min) ─────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def fetch_articles():
    articles = []
    for feed in RSS_FEEDS:
        try:
            r = requests.get(feed["url"], headers=HEADERS, timeout=8)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                desc  = re.sub(r"<[^>]+>", " ", item.findtext("description") or "").strip()
                link  = (item.findtext("link") or "").strip()
                if title:
                    articles.append({"title": title, "description": desc,
                                     "link": link, "source": feed["source"]})
        except Exception:
            pass
    return articles

# ─── Process articles with pipeline ───────────────────────────────────────────
def process_articles(raw, vec, svc, scaler, agent, user_prefs, capacity):
    cum_load = 0.0
    out = []
    for art in raw:
        text    = art["title"] + " " + art["description"]
        cleaned = clean_text(text)
        if not cleaned.strip(): continue

        tfidf   = vec.transform([cleaned])
        label   = int(svc.predict(tfidf)[0])
        scores  = svc.decision_function(tfidf)[0]
        exp_s   = np.exp(scores - scores.max())
        conf    = exp_s / exp_s.sum()
        cat     = LABEL_NAMES[label]

        art_load, feats = cognitive_load(cleaned, scaler)

        oh      = np.zeros(4, dtype=np.float32); oh[label - 1] = 1.0
        state   = np.concatenate([user_prefs.astype(np.float32),
                                   [np.float32(cum_load / capacity)],
                                   oh, [np.float32(art_load)]])
        action  = agent.act(state, greedy=True)
        qv      = agent.q_vals(state)
        rec     = action == 1
        if rec: cum_load += art_load

        out.append({**art, "category": cat, "label": label,
                    "confidence": conf, "art_load": art_load,
                    "feats": feats, "recommend": rec,
                    "q_skip": float(qv[0]), "q_show": float(qv[1])})
    return out

# ─── Article card ─────────────────────────────────────────────────────────────
def article_card(art):
    cat   = art["category"]
    color = LABEL_COLORS[cat]
    icon  = LABEL_ICONS[cat]
    rec   = art["recommend"]
    load  = art["art_load"]

    with st.container(border=True):
        # Header row
        c1, c2 = st.columns([1, 5])
        with c1:
            st.markdown(
                f"<span style='background:{color};color:white;padding:4px 12px;"
                f"border-radius:14px;font-size:13px;font-weight:bold'>{icon} {cat}</span>",
                unsafe_allow_html=True)
        with c2:
            title_md = f"**[{art['title']}]({art['link']})**" if art["link"] else f"**{art['title']}**"
            st.markdown(title_md)
        st.caption(f"🗞 {art['source']}")

        if art["description"]:
            snippet = art["description"][:220] + ("…" if len(art["description"]) > 220 else "")
            st.write(snippet)

        # Metrics
        m1, m2, m3 = st.columns([2, 2, 2])
        with m1:
            load_label = "🟢 Easy" if load < 0.33 else ("🟡 Moderate" if load < 0.66 else "🔴 Heavy")
            st.markdown("**🧠 Cognitive Load**")
            st.progress(float(load))
            st.caption(f"{load_label} — score: `{load:.3f}`")

        with m2:
            st.markdown("**🤖 RL Decision**")
            if rec:
                st.markdown(
                    "<div style='background:#27AE60;color:white;padding:6px;"
                    "border-radius:8px;text-align:center;font-weight:bold'>"
                    "✅ RECOMMEND</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div style='background:#E74C3C;color:white;padding:6px;"
                    "border-radius:8px;text-align:center;font-weight:bold'>"
                    "⛔ SKIP</div>", unsafe_allow_html=True)

        with m3:
            with st.expander("🔍 Agent Details"):
                st.markdown("**Q-values:**")
                st.write(f"Skip: `{art['q_skip']:.4f}` · Show: `{art['q_show']:.4f}`")
                st.markdown("**Category confidence:**")
                for i, n in enumerate(["World", "Sports", "Business", "Sci/Tech"]):
                    st.write(f"{LABEL_ICONS[n]} {n}: {art['confidence'][i]:.1%}")
                st.markdown("**Text stats:**")
                for k, v in art["feats"].items():
                    st.write(f"- {k}: `{v}`")

# ─── App layout ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Smart News Feed", page_icon="📰", layout="wide")

# Initialise session state
for k, v in [("onboarded", False), ("user_prefs", None), ("capacity", 1.0)]:
    if k not in st.session_state:
        st.session_state[k] = v

# Always train (cached)
with st.spinner("⏳ Loading AI models (first launch ~30 s)…"):
    vec, svc, scaler, agent, val_acc = load_and_train()

# ══════════════════════════════════════════════════════════
#  ONBOARDING
# ══════════════════════════════════════════════════════════
if not st.session_state.onboarded:
    st.title("📰 Smart News Feed")
    st.markdown(
        "Powered by a **Linear SVC** classifier and a **Deep Q-Network** recommender "
        "trained on the AG News dataset.")
    st.info(f"**Model validation accuracy: {val_acc}%** on 4,000 held-out articles "
            f"(World · Sports · Business · Sci/Tech)")
    st.markdown("---")
    st.subheader("Two quick questions before we fetch your news")

    with st.form("setup"):
        st.markdown("### Question 1 — What topics interest you?")
        st.markdown("Rate each from **0 (not at all)** to **5 (love it)**:")
        c1, c2, c3, c4 = st.columns(4)
        w_world    = c1.slider("🌍 World News", 0, 5, 3)
        w_sports   = c2.slider("⚽ Sports",     0, 5, 2)
        w_business = c3.slider("💼 Business",   0, 5, 2)
        w_scitech  = c4.slider("🔬 Sci/Tech",   0, 5, 4)

        st.markdown("### Question 2 — How much reading time do you have?")
        capacity_label = st.radio(
            "This controls how many articles the AI will recommend before calling it enough:",
            ["⚡ Quick scan (~5 min)",
             "☕ Moderate (~15 min)",
             "📚 Deep read (30+ min)"],
            index=1, horizontal=True)

        go = st.form_submit_button("🚀 Fetch My News", type="primary", use_container_width=True)

    if go:
        raw = np.array([w_world, w_sports, w_business, w_scitech], dtype=float)
        s   = raw.sum()
        st.session_state.user_prefs = raw / s if s > 0 else np.ones(4) / 4
        st.session_state.capacity   = {"⚡ Quick scan (~5 min)": 0.5,
                                        "☕ Moderate (~15 min)":  1.0,
                                        "📚 Deep read (30+ min)": 2.0}[capacity_label]
        st.session_state.onboarded  = True
        st.rerun()

# ══════════════════════════════════════════════════════════
#  MAIN FEED
# ══════════════════════════════════════════════════════════
else:
    user_prefs = st.session_state.user_prefs
    capacity   = st.session_state.capacity

    # ── Top bar ──────────────────────────────────────────
    st.title("📰 Your Smart News Feed")

    a, b, c, d = st.columns(4)
    a.metric("🎯 Classifier Accuracy", f"{val_acc}%",
             help="LinearSVC validation accuracy on AG News (20 k sample)")
    b.metric("🧠 Reading Capacity",
             {0.5: "Quick (5 min)", 1.0: "Moderate (15 min)", 2.0: "Deep (30+ min)"}[capacity])
    top_cat = LABEL_NAMES[int(np.argmax(user_prefs)) + 1]
    c.metric("📌 Top Interest", f"{LABEL_ICONS[top_cat]} {top_cat}")

    r1, r2 = st.columns([1, 1])
    with r1:
        if st.button("🔄 Refresh Feed", use_container_width=True):
            st.cache_data.clear(); st.rerun()
    with r2:
        if st.button("⚙️ Change Preferences", use_container_width=True):
            st.session_state.onboarded = False; st.rerun()

    st.markdown("---")

    # ── Fetch + process ──────────────────────────────────
    with st.spinner("📡 Fetching latest articles from BBC & The Guardian…"):
        raw = fetch_articles()

    if not raw:
        st.error("Could not reach any news feeds. Check your internet connection and click Refresh.")
        st.stop()

    with st.spinner("🤖 Running classifier and RL agent…"):
        articles = process_articles(raw, vec, svc, scaler, agent, user_prefs, capacity)

    # ── Summary metrics ──────────────────────────────────
    n_rec  = sum(1 for a in articles if a["recommend"])
    n_skip = sum(1 for a in articles if not a["recommend"])
    d.metric("📰 Articles Fetched", len(articles))

    s1, s2, s3 = st.columns(3)
    s1.metric("✅ Recommended", n_rec)
    s2.metric("⛔ Skipped",     n_skip)
    s3.metric("📊 Recommend Rate", f"{n_rec / max(len(articles), 1):.0%}")

    # Preference bar
    st.markdown("**Your interest weights:** " + "  ·  ".join(
        f"{LABEL_ICONS[LABEL_NAMES[i+1]]} {LABEL_NAMES[i+1]}: `{v:.0%}`"
        for i, v in enumerate(user_prefs)
    ))

    st.markdown("---")

    # ── Tabs ────────────────────────────────────────────
    tab_rec, tab_skip, tab_all = st.tabs([
        f"✅ Recommended ({n_rec})",
        f"⛔ Skipped ({n_skip})",
        f"All Articles ({len(articles)})",
    ])

    def render_list(arts):
        if not arts:
            st.info("No articles here.")
            return
        for art in arts:
            article_card(art)

    with tab_rec:  render_list([a for a in articles if a["recommend"]])
    with tab_skip: render_list([a for a in articles if not a["recommend"]])
    with tab_all:  render_list(articles)
