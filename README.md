# AI-system-for-Adaptive-News-filtering-and-cognitive-load-reduction
Built an AI-powered adaptive news filtering system that combines text classification, cognitive load estimation, and reinforcement learning to deliver personalised news recommendations. The system fetches live articles from BBC and Guardian RSS feeds, classifies them using a tuned LinearSVC model (91.23% accuracyon the AG News dataset), and estimates reading complexity through engineered linguistic features. A Deep Q-Network (DQN) agent then decides which articles to recommend based on the user's topic preferences and cognitive capacity.
Deployed as an interactive Streamlit web app where users can set their interest levels and reading capacity, with the RL agent adapting recommendations in real time.


## What It Does

Most news apps show you everything. This one filters for you.

Smart News Feed fetches live articles from BBC and The Guardian, classifies each one, estimates how mentally demanding it is to read, then uses a reinforcement learning agent to decide whether to recommend or skip it — based on your topic preferences and how much reading capacity you have.

---

## How It Works

The system runs three components in sequence for every article:

**1. Text Classification (LinearSVC)**
Articles are cleaned and vectorised using TF-IDF (5,000 features). A tuned LinearSVC model classifies each article into one of four categories: World, Sports, Business, or Sci/Tech. The model is trained on the AG News dataset (120,000 articles) and achieves **91.23% test accuracy** after GridSearchCV hyperparameter tuning.

**2. Cognitive Load Estimation**
Each article is scored for reading complexity using four engineered linguistic features:
- Word count
- Average word length
- Character count
- Lexical diversity (unique words / total words)

These are normalised and combined into a single cognitive load score (0–1) using weighted aggregation, grounded in Cognitive Load Theory (Sweller, 1988).

**3. Reinforcement Learning Agent (DQN)**
A Deep Q-Network agent decides whether to recommend or skip each article. The agent's state includes:
- Your normalised topic preference vector (4 values)
- Cumulative cognitive load so far (relative to your capacity budget)
- One-hot encoded article category (4 values)
- Article cognitive load score

The agent is trained in a custom environment with a reward function that balances topic relevance against cognitive budget. It learns to maximise recommendations for articles you care about while stopping before your capacity is exceeded.

---

## Tech Stack

| Component | Technology |
|---|---|
| Web app | Streamlit |
| Classification | scikit-learn (LinearSVC, TF-IDF, GridSearchCV) |
| RL agent | PyTorch (DQN, replay buffer, target network) |
| Data | AG News dataset (train.csv) |
| Live feeds | BBC & Guardian RSS (XML parsing via requests + ElementTree) |
| Preprocessing | regex, NumPy, MinMaxScaler |

---

## Project Structure

```
├── news_app.py          # Main Streamlit app (classifier + RL agent + UI)
├── INTERNSHIP.ipynb     # Model development notebook (EDA, training, evaluation)
├── train.csv            # AG News dataset (required — not included)
└── README.md
```

---

## Getting Started

### Prerequisites

```bash
pip install streamlit pandas numpy scikit-learn torch requests
```

### Dataset

Download the AG News dataset (`train.csv`) from [Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset) and place it in the root directory.

The file should have three columns: `label`, `title`, `description`.

### Run the App

```bash
streamlit run news_app.py
```

On first launch, the app trains both models (LinearSVC + DQN). This takes roughly 30 seconds and is cached — subsequent loads are instant.

---

## Usage

**Onboarding (first screen)**
1. Set your interest level for each news category using sliders (0–5)
2. Choose your reading capacity: Quick, Moderate, or Deep
3. Click **Show My Feed**

**Your Feed**
- Articles are fetched live from 8 RSS feeds
- Each article shows its category, cognitive load score, and the RL agent's decision (Recommend / Skip)
- Expand the Details panel on any article to see Q-values, category confidence scores, and text stats
- Use **Refresh Feed** to fetch new articles or **Change Preferences** to restart

---

## Model Performance

| Metric | Score |
|---|---|
| Test accuracy | 91.23% |
| Cross-validation accuracy | 90.67% |
| Training set | 96,000 articles |
| Test set | 24,000 articles |
| Categories | World, Sports, Business, Sci/Tech |

Tuning was done with GridSearchCV across: `C` ∈ {0.01, 0.1, 1.0, 10.0}, `loss` ∈ {hinge, squared_hinge}, 5-fold cross-validation.

---

## Limitations

- The RL agent is trained on simulated rewards, not real user feedback — it approximates preferences but does not learn from actual interactions
- Cognitive load features are proxy measures; they capture text complexity but not individual reading ability
- RSS feeds may be unavailable depending on network or source changes

---

## Future Work

- Replace LinearSVC with a transformer model (BERT/DistilBERT) for better semantic understanding
- Replace proxy cognitive load features with readability scores (Flesch-Kincaid, Dale-Chall)
- Train the RL agent on real user feedback via an online learning loop
- Add persistent user profiles across sessions
- Deploy as a containerised web service with live data ingestion

---

## References

- Sweller, J. (1988). Cognitive load during problem solving. *Cognitive Science*, 12(2), 257–285.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Zhang, W., Quintana, M., & Miller, C. (2024). Recommender systems and reinforcement learning for human-building interaction. *ScienceDirect*.

---

## Author

**Ebijuwa Stephanie**  
MSc Student — School of Computing, Engineering and Digital Technologies  
Teesside University, Middlesbrough
