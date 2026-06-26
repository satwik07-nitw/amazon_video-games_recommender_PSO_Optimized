# 🎮 Video Game Recommender System with Particle Swarm Optimization

A collaborative filtering recommender system built on **Amazon Video Games Reviews** dataset, where **Particle Swarm Optimization (PSO)** is used to automatically tune SVD hyperparameters — outperforming default settings with fewer evaluations.

---

## 📊 Results

| Model | RMSE | MAE |
|-------|------|-----|
| Baseline SVD (default params) | 1.0562 | 0.7667 |
| **PSO-tuned SVD (optimized)** | **1.0411** | **-** |
| **Improvement** | **1.43%** | - |

### PSO Convergence Curve
![PSO Convergence](convergence_curve.png)

### Baseline vs PSO Comparison
![Comparison](comparison_chart.png)

### Rating Distribution
![Rating Distribution](rating_distribution.png)

---

## 🧠 How It Works

Traditional hyperparameter tuning (grid search) evaluates every combination exhaustively. **PSO** mimics a swarm of birds searching for food — each particle explores the hyperparameter space and shares information with the swarm, converging on the optimal solution faster.

**Hyperparameters tuned by PSO:**
| Parameter | Search Range | PSO Best |
|-----------|-------------|----------|
| `n_factors` | 10 – 100 | 65 |
| `lr_all` | 0.001 – 0.01 | 0.00898 |
| `reg_all` | 0.01 – 0.1 | 0.09554 |

---

## 📁 Project Structure

```
amazon-video-games-recommender/
│
├── 1_data_loading.ipynb        # Data loading & preprocessing
├── 2_baseline_model.ipynb      # Baseline SVD model
├── 3_pso_tuning.ipynb          # PSO hyperparameter optimization
├── 4_results_plots.ipynb       # Results visualization
│
├── convergence_curve.png       # PSO convergence plot
├── comparison_chart.png        # Baseline vs PSO bar chart
├── rating_distribution.png     # Dataset rating distribution
└── pso_results.json            # Saved PSO results
```

---

## 📦 Dataset

**Amazon Reviews 2023 — Video Games** by McAuley Lab (UCSD)

| Metric | Value |
|--------|-------|
| Raw reviews | 4,624,615 |
| After 5-core filtering | 857,505 |
| Unique users | 98,906 |
| Unique items | 26,354 |

---

## ⚙️ Tech Stack

- **Python 3.13**
- **scikit-surprise** — SVD matrix factorization
- **pyswarms** — Particle Swarm Optimization
- **pandas / numpy** — Data processing
- **matplotlib / seaborn** — Visualization
- **HuggingFace datasets** — Dataset loading

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/satwik07-nitw/amazon_video-games_recommender_PSO_Opti.git
cd amazon_video-games_recommender_PSO_Opti

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install datasets==2.19.0 scikit-surprise pyswarms pandas numpy matplotlib seaborn

# 4. Run notebooks in order
# 1_data_loading.ipynb → 2_baseline_model.ipynb → 3_pso_tuning.ipynb → 4_results_plots.ipynb
```

---

## 🔑 Key Takeaways

- PSO converged to a better solution in just **20 iterations with 10 particles** (200 total evaluations)
- Grid search over the same space would require thousands of evaluations
- PSO found `n_factors=65` outperforms the default `n_factors=50`, suggesting more latent factors capture video game preference patterns better

---

## 👤 Author

**Satwik Yadav**   
[GitHub](https://github.com/satwik07-nitw)
