# 🌿 Eco-Branding Strategic Decision Framework
## Setup & Run Guide

---

## ✅ STEP 1 — Install Python
If you don't have Python installed:
1. Go to https://www.python.org/downloads/
2. Download Python 3.11 or newer
3. During installation, CHECK ✅ "Add Python to PATH"
4. Click Install Now

---

## ✅ STEP 2 — Open VS Code Terminal
1. Open VS Code
2. Press **Ctrl + ` ** (backtick key, top-left of keyboard) to open terminal
3. You should see a black/dark terminal panel at the bottom

---

## ✅ STEP 3 — Navigate to project folder
In the terminal, type:

```
cd path\to\eco_branding
```

Example (Windows):
```
cd C:\Users\YourName\Downloads\eco_branding
```

Example (Mac/Linux):
```
cd ~/Downloads/eco_branding
```

---

## ✅ STEP 4 — Install all libraries (ONE TIME ONLY)
Copy and paste this into the terminal, press Enter:

```
pip install -r requirements.txt
```

Wait for everything to install (2-3 minutes). You'll see green text scrolling.

---

## ✅ STEP 5 — Run the app
```
streamlit run app.py
```

A browser window will open automatically at http://localhost:8501

---

## 🎯 What's Inside the App

| Tab | Feature | ML Used |
|-----|---------|---------|
| 📊 Dashboard | KPIs, charts, correlation heatmap | Exploratory Analysis |
| 🤖 Purchase Intent | Classifier + Live Prediction | Random Forest, Gradient Boosting, Logistic Regression |
| 👥 Segmentation | Consumer clusters + Radar | K-Means, PCA |
| 💰 WTP Regression | Willingness-to-Pay prediction | Gradient Boosting Regressor |
| 🎯 Strategy Optimizer | Brand lever scoring (fixed 0-100 scale) | Rule-based scoring engine |
| 📈 Prescriptive | Scenario simulation + ROI | Decision matrix + simulation |

---

## 🛠️ If you get errors

**Error: "streamlit is not recognized"**
→ Run: `pip install streamlit` then try again

**Error: "No module named sklearn"**
→ Run: `pip install scikit-learn`

**Error: Port already in use**
→ Run: `streamlit run app.py --server.port 8502`

---

## 📁 Files in this folder

```
eco_branding/
├── app.py            ← Main application (all code here)
├── eco_results.py    ← Produces every number and figure for the paper (python eco_results.py)
├── paper_results/    ← Output of eco_results.py: Eco_Paper_Results.xlsx + figures
├── CHANGES.md        ← What was fixed and what must change in the paper
├── requirements.txt  ← Library list
└── README.md         ← This file
```
