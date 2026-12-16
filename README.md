# 🌿 Eco-Branding Strategic Decision Framework (real survey data)

Prescriptive analytics for green advertising: prediction of green purchase intention, driver analysis,
consumer segmentation, an attitude path model, a lever-mix optimiser and a scenario simulator.

**Data:** Bhale, S. (2026). *Empirical Dataset on Green Marketing Effectiveness and Sustainable Consumption*.
Mendeley Data, V1. doi:10.17632/tz26kwv64c.1 (n = 600).

## Files
```
eco_branding/
├── app.py            ← Streamlit app
├── eco_core.py       ← All analysis code (used by the app AND the paper results)
├── eco_results.py    ← Produces every table/figure for the paper
├── data/Dataset.csv  ← The survey data
├── paper_results/    ← Output of eco_results.py (Excel + figures)
├── PAPER_NOTES.md    ← Key results and what to write in the paper
├── requirements.txt
└── README.md
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py          # the app
python eco_results.py         # regenerate paper tables and figures
```

## Deploy on Streamlit Community Cloud
Upload `app.py`, `eco_core.py`, `requirements.txt` and the `data` folder (with `Dataset.csv`) to GitHub,
then deploy with main file `app.py`.
