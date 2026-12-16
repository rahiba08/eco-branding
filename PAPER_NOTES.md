# Paper notes – eco-branding framework on real data (16 Dec 2026)

All numbers below come from `paper_results/Eco_Paper_Results.xlsx` (run `python eco_results.py`).
The Streamlit app uses the same code (`eco_core.py`), so it shows the same numbers.

## What changed
The paper no longer uses synthetic data. It now uses a public survey:

> Bhale, S. (2026). *Empirical Dataset on Green Marketing Effectiveness and Sustainable Consumption*.
> Mendeley Data, V1. doi:10.17632/tz26kwv64c.1

- n = 600 consumers (India), 5-point Likert, 3 items per construct.
- Constructs: Green Colour (GC), Eco-label Presence (EP), Positive Ad Framing (PF), Advertisement Length (AL),
  Ad Message Credibility (AMC, columns AR_TAM), Celebrity Credibility (CC, columns AR_TC),
  Health Consciousness (HC), Environmental Concern (ENV), Social Influence (SI), Attitude (ATT),
  Purchase Intention (PI); demographics (gender, age group, education, income – coded 1–5 as in the file).
- **Check on the Mendeley page:** licence (CC BY 4.0 allows reuse with citation) and that AR_TAM / AR_TC
  really are AMC / CC (assumed from the description order).
- Cleaning: one invalid cell ("d" for respondent 254, AC_PF_2) set to missing.

The old "willingness-to-pay" module is replaced by **purchase-intention regression** (the dataset has no WTP).

## Key results (copy exactly)
**Reliability:** Cronbach's α = 0.73–0.78 for all 11 constructs (all ≥ 0.70).

**High intent** (PI ≥ 3.5): 44.3% of consumers.

**Classification (repeated 5×5-fold CV):**
| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.734 ± 0.003 | 0.690 | 0.792 |
| Random Forest | 0.736 ± 0.005 | 0.686 | 0.773 |
| Gradient Boosting | 0.725 ± 0.007 | 0.676 | 0.780 |
| Majority baseline | 0.557 | – | 0.500 |

Without attitude: best accuracy 0.646, AUC 0.695 → attitude carries most of the signal.

**Regression of PI score:** R² = 0.380 (GB), 0.360 (RF), 0.355 (Linear); MAE ≈ 0.47–0.48 vs 0.589 baseline.

**Drivers:** attitude is dominant (std. β = 0.40, 95% CI 0.35–0.46). Significant direct predictors:
health consciousness (0.09), positive framing (0.06), green colour (0.06), celebrity credibility (0.05).

**Path model (total effect on PI per scale point):** health consciousness 0.23; green colour 0.14;
positive framing 0.14; celebrity credibility 0.13; environmental concern 0.10; eco-label 0.08;
social influence 0.08 (fully via attitude); ad credibility 0.06; ad length 0.01.

**Segments (K = 3, best silhouette 0.226 – modest separation, say so):**
| Segment | Share | High intent |
|---|---|---|
| Committed Green Enthusiasts | 51.0% | 60.1% |
| Disengaged Conventionals | 31.3% | 28.7% |
| Low Health Focus & Green Attitude | 17.7% | 26.4% |

**Prescriptive (budget = 2 improvement points):**
| Strategy | Expected high intent |
|---|---|
| Current (model) | 44.2% |
| Equal spread over 6 levers | 53.8% |
| All on best single lever (green colour) | 55.9% |
| **Optimised mix (GC +1.0, PF +0.5, CC +0.5)** | **58.0%** |

## Honest limitations to state in the paper
1. Cross-sectional survey → simulated lever effects are associations, not causal effects; recommend A/B tests.
2. Self-reported intention, not actual purchases (intention–behaviour gap).
3. One country, convenience sample; demographic codes not labelled in the source.
4. Linear path model has no interactions, so lever rankings are similar across segments; segments differ in baseline level.
5. Modest segment separation (silhouette 0.23).

## Paper structure (Springer, MAIDSS "AI in Business")
1. Introduction – attitude–behaviour gap; contribution list (framework, real-data validation, optimiser, open app).
2. Related work – green advertising, TPB/attitude, ML in marketing, prescriptive analytics.
3. Data – source, constructs, reliability, cleaning.
4. Method – prediction (CV), drivers, path model, segmentation, optimiser.
5. Results – tables above, figures fig1–fig5.
6. Managerial implications – spend on green colour, positive framing, credible endorsers; eco-labels work
   through attitude; ad length does not matter.
7. Limitations & future work.
8. Code and data availability – GitHub + Streamlit link + dataset DOI.
