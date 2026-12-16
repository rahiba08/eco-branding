# Changes and notes for the paper (16 Dec 2026)

## Code fixes in app.py

| # | Problem | Fix |
|---|---------|-----|
| 1 | "Gradient Boosting" classifier crashed (`GradientBoostingClassifier` was never imported) | Import added |
| 2 | Strategy scores were rescaled 0–100 separately for every strategy, so two strategies could not be compared | Fixed scale: score ÷ maximum possible score × 100, the same for every strategy |
| 3 | Sliders for recycled material, loyalty programme and community involvement were not used in the score | Removed (radar now shows the levers that are actually used) |
| 4 | Fixed "high alignment > 65" made no sense on the new scale | Adjustable threshold slider (default 40) |
| 5 | Decision-matrix values ("+12% repeat purchase" etc.) are fixed text but looked like results | Labelled "illustrative" with a warning box; columns renamed "(assumed)" |
| 6 | Segment naming rules could give two segments the same name | `name_segments()` gives every segment a unique, data-based name |
| 7 | Scenario baseline used noisy labels but the scenario used the noise-free formula, so a "no change" scenario did not give 0 | Baseline now computed the same way; a no-change scenario gives exactly 0 |
| 8 | Text said the scenario uses "the trained models" but it used the formulas | Scenario now shows BOTH: formula-based (ground truth) and trained Gradient Boosting estimate |
| 9 | Advice text said eco-knowledge lifts WTP "~0.8% per point" | Corrected to 0.5 (the coefficient in the WTP formula) |

The data generator is unchanged, so the paper's Equations (1) and (2) still describe the data.

## Results for the paper

Run `python eco_results.py` → `paper_results/Eco_Paper_Results.xlsx` + figures.
It uses exactly the same code and defaults as the app (500 consumers, seed 42) and was checked
against the app: classifier accuracies, R², strategy scores and segment names match.

**Copy numbers into the paper only from Eco_Paper_Results.xlsx.**

Key results (seed 42, n = 500, test n = 125):

- Purchase intent accuracy: Random Forest 71.2%, Gradient Boosting 75.2%, Logistic Regression 75.2%;
  best achievable given the noise ≈ 72.8% (oracle row). Over 10 extra datasets: LR 74.8 ± 4.9%, GB 71.5 ± 3.4%.
- WTP R²: Gradient Boosting 0.26, Random Forest 0.30, Linear Regression 0.40; best achievable 0.41.
- Linear regression recovers the true WTP weights (sheet "Weight recovery").
- Strategy (fixed 0–100 scale): Baseline 30.7, Green Aggressive 37.6, Price Competitive 31.7.
- Scenario (eco-knowledge +2, brand trust +1.5): intent 49.0% → 74.6% (formula), 49.8% → 71.8% (trained model);
  WTP 14.56% → 16.39% (formula), 14.45% → 16.17% (trained model).

## What must change in the paper text

1. Present it as a **simulation study**: data generated with known drivers; the question is whether the
   framework recovers them and gives correct recommendations. Do not call results "empirical findings".
2. Replace every number (old values such as 84.1%, R² 0.871, 58.3/41.2%, +7.2 pp, $972,000 are not produced by the code).
3. Remove the generation and region "findings": age is drawn around 35 (only 5 Boomers) and region/channel
   are random, so differences are noise.
4. Describe the strategy optimizer as a rule-based scoring model (Eq. 5) on a fixed scale, and drop the three removed levers.
5. Mark the decision matrix as illustrative or remove it.
6. Abstract: eco-knowledge effect is 0.5 (not 0.8) percentage points per unit.
7. References: cite [13]–[18] in the text or delete them; [5] is W. Reinartz, not R. Reinartz.
