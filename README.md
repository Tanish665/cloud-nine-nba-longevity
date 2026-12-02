# 🏀 Rookie Longevity Scout: Predicting 5-Year NBA Careers

**CIS 412 Team Project, Phase 2 · Team Cloud Nine**
Taran Srinivasan · Rubin Bobbili · Victor Garcia · Tanish Valecha · William Huang · Pranith Molakalapalli

Will an NBA rookie last **5+ years** in the league? This project uses rookie-season box-score stats to predict
career longevity, so front offices can decide who earns a second contract and long-term development investment.

| | |
|---|---|
| **Problem type** | Supervised binary classification (`TARGET_5Yrs`: 1 = career ≥ 5 yrs) |
| **Data** | 1,340 NBA rookie seasons, 19 stats (1,288 rows after cleaning) |
| **Final model** | Logistic Regression (L2, C = 0.3, balanced class weights), tuned with GridSearchCV |
| **Test ROC-AUC** | **0.802** (5-fold CV: 0.767; majority baseline: 0.500) |
| **Precision on 5+ yrs** | **81.6%** · **Recall on < 5 yrs:** 73.2% |
| **High-confidence tier** | 88% of these test players actually lasted 5+ years (league base rate 62%) |

## Repository contents
```
app.py                                  Streamlit app (scout a rookie, model performance, data explorer, batch scoring)
model_utils.py                          Shared cleaning, feature engineering and model code (used by notebook + app)
model_config.json                       Tuned hyperparameters + headline results written by the notebook
tree_model_config.json                  Selected Decision Tree / Random Forest settings and CV scores (section 5.1b)
NBA_Rookie_Longevity_CloudNine.ipynb    Full CRISP-DM analysis with all outputs
NBA_Rookie_Longevity_CloudNine.html     Same notebook exported to HTML
data/nba_logreg.csv                     Original dataset
figures/                                All charts and metric tables used in the presentation
figures/tree_oof_predictions.csv        Out-of-fold P(5+ yrs) for every training player (row_id, fold, tree + forest)
figures/tree_fold_scores.csv            Per-fold ROC-AUC, recall (< 5 yrs), precision and recall (5+ yrs) for the tree models
requirements.txt                        Pinned dependencies
.streamlit/config.toml                  App theme
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py                    # the app
jupyter notebook NBA_Rookie_Longevity_CloudNine.ipynb   # the analysis
```

## Method (CRISP-DM)
1. **Business understanding:** rookie contracts are multi-million-dollar, ~4-year commitments; the decision that matters is the second contract.
2. **Data understanding:** 62/38 class balance; missing 3P% only when 3PA = 0; 12 exact duplicates; 20 stat lines with contradictory labels (merged same-name players); right-censored recent players; heavy multicollinearity among volume stats.
3. **Data preparation:** de-duplication, removal of contradictory labels, 3P% → 0 when no attempts, drop 4 redundant columns, 6 engineered features (total minutes, true-shooting %, per-36 points/rebounds, assist-to-turnover, steals + blocks), stratified 80/20 split, scaling inside a pipeline.
4. **Modeling:** majority baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM; training-set vs 5-fold CV comparison exposes overfitting in tree models.
   Tree models in depth (§5.1b): pruning the Decision Tree (depth 4, min leaf 60) lifts CV AUC 0.598 → 0.724; the Random Forest adds +0.030 in all 5 folds,
   extra trees stop helping after ~200, and neither beats Logistic Regression. The tree's first split, total season minutes ≈ 1,500, is the same in every fold.
5. **Evaluation:** GridSearchCV for LR / RF / GB and a soft-voting ensemble; tuned LR wins on test ROC-AUC, precision (5+ yrs) and recall (< 5 yrs); probabilities converted into three decision tiers.
6. **Deployment:** this Streamlit app, plus ethical considerations, risks and mitigations in the presentation.

## Reproducibility
All randomness uses `random_state = 42`. The app retrains the identical pipeline at start-up from
`data/nba_logreg.csv` and `model_config.json` (a fraction of a second), so its numbers always match the notebook.
