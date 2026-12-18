# Ad CTR Prediction & Calibrated Bid Optimization (Avazu)

End-to-end click-through-rate (CTR) prediction on ~12M ad impressions from the
[Avazu CTR Prediction](https://www.kaggle.com/c/avazu-ctr-prediction) dataset:
a DeepFM model in PyTorch, probability calibration, statistical evaluation, and a
budget-constrained bidding simulation.

CTR models drive ad bidding, so this project looks beyond AUC to **calibration**
(predicted probabilities must match real click rates) and to what better ranking is worth in a bidding setting.

## Results (held-out test day)

Time-based split: train on days 21-28, validate on day 29, test on day 30 (no leakage from the future).

| Model | AUC | Log loss | ECE* |
|---|---|---|---|
| Constant (train CTR) | 0.500 | 0.4552 | 0.0019 |
| Logistic regression (2M rows) | 0.7283 | 0.4116 | 0.0345 |
| XGBoost (count encoding) | 0.7074 | 0.4177 | 0.0320 |
| **DeepFM (3-seed average)** | **0.7453** | 0.4005 | 0.0228 |
| **DeepFM + isotonic calibration** | **0.7453** | **0.3981** | **0.0055** |
| XGBoost + isotonic | 0.7073 | 0.4144 | 0.0111 |
| Ensemble (XGB + DeepFM) + isotonic | 0.7370 | 0.4022 | 0.0084 |
| DeepFM + per-hour isotonic (negative result) | 0.7446 | 0.3985 | 0.0055 |

\*ECE = expected calibration error (20 quantile bins).

- DeepFM beats logistic regression by **+0.017 AUC** (paired bootstrap on the test day, 100 resamples, 95% CI **0.0164-0.0176**) and by 0.013 log loss.
  The bootstrap treats impressions as independent and covers sampling noise on this one test day only, not day-to-day variation.
- Isotonic calibration, fit on the validation day, cut ECE from 0.023 to 0.006.
- Calibrating separately per hour of day did **not** help (reported as a negative result).
- Averaging with the weaker XGBoost hurt, so DeepFM alone is the reported model.

Reliability curves on the test day (closer to the dashed diagonal is better calibrated):

![Reliability curve](results/calibration.png)

Other plots: `results/feature_importance.png` (XGBoost) and `results/learning_curve.png` (XGBoost learning curve, non-monotonic, so inconclusive).

## Bid simulation (simulated market prices)

Avazu contains no bid or price data, so the market price is **simulated**
(log-normal around the average click value, independent of the impression).
Each strategy's bid scale is tuned so total spend equals the same budget (25% of the cost of winning everything),
so strategies are compared on clicks at equal spend. Averaged over 5 random market draws.

| Strategy | Clicks vs. flat bid | CPC vs. flat bid |
|---|---|---|
| Flat bid | baseline | baseline |
| pCTR bid: XGBoost | +22.4% | -18.4% |
| pCTR bid: Ensemble (calibrated) | +28.1% | -22.0% |
| **pCTR bid: DeepFM** | **+29.8%** | **-22.9%** |
| Control: shuffled pCTR | -17.8% | +21.7% |

The shuffled-score control does worse than the flat bid, which indicates that the gain comes from ranking impressions well
and not from simply varying bids. Because the simulated price does not depend on the impression, this favors
value-based bidding; the numbers illustrate the idea and are **not** a real revenue claim.
The "std" columns in the notebook reflect random market draws only, not model uncertainty.

## Method

- **Data:** random 30% sample of the Avazu training file (~12.1M impressions), loaded in chunks. Strings are hashed to 31-bit integers,
  then compacted into a vocabulary; categories seen fewer than 3 times in train map to an "unknown" bucket.
- **Features:** 26 categorical fields, including device-ID x IP and IP x model user proxies, app-or-site ID, and IP x hour.
- **Split:** by day (train 21-28, validation 29, test 30).
- **Models:** logistic regression on sparse one-hot features; XGBoost (GPU) on count-encoded features;
  DeepFM (fused embedding table, first-order term, factorization-machine second-order term, MLP) with
  validation every quarter epoch, early stopping, and 3-seed averaging.
- **Calibration:** isotonic regression fit on the validation day, evaluated on the test day.
- **Error analysis:** AUC, log loss and predicted vs. actual CTR by traffic type (app/site), banner position and hour of day.

## Limitations (known)

- Trained on a 30% sample, not the full 40M rows.
- Bid simulation uses simulated prices (see above).
- XGBoost with count encoding was unstable across days: it is worse than logistic regression and its learning curve was not monotonic, so I draw no conclusion from it.
- DeepFM overfits after one epoch (validation log loss rises from ~0.380 to ~0.397 in epoch 2). Learning rate (5e-4 vs 1e-3) and dropout (0.2 vs 0.4) made almost no difference (0.3798-0.3804 validation log loss).
  I suspect the high-cardinality ID features but have not tested that.
- Hour-of-day drift: the model over-predicts at 00-05 (predicted 0.172 vs. actual 0.145) and calibration on the validation day does not fix it.
- Validation loss (~0.380) is lower than test loss (~0.400); I did not diagnose this day-to-day shift.
- Confidence intervals come from one test day.

## How to run

1. On Kaggle, join the Avazu CTR Prediction competition, create a notebook, add the competition data as input, and enable a GPU.
2. Import `notebooks/ctr_deepfm_avazu.ipynb` and run all cells (about 20-70 minutes depending on load times).
3. Outputs (`results.csv`, `bid_simulation.csv`, plots) are written to `/kaggle/working`.

The dataset is not included in this repository; download it from Kaggle under its terms.

## Repository layout

```
notebooks/ctr_deepfm_avazu.ipynb   # full pipeline with outputs
results/                           # plots and CSV outputs exported from Kaggle
requirements.txt
```
