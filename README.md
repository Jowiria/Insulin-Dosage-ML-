# Insulin-Dosage-ML-
Machine Learning Team Project
# Insulin Dosage Level Classification — Preprocessing & Feature Assembly Guide

## 1. Preprocessing Overview (What Has Been Done)

### Chronological Ordering & Group-Wise Integrity
- Data is sorted chronologically per patient (`id`, `date`) before any time-series operations so events stay in sequence and patient histories never mix across `groupby('id')`.

### Constant & Metadata Column Removal
- **Zero-variance / constant columns** (`source_file`, `cgm_device`, `insulin_delivery_algorithm`, `insulin_delivery_device`, `insulin_delivery_modality`) were dropped because they carry no predictive signal.
- **`subject_split_across_traintest`** is treated as split metadata rather than a patient clinical/behavioral feature and excluded from model inputs (`X`).

### Missing Value Imputation
- **Continuous pump & sensor signals (`CGM`, `basal`, `insulin`):** Imputed within each patient group (`groupby('id')`) using linear interpolation (`interpolate(method='linear')`) followed by `ffill()` and `bfill()` to handle gaps at the start or end of a patient's timeline.
- **Event-based columns (`bolus`, `carbs`):** Missing values (`NaN`) were filled with `0.0`, reflecting periods with no recorded bolus dose or carbohydrate intake at that timestamp.

### Categorical Encoding
- Categorical columns (`gender`, `misc_notes`) were converted using One-Hot Encoding (`pd.get_dummies`) into numeric indicator columns so all models receive numeric features with consistent column structure.

---

## 2. What to Watch Out for When Selecting Features (`X`) & Avoiding Data Leakage

When assembling the final feature matrix (`X`), target (`y`), and train/test split for the team, keep these guardrails in mind:

1. **Target Definition & Same-Timestamp Leakage (`insulin`, `basal`, `bolus`):**
   - Double-check how the target class/threshold is defined once finalized with the TA.
   - Avoid including raw columns in `X` at timestamp `t` that directly reveal or trivially compute the target at timestamp `t` (for example, if dosage level is derived from `insulin`, `basal`, or `bolus` at time `t`, feeding those exact same unshifted values into `X` causes target leakage).
   - If historical context is needed, use lagged/shifted or rolling features (`shift`, `rolling`) computed strictly **within `groupby('id')`** and only using past observations (`t - k` up to `t` or `t - 1`, depending on target timing).

2. **Identifiers & Timestamps in `X`:**
   - Keep `id` and `date` for grouping, sorting, or splitting—do not leave raw timestamps or raw `id` numbers inside `X` unless intentionally encoded/engineered as domain features.

3. **Consistent Train/Test Split & Column Alignment:**
   - Everyone on the team should use the agreed-upon `train/test` split (`random_state`) and verify that `X_train` and `X_test` have the exact same columns in the same order before training or evaluating models.

4. **Future-Looking Features (`shift(-k)` or Whole-Dataset Aggregations):**
   - Never use negative shifts (`shift(-k)`) that pull future readings into an earlier row, and avoid computing target-dependent statistics across the full dataset before splitting.
