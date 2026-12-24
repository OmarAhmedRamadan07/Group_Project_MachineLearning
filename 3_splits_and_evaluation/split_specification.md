# Split & Evaluation Specification — Cross-Regime Cold-Rolling Diagnosis
**Course:** CET351 – Machine Learning | **Project:** Cross-Regime Cold-Rolling Diagnosis

## 1. Guiding Principles (Zero Data Leakage)
1. **Leak-Free Product Identification:** Product identity (`product_id`) is derived **strictly** from the 5 order-specification columns (`thickness_entry`, `thickness_exit`, `width`, `ys_entry`, `ys_exit`), which are fixed prior to rolling and invariant to equipment faults.
2. **Chronological Stream Preservation:** Coils arrive in short runs (`median = 5–6` coils). All temporal splits preserve original `stream_idx` order without random shuffling across past and future coils.
3. **Held-Out Source Validation Before Final Evaluation:** Decision thresholds and the **Selective Signature Transfer** feature-weighting objective are developed exclusively on **held-out source products** (`heldout_source_val` in `ds4`), never touching final unseen-product or post-shift evaluation splits.
4. **Documented Source–Target & Internal Shift Structure:**
   - `ds4` (`20,001` coils, `20` products, `16` fault labels) represents stationary multi-product operation and shares its `20` baseline products with the initial regime of `ds6`.
   - `ds6` (`20,008` coils, `20 → 25` products) contains **two internal shifts**: `5` new unseen products enter at **coil `8,000`**, and production capacity / rolling speed steps up by **+30%** at **coil `15,999`**.
   - `ds5` (`20,005` coils, `4 → 5` products) has a completely disjoint product catalog (`1` new product at **coil `8,037`**, +30% speed jump at **coil `16,000`**) and is evaluated as a **self-contained internal-shift stream**.
5. **Strict Adaptation vs. Evaluation Separation & Equal Label Budgets:**
   - Following the capacity shift at coil `~16,000` in `ds6` (and `ds5`), the **first `600` chronological post-shift coils** form `adapt_pool_ds6` (`15,999..16,598`), while all remaining post-shift coils (`16,599..20,007`, `3,409` coils) form `eval_ds6_high_cap`.
   - Unsupervised domain adaptation (CORAL) accesses only unlabeled `X` from `adapt_pool`, and supervised few-shot adaptation compares all methods under identical chronological label budgets $B \in \{0, 50, 150, 300, 600\}$ drawn strictly from `adapt_pool`.

## 2. Partition Summary (`splits.py`)
| Split Key | Dataset | Stream Range | Products | Role |
| :--- | :---: | :---: | :---: | :--- |
| `source_train` | `ds4` | First 80% of 12 seen products | 12 seen | Fit Healthy-Reference Regressor (healthy coils only) & diagnostic classifiers |
| `source_chrono_test` | `ds4` | Final 20% of 12 seen products | 12 seen | Chronological future evaluation on known products |
| `heldout_source_val` | `ds4` | Full stream of 4 held-out grades | 4 unseen | Tune Selective Signature Transfer objective & per-label F1 thresholds **only** |
| `eval_unseen_ds4` | `ds4` | Full stream of 4 test grades | 4 unseen | Final unseen-product evaluation under stationary capacity |
| `eval_ds6_new_products` | `ds6` | `8,000..15,998` (unseen grades) | 13 unseen | Mid-stream unseen-product evaluation before speed jump |
| `adapt_pool_ds6` | `ds6` | `15,999..16,598` (`600` coils) | 25 | Adaptation-only pool for CORAL & equal-budget adaptation ($B \le 600$) |
| `eval_ds6_high_cap` | `ds6` | `16,599..20,007` (`3,409` coils) | 25 (`13` unseen) | Final cross-regime evaluation (+30% speed + unseen products) |
| `ds5_source_train` / `eval_ds5_high_cap` | `ds5` | `0..8,036` $\rightarrow$ `16,600..20,004` | `3` seen $\rightarrow$ `5` | Self-contained internal-shift stream benchmark |

## 3. Unified Evaluation Metrics (`evaluation.py`)
Every model outputs a `(N, 16)` probability matrix evaluated with its `heldout_source_val`-calibrated thresholds:
1. **Fault PR-AUC (Macro)** across all active labels (plus coil-level **Any-Fault PR-AUC**).
2. **Macro-F1 (16 Labels)** and **Mechanical Macro-F1 (11 Non-Electric Labels)** so the simulator's algebraic `Electric` shortcut does not obscure harder mechanical diagnosis (`WorkRoll`, `Bearing`, `Reduction`).
3. **Stand-Localization Accuracy (%)** across coils carrying stand-level faults (`Stands 1..5`).
4. **Healthy Unseen False-Alarm Rate (%)** on verified normal coils belonging to products unseen during training.
