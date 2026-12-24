"""
Custom scikit-learn Pipeline Components for:
"Product-Conditioned Fault-Signature Learning for Cross-Regime Cold-Rolling Diagnosis"

Encapsulates all preprocessing, physics- & product-conditioned healthy-reference residual normalization
(with GroupKFold out-of-product residual calibration to prevent discrete-product overfitting),
inter-stand topology contrast features, held-out-source selective signature transfer,
and calibrated 16-label multilabel probabilistic classification inside a single serializable Pipeline.
"""
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

PRODUCT_COLS: List[str] = [
    "thickness_entry", "thickness_exit", "width", "ys_entry", "ys_exit"
]
TENSION_COLS: List[str] = [f"tension_{k}" for k in range(6)]
FEATURES: List[str] = (
    PRODUCT_COLS
    + [f"work_roll_diam_{s}" for s in range(1, 6)]
    + [f"work_roll_mileage_{s}" for s in range(1, 6)]
    + [f"reduction_{s}" for s in range(1, 6)]
    + TENSION_COLS
    + [f"roll_speed_{s}" for s in range(1, 6)]
    + [f"force_{s}" for s in range(1, 6)]
    + [f"torque_{s}" for s in range(1, 6)]
    + [f"gap_{s}" for s in range(1, 6)]
    + [f"motor_power_{s}" for s in range(1, 6)]
)
LABELS: List[str] = ["Anomaly_Reduction"] + [
    f"Anomaly_{fam}_{s}"
    for s in range(1, 6)
    for fam in ["Electric", "Bearing", "WorkRoll"]
]
COL_IDX: Dict[str, int] = {c: i for i, c in enumerate(FEATURES)}


def _ensure_2d_array(X) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X[FEATURES].to_numpy(dtype=np.float64)
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.shape[1] == len(FEATURES), f"Expected {len(FEATURES)} features, got {arr.shape[1]}"
    return arr


def _product_ids_from_array(arr: np.ndarray) -> np.ndarray:
    p_cols = [COL_IDX[c] for c in PRODUCT_COLS]
    rounded = np.round(arr[:, p_cols], 3)
    return np.array(["|".join(map(str, row)) for row in rounded], dtype=object)


def _oof_group_residual_sd(X_design: np.ndarray, Y_target: np.ndarray, groups: np.ndarray, alphas=(0.5, 5.0, 50.0, 250.0)):
    """
    Fits RidgeCV on healthy coils and estimates residual standard deviation via out-of-product GroupKFold
    so residual z-scores reflect realistic unseen-product prediction spread rather than memorized in-sample noise.
    """
    reg = RidgeCV(alphas=alphas).fit(X_design, Y_target)
    uniq_g = np.unique(groups)
    if len(uniq_g) >= 3:
        n_splits = min(6, len(uniq_g))
        gkf = GroupKFold(n_splits=n_splits)
        oof_err = np.zeros_like(Y_target, dtype=np.float64)
        for tr_i, va_i in gkf.split(X_design, Y_target, groups=groups):
            fold_reg = RidgeCV(alphas=alphas).fit(X_design[tr_i], Y_target[tr_i])
            oof_err[va_i] = Y_target[va_i] - fold_reg.predict(X_design[va_i])
        sd = np.std(oof_err, axis=0) + 1e-6
    else:
        sd = np.std(Y_target - reg.predict(X_design), axis=0) * 1.25 + 1e-6
    return reg, sd


class ProductConditionedResidualTransformer(BaseEstimator, TransformerMixin):
    """
    Product-Conditioned Healthy-Reference & Inter-Stand Topology Feature Representation.
    Supports exact single-component ablations:
      - use_reference : Fit product- & physics-conditioned healthy-reference models on verified normal training coils
                        and express stand behavior as out-of-product-calibrated residuals.
      - use_topology  : Add inter-stand neighbor residual contrasts, mill-wide stand dominance, tension-stress drops,
                        and pass-schedule coherence features to separate local faults from propagated effects.
      - condition_scale_adjust: Retain compact dimensionless product-regime conditioning ratios alongside residuals
                        rather than enforcing blind invariance across every feature.
    """

    def __init__(
        self,
        use_reference: bool = True,
        use_topology: bool = True,
        condition_scale_adjust: bool = True,
    ):
        self.use_reference = use_reference
        self.use_topology = use_topology
        self.condition_scale_adjust = condition_scale_adjust

    @staticmethod
    def _extract_rolling_physics(arr: np.ndarray):
        """
        Computes leak-free cold-rolling physical quantities (Bland & Ford strip geometry and load proxies)
        from the 51 measured coil variables.
        """
        h0 = np.maximum(arr[:, COL_IDX["thickness_entry"]], 1e-4)
        h_exit_spec = np.maximum(arr[:, COL_IDX["thickness_exit"]], 1e-4)
        w = np.maximum(arr[:, COL_IDX["width"]], 1.0)
        ys_in = np.maximum(arr[:, COL_IDX["ys_entry"]], 1.0)
        ys_out = np.maximum(arr[:, COL_IDX["ys_exit"]], ys_in + 1.0)
        tot_strain = np.maximum(np.log(h0 / h_exit_spec), 1e-4)

        # Strip thickness profile h_0, h_1, ..., h_5 across the 5 stands
        h_profile = [h0]
        for s in range(1, 6):
            r_s = np.clip(arr[:, COL_IDX[f"reduction_{s}"]], 1e-4, 0.95)
            h_profile.append(h_profile[-1] * (1.0 - r_s))

        # Specific inter-stand tension stress in MPa: tau_k / (width * h_k)
        ten_stress = np.column_stack([
            arr[:, COL_IDX[f"tension_{k}"]] / (w * h_profile[k])
            for k in range(6)
        ])

        phi_list, F_ratio_list, T_ratio_list, spring_list, elec_list = [], [], [], [], []
        stand_cov_list = []

        for s in range(1, 6):
            r_s = np.clip(arr[:, COL_IDX[f"reduction_{s}"]], 1e-4, 0.95)
            h_in_s = h_profile[s - 1]
            h_out_s = h_profile[s]
            dh_s = np.maximum(h_in_s - h_out_s, 1e-5)
            h_bar_s = 0.5 * (h_in_s + h_out_s)

            D_s = np.maximum(arr[:, COL_IDX[f"work_roll_diam_{s}"]], 1.0)
            R_s = 0.5 * D_s
            mile_s = arr[:, COL_IDX[f"work_roll_mileage_{s}"]]
            L_s = np.sqrt(R_s * dh_s)  # Deformed contact arc length (mm)

            # Interpolated flow stress (MPa) at stand s via cumulative logarithmic strain
            eps_s = np.clip(np.log(h0 / h_bar_s) / tot_strain, 0.0, 1.2)
            sigma_s = ys_in + (ys_out - ys_in) * eps_s
            F_phys_s = w * (2.0 / np.sqrt(3.0)) * sigma_s * L_s  # N

            F_s = arr[:, COL_IDX[f"force_{s}"]]
            T_s = arr[:, COL_IDX[f"torque_{s}"]]
            G_s = arr[:, COL_IDX[f"gap_{s}"]]
            W_s = np.maximum(arr[:, COL_IDX[f"roll_speed_{s}"]], 1e-4)
            P_s = arr[:, COL_IDX[f"motor_power_{s}"]]

            # 1) Fractional logarithmic strain share phi_s (sums to ~1 across stands 1..5)
            phi_s = -np.log(1.0 - r_s) / tot_strain
            # 2) Dimensionless rolling force factor F_s / F_phys_s
            f_rat = F_s / np.maximum(F_phys_s, 1.0)
            # 3) Dimensionless torque lever-arm factor T_s / (F_s * L_s) (isolates bearing excess torque!)
            t_rat = (T_s * 1e3) / np.maximum(F_s * L_s, 1.0)
            # 4) Mill-housing elastic stretch (h_out_s - gap_s) in mm
            stretch = h_out_s - G_s
            # 5) Electro-mechanical specific motor power P_s / (T_s * W_s) (invariant to +30% speed jump!)
            e_rat = (P_s * 1e3) / np.maximum(T_s * W_s, 1.0)

            phi_list.append(phi_s)
            F_ratio_list.append(f_rat)
            T_ratio_list.append(t_rat)
            spring_list.append(stretch)
            elec_list.append(e_rat)

            # Smooth physical covariates explaining healthy variations in f_rat, t_rat, stretch, e_rat
            aspect_s = L_s / h_bar_s
            ten_back = ten_stress[:, s - 1] / sigma_s
            ten_front = ten_stress[:, s] / sigma_s
            ten_diff_torque = ((arr[:, COL_IDX[f"tension_{s-1}"]] - arr[:, COL_IDX[f"tension_{s}"]]) * R_s) / np.maximum(F_s * L_s, 1.0)
            stand_cov_list.append(np.column_stack([
                aspect_s, r_s, D_s, mile_s, ten_back, ten_front, ten_diff_torque, F_s / 1e6, h_bar_s, sigma_s / 1e2
            ]))

        return {
            "phi": np.column_stack(phi_list),
            "f_rat": np.column_stack(F_ratio_list),
            "t_rat": np.column_stack(T_ratio_list),
            "stretch": np.column_stack(spring_list),
            "elec": np.column_stack(elec_list),
            "ten_stress": ten_stress,
            "stand_cov": stand_cov_list,
            "tot_strain": tot_strain,
            "hard_ratio": ys_out / ys_in,
        }

    def _product_linear_features(self, arr: np.ndarray) -> np.ndarray:
        p = arr[:, [COL_IDX[c] for c in PRODUCT_COLS]]
        tot_strain = np.log(np.maximum(arr[:, COL_IDX["thickness_entry"]], 1e-4) / np.maximum(arr[:, COL_IDX["thickness_exit"]], 1e-4))[:, None]
        hard_ratio = (arr[:, COL_IDX["ys_exit"]] / np.maximum(arr[:, COL_IDX["ys_entry"]], 1.0))[:, None]
        return np.hstack([p, tot_strain, hard_ratio])

    def fit(self, X, y=None):
        arr = _ensure_2d_array(X)
        if y is not None:
            y_arr = np.asarray(y, dtype=int)
            healthy_mask = (y_arr.max(axis=1) == 0) if y_arr.ndim == 2 else (y_arr == 0)
        else:
            healthy_mask = np.ones(len(arr), dtype=bool)
        if healthy_mask.sum() < 50:
            healthy_mask = np.ones(len(arr), dtype=bool)

        Xh = arr[healthy_mask]
        groups_h = _product_ids_from_array(Xh)
        self.raw_scaler_ = StandardScaler().fit(Xh)

        if self.use_reference:
            Xp_raw = self._product_linear_features(Xh)
            self.prod_scaler_ = StandardScaler().fit(Xp_raw)
            Xp = self.prod_scaler_.transform(Xp_raw)
            phys_h = self._extract_rolling_physics(Xh)

            # 1) Healthy pass-reduction strain share phi_1..5 & tension stress 0..5 predicted linearly from product specs
            self.reg_phi_, self.sd_phi_ = _oof_group_residual_sd(Xp, phys_h["phi"], groups_h)
            self.reg_ten_, self.sd_ten_ = _oof_group_residual_sd(Xp, phys_h["ten_stress"], groups_h)

            # 2) Per-stand healthy mechanical & electrical reference models with out-of-product residual SD
            self.stand_scalers_ = {}
            self.stand_regs_ = {}
            self.stand_sds_ = {}

            for s in range(1, 6):
                idx = s - 1
                # Force factor covariates (exclude actual F_s from predicting F_s!)
                cov_s = phys_h["stand_cov"][idx]
                X_cov_F = np.hstack([Xp, cov_s[:, [0, 1, 2, 3, 4, 5, 8, 9]]])
                # Torque, stretch, and electrical covariates (can condition stretch on F_s/1e6 and torque on ten_diff_torque)
                X_cov_all = np.hstack([Xp, cov_s])

                sc_F = StandardScaler().fit(X_cov_F)
                sc_A = StandardScaler().fit(X_cov_all)
                self.stand_scalers_[s] = (sc_F, sc_A)

                reg_f, sd_f = _oof_group_residual_sd(sc_F.transform(X_cov_F), phys_h["f_rat"][:, idx], groups_h)
                targets_other = np.column_stack([
                    phys_h["t_rat"][:, idx],
                    phys_h["stretch"][:, idx],
                    phys_h["elec"][:, idx],
                ])
                reg_o, sd_o = _oof_group_residual_sd(sc_A.transform(X_cov_all), targets_other, groups_h)
                self.stand_regs_[s] = (reg_f, reg_o)
                self.stand_sds_[s] = (float(sd_f), sd_o)

        _, names = self._compute_features(arr[:2])
        self.feature_names_out_ = names
        return self

    def _compute_features(self, arr: np.ndarray):
        feats = []
        names = []

        if not self.use_reference:
            X_sc = self.raw_scaler_.transform(arr)
            for j, col in enumerate(FEATURES):
                feats.append(X_sc[:, j])
                names.append(f"raw_{col}")

            red_z = np.column_stack([X_sc[:, COL_IDX[f"reduction_{s}"]] for s in range(1, 6)])
            ten_z = np.column_stack([X_sc[:, COL_IDX[f"tension_{k}"]] for k in range(6)])
            force_z = np.column_stack([X_sc[:, COL_IDX[f"force_{s}"]] for s in range(1, 6)])
            torque_z = np.column_stack([X_sc[:, COL_IDX[f"torque_{s}"]] for s in range(1, 6)])
            gap_z = np.column_stack([X_sc[:, COL_IDX[f"gap_{s}"]] for s in range(1, 6)])
            power_z = np.column_stack([X_sc[:, COL_IDX[f"motor_power_{s}"]] for s in range(1, 6)])
            specT_z = torque_z - force_z
        else:
            Xp = self.prod_scaler_.transform(self._product_linear_features(arr))
            phys = self._extract_rolling_physics(arr)

            red_z = (phys["phi"] - self.reg_phi_.predict(Xp)) / self.sd_phi_[None, :]
            ten_z = (phys["ten_stress"] - self.reg_ten_.predict(Xp)) / self.sd_ten_[None, :]

            f_z_list, t_z_list, g_z_list, e_z_list, raw_t_z_list = [], [], [], [], []
            for s in range(1, 6):
                idx = s - 1
                cov_s = phys["stand_cov"][idx]
                X_cov_F = np.hstack([Xp, cov_s[:, [0, 1, 2, 3, 4, 5, 8, 9]]])
                X_cov_all = np.hstack([Xp, cov_s])
                sc_F, sc_A = self.stand_scalers_[s]
                reg_f, reg_o = self.stand_regs_[s]
                sd_f, sd_o = self.stand_sds_[s]

                zf = (phys["f_rat"][:, idx] - reg_f.predict(sc_F.transform(X_cov_F))) / sd_f
                pred_o = reg_o.predict(sc_A.transform(X_cov_all))
                zo = (np.column_stack([phys["t_rat"][:, idx], phys["stretch"][:, idx], phys["elec"][:, idx]]) - pred_o) / sd_o[None, :]

                f_z_list.append(zf)
                t_z_list.append(zo[:, 0])   # Specific torque residual (Bearing isolated!)
                g_z_list.append(zo[:, 1])   # Elastic stretch / gap residual
                e_z_list.append(zo[:, 2])   # Electro-mechanical efficiency residual (Electric isolated!)
                raw_t_z_list.append(zf + zo[:, 0])  # Total drive torque residual (WorkRoll + Bearing combined)

            force_z = np.column_stack(f_z_list)
            specT_z = np.column_stack(t_z_list)
            gap_z = np.column_stack(g_z_list)
            power_z = np.column_stack(e_z_list)
            torque_z = np.column_stack(raw_t_z_list)

            for s in range(1, 6):
                idx = s - 1
                for col_vec, nm in [
                    (red_z[:, idx], f"res_strain_share_{s}"),
                    (force_z[:, idx], f"res_force_factor_{s}"),
                    (specT_z[:, idx], f"res_bearing_torque_{s}"),
                    (torque_z[:, idx], f"res_total_torque_{s}"),
                    (gap_z[:, idx], f"res_mill_stretch_{s}"),
                    (power_z[:, idx], f"res_motor_eff_{s}"),
                ]:
                    feats.append(col_vec)
                    names.append(nm)

            for k in range(6):
                feats.append(ten_z[:, k])
                names.append(f"res_tension_stress_{k}")

            if self.condition_scale_adjust:
                # Dimensionless operating-regime context (partial invariance rather than blind invariance everywhere)
                feats.append(phys["tot_strain"])
                names.append("ctx_total_log_strain")
                feats.append(phys["hard_ratio"])
                names.append("ctx_work_hardening_ratio")
                for s in range(1, 6):
                    feats.append(phys["stand_cov"][s - 1][:, 0])  # L_s / h_bar_s contact aspect ratio
                    names.append(f"ctx_contact_aspect_{s}")

        if self.use_topology:
            families = [
                ("force", force_z),
                ("specT", specT_z),
                ("torque", torque_z),
                ("power", power_z),
                ("gap", gap_z),
                ("red", red_z),
            ]
            for fam_name, mat in families:
                med = np.median(mat, axis=1)
                for s in range(1, 6):
                    idx = s - 1
                    nbrs = [u for u in [idx - 1, idx + 1] if 0 <= u < 5]
                    nbr_mean = mat[:, nbrs].mean(axis=1)
                    feats.append(mat[:, idx] - nbr_mean)
                    names.append(f"topo_nbr_contrast_{fam_name}_{s}")
                    feats.append(mat[:, idx] - med)
                    names.append(f"topo_mill_dom_{fam_name}_{s}")

            for s in range(1, 6):
                feats.append(ten_z[:, s] - ten_z[:, s - 1])
                names.append(f"topo_tension_drop_{s}")

            feats.append(np.max(np.abs(red_z), axis=1))
            names.append("topo_max_abs_strain_res")
            feats.append(np.std(red_z, axis=1))
            names.append("topo_std_strain_res")
            feats.append(np.max(np.abs(force_z), axis=1) - np.median(np.abs(force_z), axis=1))
            names.append("topo_force_peak_concentration")

        return np.column_stack(feats), names

    def transform(self, X) -> np.ndarray:
        arr = _ensure_2d_array(X)
        Z, _ = self._compute_features(arr)
        return Z

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


class SelectiveSignatureSelector(BaseEstimator, TransformerMixin):
    """
    Applies feature selection & transferability weighting developed STRICTLY on held-out source products
    prior to final evaluation.
    """

    def __init__(
        self,
        selected_indices: Optional[Sequence[int]] = None,
        feature_weights: Optional[Sequence[float]] = None,
    ):
        self.selected_indices = selected_indices
        self.feature_weights = feature_weights

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        n_cols = arr.shape[1]
        self.idx_ = (
            np.arange(n_cols, dtype=int)
            if self.selected_indices is None
            else np.asarray(self.selected_indices, dtype=int)
        )
        if self.feature_weights is None:
            self.w_ = np.ones(len(self.idx_), dtype=np.float64)
        else:
            w_full = np.asarray(self.feature_weights, dtype=np.float64)
            self.w_ = w_full[self.idx_] if len(w_full) == n_cols else w_full
        return self

    def transform(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, self.idx_] * self.w_[None, :]


def compute_selective_transfer_scores(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    prod_train: Sequence[str],
    Z_val: np.ndarray,
    Y_val: np.ndarray,
    prod_val: Sequence[str],
    feature_names: Sequence[str],
    instability_penalty: float = 1.5,
    keep_fraction: float = 0.78,
) -> pd.DataFrame:
    """
    Selective Signature Transfer objective computed STRICTLY on (source_train, heldout_source_val):
      J(j) = DiagnosticUtility(j) / (1 + lambda * HealthyCrossProductInstability(j))
    Preserves high-J transferable residual signatures + dimensionless operating-context features ('ctx_*')
    while pruning/attenuating residual terms that drift across unseen healthy products.
    """
    Yt = np.asarray(Y_train, dtype=int)
    Yv = np.asarray(Y_val, dtype=int)
    h_tr = Yt.max(axis=1) == 0
    h_va = Yv.max(axis=1) == 0

    Z_all = np.vstack([Z_train, Z_val])
    Y_all = np.vstack([Yt, Yv])
    h_all = Y_all.max(axis=1) == 0

    mu_tr = Z_train[h_tr].mean(axis=0)
    sd_tr = Z_train[h_tr].std(axis=0) + 1e-6
    mu_va = Z_val[h_va].mean(axis=0)
    sd_va = Z_val[h_va].std(axis=0) + 1e-6

    df_h = pd.DataFrame(Z_all[h_all])
    df_h["p"] = np.concatenate([np.asarray(prod_train)[h_tr], np.asarray(prod_val)[h_va]])
    between_prod_sd = df_h.groupby("p").mean().std(axis=0).to_numpy() / sd_tr

    mean_shift = np.abs(mu_va - mu_tr) / sd_tr
    scale_shift = np.abs(np.log(sd_va / sd_tr))
    instability = mean_shift + 0.75 * scale_shift + 0.75 * between_prod_sd

    mu_h_all = Z_all[h_all].mean(axis=0)
    sd_h_all = Z_all[h_all].std(axis=0) + 1e-6
    diag_util = np.zeros(Z_train.shape[1], dtype=np.float64)
    for l_idx in range(Y_all.shape[1]):
        pos = Y_all[:, l_idx] == 1
        if pos.sum() >= 5:
            sep = np.abs(Z_all[pos].mean(axis=0) - mu_h_all) / sd_h_all
            diag_util = np.maximum(diag_util, sep)

    transfer_score = diag_util / (1.0 + instability_penalty * instability)
    is_ctx = np.array([str(nm).startswith("ctx_") for nm in feature_names], dtype=bool)

    n_keep = max(16, int(round(keep_fraction * len(feature_names))))
    non_ctx_indices = np.flatnonzero(~is_ctx)
    ranked_non_ctx = np.argsort(-transfer_score[~is_ctx])
    keep_non_ctx = set(non_ctx_indices[ranked_non_ctx[: max(1, n_keep - int(is_ctx.sum()))]])
    selected_mask = np.array([(i in keep_non_ctx) or is_ctx[i] for i in range(len(feature_names))], dtype=bool)

    weights = np.where(is_ctx, 1.0, 1.0 / np.sqrt(1.0 + instability_penalty * instability))

    return pd.DataFrame({
        "feature_idx": np.arange(len(feature_names)),
        "feature": list(feature_names),
        "is_context": is_ctx,
        "diagnostic_utility": diag_util,
        "cross_product_instability": instability,
        "transfer_score": transfer_score,
        "weight": weights,
        "selected": selected_mask,
    })


class MultilabelProbClassifier(BaseEstimator, ClassifierMixin):
    """
    16-output multilabel probabilistic classifier whose predict_proba(X) returns a clean (N, 16) float64 matrix
    and whose predict(X) applies held-out-source-calibrated per-label decision thresholds.
    """

    def __init__(
        self,
        base_estimator=None,
        thresholds: Optional[Dict[str, float]] = None,
        use_balanced_weights: bool = True,
    ):
        self.base_estimator = base_estimator
        self.thresholds = thresholds
        self.use_balanced_weights = use_balanced_weights

    def _default_base(self):
        return HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.055,
            max_leaf_nodes=23,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42,
        )

    def fit(self, X, y):
        arr = np.asarray(X, dtype=np.float64)
        Y = np.asarray(y, dtype=int)
        assert Y.ndim == 2 and Y.shape[1] == len(LABELS), f"Expected (N, 16) label matrix, got {Y.shape}"

        template = self.base_estimator if self.base_estimator is not None else self._default_base()
        self.estimators_ = []
        self.constant_probs_ = {}

        for j in range(Y.shape[1]):
            yj = Y[:, j]
            n_pos = int(yj.sum())
            if n_pos == 0 or n_pos == len(yj):
                self.estimators_.append(None)
                self.constant_probs_[j] = float(yj.mean())
                continue

            est = clone(template)
            if self.use_balanced_weights:
                neg = len(yj) - n_pos
                pos_weight = float(np.clip(np.sqrt(neg / max(n_pos, 1)), 2.0, 10.0))
                sw = np.where(yj == 1, pos_weight, 1.0)
                try:
                    est.fit(arr, yj, sample_weight=sw)
                except TypeError:
                    est.fit(arr, yj)
            else:
                est.fit(arr, yj)
            self.estimators_.append(est)

        self.classes_ = np.arange(len(LABELS))
        return self

    def predict_proba(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        probs = np.zeros((len(arr), len(LABELS)), dtype=np.float64)
        for j, est in enumerate(self.estimators_):
            if est is None:
                probs[:, j] = self.constant_probs_[j]
            elif hasattr(est, "predict_proba"):
                p = est.predict_proba(arr)
                probs[:, j] = p[:, 1] if p.shape[1] > 1 else p[:, 0]
            else:
                raw = est.decision_function(arr)
                probs[:, j] = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        return probs

    def set_calibrated_thresholds(self, thresholds: Dict[str, float]) -> None:
        self.thresholds = dict(thresholds)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        t_map = self.thresholds or {l: 0.5 for l in LABELS}
        t_vec = np.array([t_map.get(l, 0.5) for l in LABELS], dtype=np.float64)
        return (probs >= t_vec[None, :]).astype(np.int8)
