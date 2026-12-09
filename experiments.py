from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel, SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    recall_score,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Sztywne granice fizyczne odczytow czujnikow pogodowych (brak wycieku danych)
PHYSICAL_BOUNDS = {
    "Temperature(F)": (-60.0, 135.0),
    "Wind_Chill(F)": (-80.0, 135.0),
    "Humidity(%)": (0.0, 100.0),
    "Pressure(in)": (25.0, 32.0),
    "Visibility(mi)": (0.0, 50.0),
    "Wind_Speed(mph)": (0.0, 150.0),
    "Precipitation(in)": (0.0, 20.0),
}

# Klucz identyfikacji duplikatow zdarzen bez sztucznego identyfikatora ID
DUP_SUBSET = [
    "Start_Time", "End_Time", "Start_Lat", "Start_Lng",
    "Severity", "Street", "City", "State",
]

BASE_NUMERIC_COLUMNS = [
    "Start_Lat", "Start_Lng", "Temperature(F)", "Wind_Chill(F)",
    "Humidity(%)", "Pressure(in)", "Visibility(mi)",
    "Wind_Speed(mph)", "Precipitation(in)",
]

CYCLICAL_TIME_COLUMNS = [
    "Hour_sin", "Hour_cos", "Weekday_sin", "Weekday_cos", "Month_sin", "Month_cos",
]

CATEGORICAL_COLUMNS = [
    "State", "Timezone", "Weather_Condition", "Wind_Direction", "Sunrise_Sunset",
]

BINARY_COLUMNS = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
    "Traffic_Signal", "Turning_Loop",
]

DOMAIN_NUMERIC_COLUMNS = ["Temp_Chill_Diff", "Road_Features_Count"]
DOMAIN_BINARY_COLUMNS = ["Is_Weekend", "Is_Rush_Hour"]
SKEWED_POSITIVE_COLUMNS = ["Precipitation(in)", "Wind_Speed(mph)"]


def _to_binary_int8(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype("int8")
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0) != 0).astype("int8")
    mapped = series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "t"})
    return mapped.astype("int8")


class AccidentFeatureTransformer(BaseEstimator, TransformerMixin):
    """Bezstanowy transformator cech zgodny ze standardem scikit-learn."""

    def __init__(
        self,
        clip_physical_bounds: bool = False,
        add_domain_features: bool = False,
        log1p_skewed: bool = False,
        binarize_flags: bool = False,
    ):
        self.clip_physical_bounds = clip_physical_bounds
        self.add_domain_features = add_domain_features
        self.log1p_skewed = log1p_skewed
        self.binarize_flags = binarize_flags

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AccidentFeatureTransformer wymaga obiektu pandas.DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AccidentFeatureTransformer wymaga obiektu pandas.DataFrame.")

        out = X.copy()

        # 1. Przyciecie fizycznie niemozliwych odczytow czujnikow do NaN
        if self.clip_physical_bounds:
            for col, (lo, hi) in PHYSICAL_BOUNDS.items():
                if col in out.columns:
                    vals = pd.to_numeric(out[col], errors="coerce")
                    out[col] = vals.where(vals.between(lo, hi), np.nan).astype("float32")

        # 2. Logarytmowanie silnie prawoskosnych zmiennych nieujemnych
        if self.log1p_skewed:
            for col in SKEWED_POSITIVE_COLUMNS:
                if col in out.columns:
                    vals = pd.to_numeric(out[col], errors="coerce")
                    out[col] = np.where(vals.notna() & (vals >= 0), np.log1p(vals.clip(lower=0)), np.nan).astype("float32")

        # 3. Cechy domenowe (roznica temperatur, liczba elementow infrastruktury, godziny szczytu/weekend)
        if self.add_domain_features:
            if "Temperature(F)" in out.columns and "Wind_Chill(F)" in out.columns:
                out["Temp_Chill_Diff"] = (
                    pd.to_numeric(out["Temperature(F)"], errors="coerce")
                    - pd.to_numeric(out["Wind_Chill(F)"], errors="coerce")
                ).astype("float32")

            active_infra = [c for c in BINARY_COLUMNS if c in out.columns and c != "Turning_Loop"]
            if active_infra:
                infra_sum = np.zeros(len(out), dtype=np.float32)
                for col in active_infra:
                    infra_sum += _to_binary_int8(out[col]).to_numpy(dtype=np.float32)
                out["Road_Features_Count"] = infra_sum

            if "Hour_sin" in out.columns and "Hour_cos" in out.columns:
                angles = np.arctan2(out["Hour_sin"].to_numpy(dtype=np.float64), out["Hour_cos"].to_numpy(dtype=np.float64))
                hour_est = np.round((np.mod(angles, 2 * np.pi) / (2 * np.pi)) * 24.0) % 24
                rush = ((hour_est >= 6) & (hour_est <= 9)) | ((hour_est >= 15) & (hour_est <= 18))
                out["Is_Rush_Hour"] = np.where(np.isnan(hour_est), 0, rush.astype("int8")).astype("int8")

            if "Weekday_sin" in out.columns and "Weekday_cos" in out.columns:
                w_angles = np.arctan2(out["Weekday_sin"].to_numpy(dtype=np.float64), out["Weekday_cos"].to_numpy(dtype=np.float64))
                wd_est = np.round((np.mod(w_angles, 2 * np.pi) / (2 * np.pi)) * 7.0) % 7
                weekend = (wd_est == 5) | (wd_est == 6)
                out["Is_Weekend"] = np.where(np.isnan(wd_est), 0, weekend.astype("int8")).astype("int8")

        # 4. Konwersja kolumn binarnych na 0/1 (dla czystych strumieni poza OneHotEncoder)
        if self.binarize_flags:
            for col in BINARY_COLUMNS:
                if col in out.columns:
                    out[col] = _to_binary_int8(out[col])

        return out


class ImbalanceAdjustedClassifier(ClassifierMixin, BaseEstimator):
    """Wrapper klasyfikatora pozwalajacy testowac potegowe wagi klas i undersampling wewnatrz foldow CV."""

    def __init__(
        self,
        estimator=None,
        weight_power: float | None = None,
        undersample_mode: str | None = None,
        random_state: int = 42,
    ):
        self.estimator = estimator
        self.weight_power = weight_power
        self.undersample_mode = undersample_mode
        self.random_state = random_state

    def _undersample(self, X, y):
        y_np = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes_u, counts_u = np.unique(y_np, return_counts=True)
        if len(classes_u) < 2:
            return X, y_np

        if self.undersample_mode == "full":
            cap = int(counts_u.min())
        elif self.undersample_mode == "soft":
            sorted_c = np.sort(counts_u)[::-1]
            cap = int(sorted_c[1] * 2)
        else:
            raise ValueError(f"Nieznany tryb undersamplingu: {self.undersample_mode}")

        chosen = []
        for cls in classes_u:
            idx = np.where(y_np == cls)[0]
            if len(idx) > cap:
                idx = rng.choice(idx, size=cap, replace=False)
            chosen.append(idx)
        sel = np.concatenate(chosen)
        rng.shuffle(sel)
        if sparse.issparse(X) or isinstance(X, np.ndarray):
            return X[sel], y_np[sel]
        return X.iloc[sel], y_np[sel]

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("Parametr estimator nie moze byc None.")
        est = clone(self.estimator)
        X_fit, y_fit = X, np.asarray(y)

        if self.undersample_mode is not None:
            X_fit, y_fit = self._undersample(X_fit, y_fit)

        if self.weight_power is not None:
            classes_u, counts_u = np.unique(y_fit, return_counts=True)
            total = len(y_fit)
            k_cls = len(classes_u)
            weight_map = {
                cls: float((total / (k_cls * cnt)) ** self.weight_power)
                for cls, cnt in zip(classes_u, counts_u)
            }
            sample_w = np.array([weight_map[val] for val in y_fit], dtype=np.float32)
            est.fit(X_fit, y_fit, sample_weight=sample_w)
        else:
            est.fit(X_fit, y_fit)

        self.estimator_ = est
        self.classes_ = est.classes_
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


# Dynamiczne selektory kolumn dla ColumnTransformer
def _select_repo_numeric(X):
    allowed = set(BASE_NUMERIC_COLUMNS + CYCLICAL_TIME_COLUMNS + DOMAIN_NUMERIC_COLUMNS)
    return [c for c in X.columns if c in allowed]


def _select_repo_categorical(X):
    allowed = set(CATEGORICAL_COLUMNS + BINARY_COLUMNS + DOMAIN_BINARY_COLUMNS)
    return [c for c in X.columns if c in allowed]


def _select_clean_continuous(X):
    allowed = set(BASE_NUMERIC_COLUMNS + DOMAIN_NUMERIC_COLUMNS)
    return [c for c in X.columns if c in allowed]


def _select_clean_categorical(X):
    allowed = set(CATEGORICAL_COLUMNS)
    return [c for c in X.columns if c in allowed]


def _select_clean_passthrough(X):
    allowed = set(CYCLICAL_TIME_COLUMNS + BINARY_COLUMNS + DOMAIN_BINARY_COLUMNS)
    return [c for c in X.columns if c in allowed and c != "Turning_Loop"]


def recall_class_4(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, labels=[4], average=None, zero_division=0)[0])


SCORING_METRICS = {
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "mcc": make_scorer(matthews_corrcoef),
    "balanced_accuracy": make_scorer(balanced_accuracy_score),
    "recall_c4": make_scorer(recall_class_4),
}


def build_preprocessor(
    mode: str = "clean",
    clip_physical_bounds: bool = True,
    add_domain_features: bool = False,
    log1p_skewed: bool = False,
    min_frequency: float | None = 0.01,
) -> Pipeline:
    """Tworzy niedopasowany pipeline preprocessingu (tryb repo_baseline lub clean)."""
    if mode == "repo_baseline":
        fe = AccidentFeatureTransformer(
            clip_physical_bounds=clip_physical_bounds,
            add_domain_features=add_domain_features,
            log1p_skewed=log1p_skewed,
            binarize_flags=False,
        )
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
        ])
        ct = ColumnTransformer(
            [
                ("numeric", num_pipe, _select_repo_numeric),
                ("categorical", cat_pipe, _select_repo_categorical),
            ],
            remainder="drop",
            sparse_threshold=1.0,
        )
    elif mode == "clean":
        fe = AccidentFeatureTransformer(
            clip_physical_bounds=clip_physical_bounds,
            add_domain_features=add_domain_features,
            log1p_skewed=log1p_skewed,
            binarize_flags=True,
        )
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
            ("one_hot", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=min_frequency,
                sparse_output=True,
                dtype=np.float32,
            )),
        ])
        pass_pipe = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)
        ct = ColumnTransformer(
            [
                ("numeric", num_pipe, _select_clean_continuous),
                ("categorical", cat_pipe, _select_clean_categorical),
                ("passthrough", pass_pipe, _select_clean_passthrough),
            ],
            remainder="drop",
            sparse_threshold=1.0,
        )
    else:
        raise ValueError(f"Nieznany tryb preprocessingu: {mode}")

    return Pipeline([
        ("fe", fe),
        ("columns", ct),
        ("remove_constant", VarianceThreshold(threshold=0.0)),
    ])


def _build_selector(fs_method: str, fs_param, random_state: int, rf_n_jobs: int):
    if fs_method == "none":
        return "passthrough"
    if fs_method == "ANOVA":
        return SelectPercentile(f_classif, percentile=int(fs_param))
    if fs_method == "RF_importance":
        return SelectFromModel(
            RandomForestClassifier(
                n_estimators=60,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=rf_n_jobs,
            ),
            threshold=fs_param,
        )
    if fs_method == "L1_LinearSVC":
        return SelectFromModel(
            LinearSVC(
                penalty="l1",
                dual=False,
                C=float(fs_param),
                class_weight="balanced",
                max_iter=3000,
                random_state=random_state,
            ),
            threshold="mean",
        )
    raise ValueError(f"Nieznana metoda selekcji: {fs_method}")


def build_experiment_pipeline(exp: dict, random_state: int = 42, rf_n_jobs: int = 1) -> Pipeline:
    prep = build_preprocessor(
        mode=exp["prep_mode"],
        clip_physical_bounds=exp["clip_bounds"],
        add_domain_features=exp["domain_fe"],
        log1p_skewed=exp["log1p_skewed"],
        min_frequency=exp["min_freq"],
    )
    selector = _build_selector(exp["fs_method"], exp["fs_param"], random_state, rf_n_jobs)

    imbalance_mode = exp["imbalance"]
    rf_params = dict(exp["rf_params"])
    rf_params.setdefault("n_estimators", 100)
    rf_params.setdefault("min_samples_leaf", 2)
    rf_params.setdefault("random_state", random_state)
    rf_params.setdefault("n_jobs", rf_n_jobs)

    if imbalance_mode == "balanced":
        model = RandomForestClassifier(class_weight="balanced", **rf_params)
    elif imbalance_mode == "none":
        model = RandomForestClassifier(class_weight=None, **rf_params)
    elif imbalance_mode == "weight_pow_0.5":
        base_rf = RandomForestClassifier(class_weight=None, **rf_params)
        model = ImbalanceAdjustedClassifier(estimator=base_rf, weight_power=0.5, random_state=random_state)
    elif imbalance_mode == "weight_pow_0.75":
        base_rf = RandomForestClassifier(class_weight=None, **rf_params)
        model = ImbalanceAdjustedClassifier(estimator=base_rf, weight_power=0.75, random_state=random_state)
    elif imbalance_mode == "undersample_soft":
        base_rf = RandomForestClassifier(class_weight=None, **rf_params)
        model = ImbalanceAdjustedClassifier(estimator=base_rf, undersample_mode="soft", random_state=random_state)
    elif imbalance_mode == "undersample_full":
        base_rf = RandomForestClassifier(class_weight=None, **rf_params)
        model = ImbalanceAdjustedClassifier(estimator=base_rf, undersample_mode="full", random_state=random_state)
    else:
        raise ValueError(f"Nieznany tryb niezbalansowania: {imbalance_mode}")

    return Pipeline([
        ("preprocessing", prep),
        ("selection", selector),
        ("model", model),
    ])


def generate_experiment_grid(full_grid: bool = False) -> list[dict]:
    """Generuje siatke kontrolowanych eksperymentow (37 w trybie szybkim, 73 w pelnym)."""
    experiments: list[dict] = []

    def add(
        exp_id: str,
        block: str,
        param_name: str,
        param_val,
        *,
        prep_mode: str = "clean",
        clip_bounds: bool = True,
        domain_fe: bool = True,
        log1p_skewed: bool = False,
        min_freq: float | None = 0.01,
        fs_method: str = "none",
        fs_param=None,
        imbalance: str = "balanced",
        rf_params: dict | None = None,
    ):
        experiments.append({
            "exp_id": exp_id,
            "block": block,
            "param_name": param_name,
            "param_val": str(param_val),
            "prep_mode": prep_mode,
            "clip_bounds": clip_bounds,
            "domain_fe": domain_fe,
            "log1p_skewed": log1p_skewed,
            "min_freq": min_freq,
            "fs_method": fs_method,
            "fs_param": fs_param,
            "imbalance": imbalance,
            "rf_params": rf_params or {"n_estimators": 100, "min_samples_leaf": 2},
        })

    # E00: Punkt odniesienia 1:1 z bazowa konfiguracja
    add(
        "E00_baseline", "0_Baseline", "config", "repo_original",
        prep_mode="repo_baseline", clip_bounds=False, domain_fe=False,
        log1p_skewed=False, min_freq=None, fs_method="none",
    )

    # Blok A: Proby poprawy jakosci danych i inzynierii cech (po jednej zmianie)
    add("A01_physical_bounds", "A_Data_FE", "clip_bounds", True,
        prep_mode="repo_baseline", clip_bounds=True, domain_fe=False, min_freq=None)
    add("A02_clean_streams_001", "A_Data_FE", "clean_ohe_min_freq", 0.01,
        prep_mode="clean", clip_bounds=False, domain_fe=False, min_freq=0.01)
    add("A03_clean_streams_0005", "A_Data_FE", "clean_ohe_min_freq", 0.005,
        prep_mode="clean", clip_bounds=False, domain_fe=False, min_freq=0.005)
    add("A04_domain_features", "A_Data_FE", "domain_fe", True,
        prep_mode="repo_baseline", clip_bounds=False, domain_fe=True, min_freq=None)
    add("A05_log1p_skewed", "A_Data_FE", "log1p_skewed", True,
        prep_mode="repo_baseline", clip_bounds=True, domain_fe=False, log1p_skewed=True, min_freq=None)
    add("A06_clean_combined", "A_Data_FE", "config", "bounds+clean001+domainFE",
        prep_mode="clean", clip_bounds=True, domain_fe=True, min_freq=0.01)

    # Blok B: Strojenie 3 sciezek selekcji cech (ANOVA, RF importance, L1 LinearSVC)
    for i, pct in enumerate([20, 35, 50, 75], start=1):
        add(f"B{i:02d}_ANOVA_{pct}", "B_Feature_Selection", "ANOVA_percentile", pct,
            fs_method="ANOVA", fs_param=pct)

    for i, thr in enumerate(["0.5*median", "median", "mean", "1.25*mean"], start=5):
        add(f"B{i:02d}_RF_imp_{thr}", "B_Feature_Selection", "RF_threshold", thr,
            fs_method="RF_importance", fs_param=thr)

    for i, c_val in enumerate([0.01, 0.05, 0.1, 0.5], start=9):
        add(f"B{i:02d}_L1_C_{c_val}", "B_Feature_Selection", "L1_C", c_val,
            fs_method="L1_LinearSVC", fs_param=c_val)

    # Sciezki dla Blokow C i D (1 bazowa w trybie szybkim, wszystkie 3 sciezki FS w trybie pelnym)
    tuning_paths = (
        [("ANOVA", 50, "ANOVA"), ("RF_importance", "median", "RFimp"), ("L1_LinearSVC", 0.1, "L1")]
        if full_grid
        else [("none", None, "All")]
    )

    for fs_method, fs_param, tag in tuning_paths:
        # Blok C: Strojenie hiperparametrow Random Forest (po jednym parametrze)
        for j, depth in enumerate([8, 12, 16, 24, None], start=1):
            add(f"C{j:02d}_{tag}_depth_{depth}", f"C_RF_Tuning_{tag}", "max_depth", depth,
                fs_method=fs_method, fs_param=fs_param,
                rf_params={"n_estimators": 100, "max_depth": depth, "min_samples_leaf": 2})

        for j, leaf in enumerate([1, 5, 10, 25], start=6):
            add(f"C{j:02d}_{tag}_leaf_{leaf}", f"C_RF_Tuning_{tag}", "min_samples_leaf", leaf,
                fs_method=fs_method, fs_param=fs_param,
                rf_params={"n_estimators": 100, "max_depth": 16, "min_samples_leaf": leaf})

        for j, mfeat in enumerate(["log2", 0.3, 0.5], start=10):
            add(f"C{j:02d}_{tag}_mfeat_{mfeat}", f"C_RF_Tuning_{tag}", "max_features", mfeat,
                fs_method=fs_method, fs_param=fs_param,
                rf_params={"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5, "max_features": mfeat})

        # Blok D: Strategie radzenia sobie z niezbalansowaniem klas
        imbalance_specs = [
            ("none", "brak_wag"),
            ("weight_pow_0.5", "wagi_pow_0.5"),
            ("weight_pow_0.75", "wagi_pow_0.75"),
            ("balanced", "wagi_balanced_1.0"),
            ("undersample_soft", "undersample_soft"),
            ("undersample_full", "undersample_full"),
        ]
        for j, (imb_key, imb_label) in enumerate(imbalance_specs, start=1):
            add(f"D{j:02d}_{tag}_{imb_key}", f"D_Imbalance_{tag}", "imbalance", imb_label,
                fs_method=fs_method, fs_param=fs_param, imbalance=imb_key,
                rf_params={"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5})

    return experiments


def run_experiments(
    X_cv: pd.DataFrame,
    y_cv: pd.Series,
    cv_splits: list,
    experiments: list[dict],
    checkpoint_path: str = "experiments_results.csv",
    random_state: int = 42,
    rf_n_jobs: int = 1,
) -> pd.DataFrame:
    """Uruchamia eksperymenty w CV z zapisem kazdego przebiegu (checkpoint CSV)."""
    if os.path.exists(checkpoint_path):
        done_df = pd.read_csv(checkpoint_path)
        done_ids = set(done_df["exp_id"].tolist())
        print(f"Wznawianie z checkpointu ({checkpoint_path}): gotowe {len(done_ids)}/{len(experiments)}.")
    else:
        done_ids = set()

    for idx, exp in enumerate(experiments, start=1):
        if exp["exp_id"] in done_ids:
            continue

        pipe = build_experiment_pipeline(exp, random_state=random_state, rf_n_jobs=rf_n_jobs)
        t0 = time.perf_counter()
        cv_out = cross_validate(
            pipe,
            X_cv,
            y_cv,
            cv=cv_splits,
            scoring=SCORING_METRICS,
            n_jobs=1,
            return_estimator=True,
            error_score="raise",
        )
        elapsed = time.perf_counter() - t0

        feat_counts = []
        for est in cv_out["estimator"]:
            sel = est.named_steps["selection"]
            if isinstance(sel, str):
                n_f = len(est.named_steps["preprocessing"].named_steps["remove_constant"].get_support().nonzero()[0])
            else:
                n_f = int(sel.get_support().sum())
            feat_counts.append(n_f)

        row = {
            "exp_id": exp["exp_id"],
            "block": exp["block"],
            "fs_method": exp["fs_method"],
            "imbalance": exp["imbalance"],
            "param_name": exp["param_name"],
            "param_val": exp["param_val"],
            "features_mean": round(float(np.mean(feat_counts)), 1),
            "f1_macro_mean": float(cv_out["test_f1_macro"].mean()),
            "f1_macro_std": float(cv_out["test_f1_macro"].std(ddof=1)),
            "mcc_mean": float(cv_out["test_mcc"].mean()),
            "bal_acc_mean": float(cv_out["test_balanced_accuracy"].mean()),
            "recall_c4_mean": float(cv_out["test_recall_c4"].mean()),
            "fit_time_s": round(elapsed, 2),
        }

        write_header = not os.path.exists(checkpoint_path)
        pd.DataFrame([row]).to_csv(checkpoint_path, mode="a", header=write_header, index=False)
        done_ids.add(exp["exp_id"])

        print(
            f"[{idx:03d}/{len(experiments)}] {row['exp_id']:<28} "
            f"| F1={row['f1_macro_mean']:.4f} | MCC={row['mcc_mean']:.4f} "
            f"| BalAcc={row['bal_acc_mean']:.4f} | R4={row['recall_c4_mean']:.4f} "
            f"| feat={row['features_mean']:.0f} ({elapsed:.1f}s)",
            flush=True,
        )

    return pd.read_csv(checkpoint_path)


def compute_deltas(results_df: pd.DataFrame) -> pd.DataFrame:
    """Oblicza przyrosty delta dla wszystkich metryk wzgledem punktu odniesienia E00_baseline."""
    df_out = results_df.copy()
    base_rows = df_out[df_out["exp_id"] == "E00_baseline"]
    if base_rows.empty:
        base_row = df_out.iloc[0]
    else:
        base_row = base_rows.iloc[0]

    for col, short in [
        ("f1_macro_mean", "f1_macro"),
        ("mcc_mean", "mcc"),
        ("bal_acc_mean", "bal_acc"),
        ("recall_c4_mean", "recall_c4"),
    ]:
        df_out[f"delta_{short}_vs_E00"] = (df_out[col] - float(base_row[col])).round(4)
    return df_out


def _optimize_class_multipliers(proba: np.ndarray, y_true: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Proste strojenie mnoznikow prawdopodobienstw (coordinate search) pod F1-macro."""
    multipliers = np.ones(len(classes), dtype=np.float64)
    grid = np.linspace(0.4, 2.5, 15)

    def score_mult(m):
        preds = classes[(proba * m).argmax(axis=1)]
        return f1_score(y_true, preds, average="macro", zero_division=0)

    best_score = score_mult(multipliers)
    for _ in range(2):
        for c_idx in range(len(classes)):
            orig = multipliers[c_idx]
            best_c = orig
            for cand in grid:
                multipliers[c_idx] = cand
                sc = score_mult(multipliers)
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_c = cand
            multipliers[c_idx] = best_c
    return multipliers


def evaluate_oof_threshold_tuning(
    pipeline_template: Pipeline,
    X_cv: pd.DataFrame,
    y_cv: pd.Series,
    cv_splits: list,
) -> tuple[dict, np.ndarray]:
    """Bezwyciekowa ocena strojenia progow (mnoznikow prawdopodobienstw) metoda out-of-fold."""
    y_np = np.asarray(y_cv)
    classes = np.sort(np.unique(y_np))
    oof_proba = np.zeros((len(y_np), len(classes)), dtype=np.float32)

    for tr_idx, va_idx in cv_splits:
        model = clone(pipeline_template)
        model.fit(X_cv.iloc[tr_idx], y_cv.iloc[tr_idx])
        fold_proba = model.predict_proba(X_cv.iloc[va_idx])
        fold_classes = model.named_steps["model"].classes_
        for col_i, cls in enumerate(fold_classes):
            target_i = int(np.where(classes == cls)[0][0])
            oof_proba[va_idx, target_i] = fold_proba[:, col_i]

    # Uczciwa walidacja zagniezdzona: mnozniki dobrane na 4 foldach, testowane na 5. foldzie
    tuned_preds = np.empty_like(y_np)
    for tr_idx, va_idx in cv_splits:
        mult_fold = _optimize_class_multipliers(oof_proba[tr_idx], y_np[tr_idx], classes)
        tuned_preds[va_idx] = classes[(oof_proba[va_idx] * mult_fold).argmax(axis=1)]

    default_preds = classes[oof_proba.argmax(axis=1)]
    final_multipliers = _optimize_class_multipliers(oof_proba, y_np, classes)

    summary = {
        "default_f1_macro": float(f1_score(y_np, default_preds, average="macro", zero_division=0)),
        "tuned_f1_macro": float(f1_score(y_np, tuned_preds, average="macro", zero_division=0)),
        "delta_f1_macro": float(
            f1_score(y_np, tuned_preds, average="macro", zero_division=0)
            - f1_score(y_np, default_preds, average="macro", zero_division=0)
        ),
        "default_mcc": float(matthews_corrcoef(y_np, default_preds)),
        "tuned_mcc": float(matthews_corrcoef(y_np, tuned_preds)),
        "default_bal_acc": float(balanced_accuracy_score(y_np, default_preds)),
        "tuned_bal_acc": float(balanced_accuracy_score(y_np, tuned_preds)),
        "default_recall_c4": recall_class_4(y_np, default_preds),
        "tuned_recall_c4": recall_class_4(y_np, tuned_preds),
        "multipliers": {int(c): round(float(m), 3) for c, m in zip(classes, final_multipliers)},
    }
    return summary, final_multipliers