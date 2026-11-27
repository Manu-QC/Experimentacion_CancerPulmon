"""Utilidades de modelado de supervivencia para la cohorte C34 (RHC-SP).

Todo lo que aprende de los datos (medianas, codificación, baseline hazard, censura G(t))
se ajusta SOLO con el conjunto de entrenamiento y se aplica a validación/test.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy.stats import logistic, norm
from sklearn.metrics import roc_auc_score

SEMILLA = 42
DIAS_ANIO = 365.25

# ----------------------------------------------------------------------------
# Preparación de variables
# ----------------------------------------------------------------------------
HISTO = {
    "Adenocarcinoma": {"8140", "8250", "8255", "8260", "8480", "8481", "8550", "8230", "8310", "8490", "8211"},
    "Escamoso": {"8070", "8071", "8072", "8073", "8052", "8083", "8074"},
    "SCLC": {"8041", "8042", "8043", "8044", "8045"},
    "NSCLC_otros": {"8010", "8012", "8013", "8020", "8021", "8022", "8031", "8032", "8033", "8046", "8560", "8570"},
    "Neuroendocrino_carcinoide": {"8240", "8246", "8249"},
}


def clasificar_histologia(morfo) -> str:
    m = str(morfo).strip()[:4]
    for nombre, codigos in HISTO.items():
        if m in codigos:
            return nombre
    if m.startswith("9"):
        return "Hematologico_9xxx"
    return "Sin_especificar"


def grupo_tnm(valor) -> str:
    """'2A'->'2', 'X'->'X', nulo->'X'."""
    s = str(valor).strip().upper()
    if s in {"", "NAN", "NONE"}:
        return "X"
    m = re.match(r"^(\d|X|Y)", s)
    return m.group(1) if m else "X"


def preparar_cohorte(df: pd.DataFrame, origen: str = "consulta") -> pd.DataFrame:
    """Añade tiempo/evento. origen='consulta' (t0 = DTCONSULT, predictores conocidos en ese momento)
    u origen='diagnostico' (t0 = DTDIAG; análisis de sensibilidad)."""
    d = df.copy()
    if origen == "consulta":
        dias = (d["DTULTINFO"] - d["DTCONSULT"]).dt.days
    elif origen == "diagnostico":
        dias = (d["DTULTINFO"] - d["DTDIAG"]).dt.days
    else:
        raise ValueError(origen)
    d["tiempo_dias"] = np.maximum(dias.astype(float), 0.5)
    ult = pd.to_numeric(d["ULTINFO"], errors="coerce")
    d["evento_cancer"] = (ult == 3).astype("int8")
    d["evento_otra_causa"] = (ult == 4).astype("int8")
    d["evento_cualquiera"] = ult.isin([3, 4]).astype("int8")
    d["HISTOLOGIA"] = d["MORFO"].map(clasificar_histologia)
    for c in ["T", "N", "M"]:
        d[f"{c}_G"] = d[c].map(grupo_tnm)
    d["ECG"] = d["ECGRUP"].astype(str).str.strip().replace({"": "X", "nan": "X"})
    return d


# Conjuntos de variables (todas conocidas en la primera consulta; ver README: ausencia de fuga)
R0_NUM = ["IDADE"]
R0_CAT = ["SEXO", "ESCOLARI", "ECG"]
R1_NUM = R0_NUM + ["dias_consulta_dx"]
R1_CAT = R0_CAT + ["T_G", "N_G", "M_G", "TOPO", "BASEDIAG", "HISTOLOGIA", "DIAGPREV", "CATEATEND"]
R2_NUM = R1_NUM
R2_CAT = R1_CAT + ["INSTITU", "CLINICA"]
# Sensibilidad (NO usar como modelo final): variables post-basales -> sesgo de tiempo inmortal
POST_NUM = ["CIRURGIA", "QUIMIO", "RADIO", "IMUNO", "flag_sin_fecha_tratamiento", "DIAGTRAT"]

CONJUNTOS = {
    "R0 · edad+sexo+escolaridad+estadio": (R0_NUM, R0_CAT),
    "R1 · + TNM, histología, topografía, base dx": (R1_NUM, R1_CAT),
    "R2 · + hospital y clínica": (R2_NUM, R2_CAT),
}


class Codificador:
    """Imputación por mediana + one-hot con categorías raras agrupadas. Ajusta solo en train."""

    def __init__(self, num, cat, min_frac=0.003):
        self.num, self.cat, self.min_frac = num, cat, min_frac

    def fit(self, d: pd.DataFrame):
        self.medianas = d[self.num].median()
        self.niveles = {}
        for c in self.cat:
            s = d[c].astype(str).fillna("NA")
            frec = s.value_counts(normalize=True)
            self.niveles[c] = sorted(frec[frec >= self.min_frac].index)
        cols = list(self.num) + [f"{c}__{v}" for c in self.cat for v in self.niveles[c] + ["OTRO"]]
        self.columnas = [re.sub(r"[^A-Za-z0-9_]+", "_", x) for x in cols]
        return self

    def transform(self, d: pd.DataFrame) -> pd.DataFrame:
        partes = [d[self.num].astype(float).fillna(self.medianas)]
        for c in self.cat:
            s = d[c].astype(str).where(d[c].astype(str).isin(self.niveles[c]), "OTRO")
            for v in self.niveles[c] + ["OTRO"]:
                partes.append((s == v).astype("float32").rename(f"{c}__{v}"))
        X = pd.concat(partes, axis=1)
        X.columns = self.columnas
        return X.astype("float32")


# ----------------------------------------------------------------------------
# Modelos
# ----------------------------------------------------------------------------
def _dm_aft(X, t, e):
    d = xgb.DMatrix(X)
    d.set_float_info("label_lower_bound", t)
    d.set_float_info("label_upper_bound", np.where(e == 1, t, np.inf))
    return d


def entrenar_aft(Xtr, ttr, etr, Xva, tva, eva, params=None, rondas=600):
    p = {"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal",
         "aft_loss_distribution_scale": 1.2, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 20,
         "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "seed": SEMILLA, "nthread": 4}
    p.update(params or {})
    bst = xgb.train(p, _dm_aft(Xtr, ttr, etr), rondas, evals=[(_dm_aft(Xva, tva, eva), "val")],
                    early_stopping_rounds=30, verbose_eval=False)
    bst.aft_dist = p["aft_loss_distribution"]
    bst.aft_scale = p["aft_loss_distribution_scale"]
    return bst


def entrenar_xgb_cox(Xtr, ttr, etr, Xva, tva, eva, params=None, rondas=600):
    p = {"objective": "survival:cox", "eval_metric": "cox-nloglik", "learning_rate": 0.05, "max_depth": 3,
         "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
         "seed": SEMILLA, "nthread": 4}
    p.update(params or {})
    dtr = xgb.DMatrix(Xtr, label=np.where(etr == 1, ttr, -ttr))
    dva = xgb.DMatrix(Xva, label=np.where(eva == 1, tva, -tva))
    bst = xgb.train(p, dtr, rondas, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
    # Baseline hazard de Breslow con el train (necesario para probabilidades)
    hr = bst.predict(xgb.DMatrix(Xtr))
    bst.breslow = breslow(ttr, etr, hr)
    return bst


def breslow(t, e, hr):
    orden = np.argsort(t)
    t, e, hr = t[orden], e[orden], hr[orden]
    riesgo = np.cumsum(hr[::-1])[::-1]
    tiempos = np.unique(t[e == 1])
    h = []
    for u in tiempos:
        m = (t == u) & (e == 1)
        h.append(m.sum() / riesgo[np.searchsorted(t, u)])
    return tiempos, np.cumsum(h)


def riesgo_aft(bst, X, horizonte):
    """P(evento <= horizonte) con la distribución correcta del AFT."""
    mu = np.log(np.maximum(bst.predict(xgb.DMatrix(X)), 1e-3))
    z = (np.log(horizonte) - mu) / bst.aft_scale
    return norm.cdf(z) if bst.aft_dist == "normal" else logistic.cdf(z)


def riesgo_xgb_cox(bst, X, horizonte):
    tiempos, H = bst.breslow
    i = np.searchsorted(tiempos, horizonte, side="right") - 1
    H0 = H[i] if i >= 0 else 0.0
    hr = bst.predict(xgb.DMatrix(X))
    return 1 - np.exp(-H0 * hr)


def ajustar_cox(Xtr, ttr, etr, penalizer=0.05):
    d = Xtr.copy()
    # quitar columnas constantes
    d = d.loc[:, d.std() > 0]
    d["T"], d["E"] = ttr / DIAS_ANIO, etr
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(d, "T", "E")
    cph.cols_ = [c for c in d.columns if c not in ("T", "E")]
    return cph


def riesgo_cox(cph, X, horizonte):
    S = cph.predict_survival_function(X[cph.cols_], times=[horizonte / DIAS_ANIO])
    return 1 - S.to_numpy().ravel()


def score_cox(cph, X):
    """Mayor = mayor riesgo."""
    return cph.predict_log_partial_hazard(X[cph.cols_]).to_numpy().ravel()


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def c_index_riesgo(t, e, riesgo):
    return concordance_index(t, -np.asarray(riesgo), e)


def bootstrap_c(t, e, scores: dict, B=500, seed=SEMILLA):
    """Bootstrap pareado: mismos índices para todos los modelos. scores = {nombre: riesgo}."""
    rng = np.random.default_rng(seed)
    n = len(t)
    res = {k: [] for k in scores}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k, s in scores.items():
            res[k].append(c_index_riesgo(t[i], e[i], s[i]))
    return {k: np.array(v) for k, v in res.items()}


class CensuraIPCW:
    """G(t) = P(no censurado hasta t), KM sobre la censura real (vivos, ULTINFO 1/2).
    La muerte por otra causa NO es censura: es evento competidor conocido."""

    def __init__(self, t, censurado):
        self.km = KaplanMeierFitter().fit(t, censurado)

    def G(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return np.clip(np.atleast_1d(np.asarray(self.km.predict(x))), 0.02, 1)


def metricas_horizonte(t, e_cancer, censurado, riesgo, horizonte, ipcw: CensuraIPCW):
    """AUC(t) acumulado/dinámico y Brier con IPCW, con competencia.
    caso: muerte por cáncer <= h; control: T > h o muerte por otra causa <= h; descartado: censurado < h."""
    caso = (t <= horizonte) & (e_cancer == 1)
    ctrl_sup = t > horizonte
    ctrl_otra = (t <= horizonte) & (e_cancer == 0) & (censurado == 0)
    usable = caso | ctrl_sup | ctrl_otra
    y = caso[usable].astype(int)
    p = riesgo[usable]
    tt = t[usable]
    w = np.where(caso[usable] | ctrl_otra[usable], 1 / ipcw.G(tt), 1 / ipcw.G([horizonte])[0])
    auc = roc_auc_score(y, p, sample_weight=w)
    brier = np.average((y - p) ** 2, weights=w)
    return {"AUC(t)": auc, "Brier": brier, "n": int(usable.sum())}


def brier_nulo(t, e_cancer, censurado, horizonte, ipcw):
    """Brier del modelo sin covariables (1 - KM cause-specific) para calcular Brier escalado."""
    p0 = 1 - KaplanMeierFitter().fit(t, e_cancer).predict(horizonte)
    return metricas_horizonte(t, e_cancer, censurado, np.full(len(t), p0), horizonte, ipcw)["Brier"]
