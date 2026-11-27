"""Genera notebooks/04_modelado_supervivencia.ipynb (ejecutar: python src/construir_nb04.py)."""
import nbformat as nbf

C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip()))

md("""
# 04 · Modelado de supervivencia (T4: óbito por cáncer, cause-specific)

Reemplaza a `03_extra_modelado` como pipeline principal. Correcciones frente a 03:

| Problema en 03 | Aquí |
|---|---|
| Cox "basal" ajustado con **toda** la cohorte y evaluado en test (fuga) | Todo se ajusta solo en train |
| Origen del tiempo `DTCONSULT` en 03 y `DTDIAG` en 02 | Un origen explícito (`DTCONSULT`; `DTDIAG` como sensibilidad) |
| Cox/KM con evento = muerte por *cualquier* causa | Evento principal = óbito por cáncer; otra causa = competidor |
| R1/R2 incluían `DIAGTRAT`, cirugía, quimio, radio (post-basales: **sesgo de tiempo inmortal**) | Solo predictores conocidos en la primera consulta; las post-basales solo como análisis de sensibilidad |
| Optuna con 15 ensayos; pesos del ensemble fijos (0.55/0.30/0.15) "optimizados" | 30 ensayos; pesos buscados en validación |
| Probabilidades AFT siempre con la CDF normal aunque Optuna eligiera `logistic` | CDF según la distribución usada |
| Brier/AUC(t) excluía muertes por otra causa y no ponderaba la calibración | IPCW con competencia, Brier escalado vs. modelo nulo, calibración con Aalen-Johansen |
| Bootstrap 120, sin comparar modelos | Bootstrap pareado 500 con diferencias de C-index |
| Sin validación cruzada ni temporal (el texto la anunciaba) | CV 5 pliegues y validación temporal |
| Celdas que fallaban (`re` sin importar, f-string con comillas anidadas) | Código ejecutado de punta a punta |
""")

code("""
import sys, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.ticker as mt, seaborn as sns
import xgboost as xgb, optuna, shap
from IPython.display import display
from sklearn.model_selection import train_test_split, StratifiedKFold
from lifelines import AalenJohansenFitter

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ / "src"))
import cp_survival as cs

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
sns.set_theme(style="whitegrid")
DIR_DATA, DIR_OUT = RAIZ / "data", RAIZ / "outputs"; DIR_OUT.mkdir(exist_ok=True)
raw = pd.read_parquet(DIR_DATA / "cohorte_c34_limpia.parquet")
df = cs.preparar_cohorte(raw, origen="consulta")
print(f"{len(df):,} pacientes | óbito cáncer {df.evento_cancer.mean():.1%} | otra causa {df.evento_otra_causa.mean():.1%} | "
      f"censurados {(1-df.evento_cualquiera.mean()):.1%}")
print("Seguimiento mediano (días):", df.tiempo_dias.median())
display(df.groupby("HISTOLOGIA").agg(n=("tiempo_dias","size"), pct_obito_cancer=("evento_cancer", lambda s: round(100*s.mean(),1))))
""")

md("""
## 1. Partición 60/20/20 y control de fuga

Estratificada por (evento × estadio). Todo lo que se aprende (medianas, one-hot, hazard basal, G(t) de censura) usa solo train.
`CIRURGIA`, `QUIMIO`, `RADIO`, `IMUNO`, `DIAGTRAT`, `flag_sin_fecha_tratamiento` se **excluyen**: ocurren *después* de la consulta y exigen haber sobrevivido hasta recibirlas.
Las columnas `*ANT` (tratamiento previo) son constantes (0) en esta cohorte y no aportan; `PT/PN/PM/EC patológicos` dependen de la cirugía y tampoco se usan.
""")
code("""
estrato = df.evento_cancer.astype(str) + "_" + df.ECG
idx = np.arange(len(df))
i_tv, i_te = train_test_split(idx, test_size=0.20, random_state=cs.SEMILLA, stratify=estrato)
i_tr, i_va = train_test_split(i_tv, test_size=0.25, random_state=cs.SEMILLA, stratify=estrato.iloc[i_tv])
print(len(i_tr), len(i_va), len(i_te))
T = df.tiempo_dias.to_numpy(); E = df.evento_cancer.to_numpy(); EOT = df.evento_otra_causa.to_numpy()
CENS = 1 - df.evento_cualquiera.to_numpy()

def matrices(nombre, d=df):
    num, cat = cs.CONJUNTOS[nombre]
    enc = cs.Codificador(num, cat).fit(d.iloc[i_tr])
    return enc, enc.transform(d.iloc[i_tr]), enc.transform(d.iloc[i_va]), enc.transform(d.iloc[i_te])
""")

md("## 2. Ablación R0 → R1 → R2 (XGBoost-AFT y Cox ridge)\nC-index en validación y test (mayor = mejor).")
code("""
filas = []
for nombre in cs.CONJUNTOS:
    enc, Xtr, Xva, Xte = matrices(nombre)
    aft = cs.entrenar_aft(Xtr, T[i_tr], E[i_tr], Xva, T[i_va], E[i_va])
    cox = cs.ajustar_cox(Xtr, T[i_tr], E[i_tr])
    for m, f_va, f_te in [("XGB-AFT", -aft.predict(xgb.DMatrix(Xva)), -aft.predict(xgb.DMatrix(Xte))),
                          ("Cox ridge", cs.score_cox(cox, Xva), cs.score_cox(cox, Xte))]:
        filas.append({"conjunto": nombre, "modelo": m, "n_vars": Xtr.shape[1],
                      "C val": round(cs.c_index_riesgo(T[i_va], E[i_va], f_va), 4),
                      "C test": round(cs.c_index_riesgo(T[i_te], E[i_te], f_te), 4)})
ablacion = pd.DataFrame(filas); display(ablacion)
ablacion.to_csv(DIR_DATA / "c34_ablacion_supervivencia.csv", index=False)
""")

md("""
## 3. Sensibilidad: por qué NO usar variables post-basales
Se añaden tratamiento y `DIAGTRAT` a R2. Si el C-index sube mucho, parte del aumento es sesgo de tiempo inmortal, no capacidad predictiva al llegar el paciente.
""")
code("""
dpost = df.copy()
dpost["flag_sin_fecha_tratamiento"] = dpost["flag_sin_fecha_tratamiento"].astype(float)
cs.CONJUNTOS["R2+post · + tratamiento y DIAGTRAT (sesgo de tiempo inmortal)"] = (cs.R2_NUM + cs.POST_NUM, cs.R2_CAT)
enc, Xtr, Xva, Xte = matrices("R2+post · + tratamiento y DIAGTRAT (sesgo de tiempo inmortal)", dpost)
aft_post = cs.entrenar_aft(Xtr, T[i_tr], E[i_tr], Xva, T[i_va], E[i_va])
c_post = cs.c_index_riesgo(T[i_te], E[i_te], -aft_post.predict(xgb.DMatrix(Xte)))
c_r2 = ablacion[(ablacion.conjunto.str.startswith("R2 ")) & (ablacion.modelo=="XGB-AFT")]["C test"].iloc[0]
print(f"XGB-AFT test: R2 = {c_r2:.4f} | R2 + post-basales = {c_post:.4f} (Δ = {c_post-c_r2:+.4f})")
del cs.CONJUNTOS["R2+post · + tratamiento y DIAGTRAT (sesgo de tiempo inmortal)"]
""")

md("## 4. Optimización de hiperparámetros (Optuna, 30 ensayos, solo validación)")
code("""
NOM = [k for k in cs.CONJUNTOS if k.startswith("R2 ")][0]
enc, Xtr, Xva, Xte = matrices(NOM)

def objetivo(trial):
    p = {"aft_loss_distribution": trial.suggest_categorical("aft_loss_distribution", ["normal", "logistic"]),
         "aft_loss_distribution_scale": trial.suggest_float("aft_loss_distribution_scale", 0.7, 2.0),
         "max_depth": trial.suggest_int("max_depth", 2, 7),
         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
         "min_child_weight": trial.suggest_int("min_child_weight", 5, 60),
         "subsample": trial.suggest_float("subsample", 0.6, 0.95),
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
         "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    b = cs.entrenar_aft(Xtr, T[i_tr], E[i_tr], Xva, T[i_va], E[i_va], p, rondas=500)
    return cs.c_index_riesgo(T[i_va], E[i_va], -b.predict(xgb.DMatrix(Xva)))

t0 = time.time()
estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cs.SEMILLA))
estudio.optimize(objetivo, n_trials=30)
MEJOR = estudio.best_params
print(f"{time.time()-t0:.0f}s | mejor C val = {estudio.best_value:.4f}\\n{MEJOR}")
""")

md("""
## 5. Modelos finales y ensemble
Pesos del ensemble (AFT, XGB-Cox, Cox ridge) por rejilla en **validación**; el test se mira una sola vez.
""")
code("""
from scipy.stats import rankdata
aft = cs.entrenar_aft(Xtr, T[i_tr], E[i_tr], Xva, T[i_va], E[i_va], MEJOR)
xcox = cs.entrenar_xgb_cox(Xtr, T[i_tr], E[i_tr], Xva, T[i_va], E[i_va])
cox = cs.ajustar_cox(Xtr, T[i_tr], E[i_tr])
# Cox basal (edad+sexo+estadio), solo train
enc0, X0tr, X0va, X0te = matrices([k for k in cs.CONJUNTOS if k.startswith("R0")][0])
cox0 = cs.ajustar_cox(X0tr, T[i_tr], E[i_tr])

def riesgos(Xa, X0a):
    return {"Cox basal (R0)": cs.score_cox(cox0, X0a),
            "Cox ridge (R2)": cs.score_cox(cox, Xa),
            "XGB-Cox (R2)": xcox.predict(xgb.DMatrix(Xa), output_margin=True),
            "XGB-AFT optimizado (R2)": -aft.predict(xgb.DMatrix(Xa))}
r = lambda v: rankdata(v) / len(v)
R_va, R_te = riesgos(Xva, X0va), riesgos(Xte, X0te)
mejor, W = -1, None
for a in np.arange(0, 1.01, 0.1):
    for b in np.arange(0, 1.01 - a, 0.1):
        w = (a, b, 1 - a - b)
        s = w[0]*r(R_va["XGB-AFT optimizado (R2)"]) + w[1]*r(R_va["XGB-Cox (R2)"]) + w[2]*r(R_va["Cox ridge (R2)"])
        c = cs.c_index_riesgo(T[i_va], E[i_va], s)
        if c > mejor: mejor, W = c, w
print("Pesos (AFT, XGB-Cox, Cox):", tuple(round(x, 1) for x in W), "| C val ensemble:", round(mejor, 4))
ens = lambda R: W[0]*r(R["XGB-AFT optimizado (R2)"]) + W[1]*r(R["XGB-Cox (R2)"]) + W[2]*r(R["Cox ridge (R2)"])
R_va["Ensemble"], R_te["Ensemble"] = ens(R_va), ens(R_te)

boot = cs.bootstrap_c(T[i_te], E[i_te], R_te, B=500)
ref = boot["Cox basal (R0)"]
tabla = pd.DataFrame([{"modelo": k, "C test": round(cs.c_index_riesgo(T[i_te], E[i_te], R_te[k]), 4),
                       "IC95%": f"[{np.percentile(v,2.5):.4f}, {np.percentile(v,97.5):.4f}]",
                       "Δ vs Cox basal": f"{np.mean(v-ref):+.4f} [{np.percentile(v-ref,2.5):+.4f}, {np.percentile(v-ref,97.5):+.4f}]"}
                      for k, v in boot.items()])
display(tabla); tabla.to_csv(DIR_DATA / "c34_comparacion_modelos_supervivencia.csv", index=False)
""")

md("""
## 6. Discriminación y error a 1, 3 y 5 años (IPCW con riesgos competitivos)
Caso: óbito por cáncer ≤ h. Control: vivo a h u óbito por otra causa ≤ h. Se descartan los censurados antes de h; G(t) se estima de la censura real (no de las muertes por otra causa).
Brier escalado = 1 − Brier/Brier(modelo nulo); 0 = no mejora al promedio poblacional.
""")
code("""
ipcw = cs.CensuraIPCW(T[i_te], CENS[i_te])
def prob(h, Xa, X0a):
    return {"Cox basal (R0)": cs.riesgo_cox(cox0, X0a, h), "Cox ridge (R2)": cs.riesgo_cox(cox, Xa, h),
            "XGB-Cox (R2)": cs.riesgo_xgb_cox(xcox, Xa, h), "XGB-AFT optimizado (R2)": cs.riesgo_aft(aft, Xa, h)}
filas, P = [], {}
for anios in [1, 3, 5]:
    h = anios * cs.DIAS_ANIO
    p = prob(h, Xte, X0te)
    p["Ensemble"] = W[0]*p["XGB-AFT optimizado (R2)"] + W[1]*p["XGB-Cox (R2)"] + W[2]*p["Cox ridge (R2)"]
    P[anios] = p
    b0 = cs.brier_nulo(T[i_te], E[i_te], CENS[i_te], h, ipcw)
    for k, v in p.items():
        m = cs.metricas_horizonte(T[i_te], E[i_te], CENS[i_te], v, h, ipcw)
        filas.append({"horizonte": f"{anios} a", "modelo": k, "AUC(t)": round(m["AUC(t)"], 4),
                      "Brier": round(m["Brier"], 4), "Brier escalado": round(1 - m["Brier"]/b0, 4), "n evaluable": m["n"]})
td = pd.DataFrame(filas); display(td.pivot(index="modelo", columns="horizonte", values=["AUC(t)", "Brier escalado"]))
td.to_csv(DIR_DATA / "c34_calibracion_tdauc.csv", index=False)
""")

md("## 7. Calibración por deciles de riesgo (Aalen-Johansen como observado)\nEl observado usa incidencia acumulada con competencia (no 1−KM, que sobrestima).")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, anios in zip(axes, [1, 3, 5]):
    h = anios * cs.DIAS_ANIO
    for k in ["Cox ridge (R2)", "XGB-AFT optimizado (R2)", "Ensemble"]:
        p = P[anios][k]
        dec = pd.qcut(p, 10, labels=False, duplicates="drop")
        pts = []
        for g in np.unique(dec):
            m = dec == g
            evt = np.where(E[i_te][m] == 1, 1, np.where(EOT[i_te][m] == 1, 2, 0))
            aj = AalenJohansenFitter(calculate_variance=False, seed=cs.SEMILLA).fit(T[i_te][m] / cs.DIAS_ANIO, evt, event_of_interest=1)
            cif = aj.cumulative_density_.iloc[:, 0]
            pts.append((p[m].mean(), float(cif[cif.index <= anios].iloc[-1])))
        pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], "o-", label=k)
    ax.plot([0, 1], [0, 1], "k--"); ax.set_title(f"{anios} año(s)"); ax.set_xlabel("Riesgo predicho"); ax.set_ylabel("Incidencia acumulada observada (AJ)")
axes[0].legend(fontsize=8); plt.suptitle("Calibración de óbito por cáncer (test)", fontweight="bold")
plt.tight_layout(); plt.savefig(DIR_OUT / "fig_calibracion_supervivencia.png", dpi=130); plt.show()
""")

md("## 8. Validación cruzada 5 pliegues (train+val) y validación temporal\nCV: hiperparámetros fijos (los de Optuna), C-index por pliegue. Temporal: entrenar con diagnósticos ≤ 2016, evaluar en ≥ 2017.")
code("""
skf = StratifiedKFold(5, shuffle=True, random_state=cs.SEMILLA)
cv = []
for f, (a, b) in enumerate(skf.split(i_tv, estrato.iloc[i_tv])):
    a, b = i_tv[a], i_tv[b]
    a1, a2 = train_test_split(a, test_size=0.15, random_state=cs.SEMILLA)  # val interna solo para early stopping
    enc_f = cs.Codificador(*cs.CONJUNTOS[NOM]).fit(df.iloc[a1])
    X1, X2, Xb = (enc_f.transform(df.iloc[k]) for k in (a1, a2, b))
    bst = cs.entrenar_aft(X1, T[a1], E[a1], X2, T[a2], E[a2], MEJOR)
    cx = cs.ajustar_cox(X1, T[a1], E[a1])
    cv.append({"pliegue": f, "XGB-AFT": cs.c_index_riesgo(T[b], E[b], -bst.predict(xgb.DMatrix(Xb))),
               "Cox ridge": cs.c_index_riesgo(T[b], E[b], cs.score_cox(cx, Xb))})
cv = pd.DataFrame(cv); display(cv.round(4)); print(cv[["XGB-AFT", "Cox ridge"]].agg(["mean", "std"]).round(4))

pre = df.anio_dx <= 2016
a_all, b_all = np.where(pre)[0], np.where(~pre)[0]
a1, a2 = train_test_split(a_all, test_size=0.15, random_state=cs.SEMILLA)
enc_t = cs.Codificador(*cs.CONJUNTOS[NOM]).fit(df.iloc[a1]); X1, X2, Xb = (enc_t.transform(df.iloc[k]) for k in (a1, a2, b_all))
bt = cs.entrenar_aft(X1, T[a1], E[a1], X2, T[a2], E[a2], MEJOR); ct = cs.ajustar_cox(X1, T[a1], E[a1])
print(f"Temporal (train {len(a_all):,} / test {len(b_all):,}): XGB-AFT C = {cs.c_index_riesgo(T[b_all], E[b_all], -bt.predict(xgb.DMatrix(Xb))):.4f} | "
      f"Cox C = {cs.c_index_riesgo(T[b_all], E[b_all], cs.score_cox(ct, Xb)):.4f}")
""")

md("## 9. Explicabilidad (SHAP) del XGB-AFT\nSHAP sobre 3,000 pacientes de test. Signo positivo = mayor tiempo de supervivencia.")
code("""
muestra = Xte.sample(3000, random_state=cs.SEMILLA)
sv = shap.TreeExplainer(aft).shap_values(muestra)
imp = pd.DataFrame({"variable": muestra.columns, "mean|SHAP|": np.abs(sv).mean(0)}).sort_values("mean|SHAP|", ascending=False)
imp["%"] = (100 * imp["mean|SHAP|"] / imp["mean|SHAP|"].sum()).round(2)
display(imp.head(15)); imp.to_csv(DIR_DATA / "c34_importancia_shap.csv", index=False)
plt.figure(); shap.summary_plot(sv, muestra, max_display=15, show=False)
plt.tight_layout(); plt.savefig(DIR_OUT / "fig_shap_summary_supervivencia.png", dpi=130, bbox_inches="tight"); plt.show()
""")

md("""
## 10. Comparación con el enfoque binario (Cardoso et al.): supervivencia a 3 años
Se repite el diseño binario con validación cruzada y se compara con el mismo problema a 3 años visto desde supervivencia (AUC(t) del ensemble). El binario excluye a los vivos censurados antes de 3 años: es un sesgo de selección (ver README, T3).
""")
code("""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
h3 = 3 * cs.DIAS_ANIO
usable = ~((CENS == 1) & (T < h3)) & ~((EOT == 1) & (T < h3))   # sin censura temprana ni competencia (como T2/T3)
y3 = ((E == 1) & (T <= h3)).astype(int)
idx3 = np.where(usable)[0]
enc_b = cs.Codificador(*cs.CONJUNTOS[NOM]).fit(df.iloc[idx3]); Xb3 = enc_b.transform(df.iloc[idx3])   # solo imputación/one-hot sin objetivo
cvk = StratifiedKFold(5, shuffle=True, random_state=cs.SEMILLA)
p_lr = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), Xb3, y3[idx3], cv=cvk, method="predict_proba")[:, 1]
from xgboost import XGBClassifier
p_xg = cross_val_predict(XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=cs.SEMILLA, eval_metric="logloss"),
                         Xb3, y3[idx3], cv=cvk, method="predict_proba")[:, 1]
print(f"Binario 3 años (n={len(idx3):,}, {y3[idx3].mean():.1%} positivos), AUC en CV 5 pliegues: LR = {roc_auc_score(y3[idx3], p_lr):.4f} | XGB = {roc_auc_score(y3[idx3], p_xg):.4f}")
print("AUC(t) a 3 años, ensemble de supervivencia (IPCW, test):", td[(td.horizonte=='3 a') & (td.modelo=='Ensemble')]["AUC(t)"].iloc[0])
""")

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "cancer_pulmon", "display_name": "Cancer Pulmon - Python", "language": "python"}})
nbf.write(nb, "notebooks/04_modelado_supervivencia.ipynb")
print("ok")
