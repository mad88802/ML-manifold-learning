"""
Étape 04 — STRATÉGIES DE PRÉVISION : one-step · multi-pas récursif · multi-pas one-shot.

Pipeline : EDA -> Prétraitement -> Forecasting Prep -> Split -> Model Selection (-> Stratégies de prévision)

Trois façons de prévoir une série avec le même modèle de ML et la même fenêtre glissante (W retards + stats + exogènes) :

  1. ONE-STEP (1 pas)   : prévoit y(t+1) à partir des valeurs RÉELLES jusqu'à t. À chaque nouveau pas, la fenêtre est
                          rafraîchie avec la vraie observation. C'est l'évaluation classique de l'étape Model Selection.

  2. RÉCURSIF (multi-pas) : UN SEUL modèle one-step, appliqué H fois en boucle. La prévision de y(t+k) est réinjectée dans
                          la fenêtre pour prévoir y(t+k+1). Simple, mais les erreurs s'ACCUMULENT avec l'horizon.

  3. ONE-SHOT (multi-pas) : UN SEUL modèle à sortie vectorielle (MIMO) qui prédit d'un coup les H valeurs
                          [y(t+1) … y(t+H)] à partir de la fenêtre observée. Aucune prévision n'est réinjectée :
                          pas d'accumulation d'erreur, mais un modèle plus difficile à apprendre.

Protocole d'évaluation (anti-fuite) :
  * Train = premières lignes (chronologique), Test = dernières lignes (même découpage que le reste du pipeline).
  * Les cibles d'une ligne d'entraînement one-shot s'étendent sur H pas : on ne garde que les lignes dont TOUTES les
    cibles tombent avant le début du test.
  * Chaque ligne du test (avec H valeurs futures connues) est une « origine de prévision » ; les trois stratégies sont
    comparées sur les MÊMES origines, pour chaque horizon h = 1…H, avec une référence naïve (persistance).
  * Prévision réelle au-delà de la dernière observation : modèles ré-entraînés sur toute la série (option refit_full).

Variables exogènes : leurs valeurs futures sont inconnues. Pour la stratégie récursive elles sont maintenues à leur
dernière valeur connue (hypothèse de persistance) ; le one-shot n'en a pas besoin (il utilise seulement l'origine).

Les résultats sont enregistrés dans `model_runs` (task = forecasting, groupe = strategies) et dans le cache d'étapes.
"""
import json
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.multioutput import MultiOutputRegressor

import analysis_engine as ae
import model_selection as ms
import preprocessing as pp
import step_cache

DEFAULT_HORIZON = 12
MIN_HORIZON, MAX_HORIZON = 2, 100
MAX_ORIGINS = 1500            # origines de prévision évaluées au plus (échantillonnage régulier au-delà)
N_EXAMPLES = 40               # trajectoires de prévision conservées pour le sélecteur d'origine
CONTEXT = 48                  # points d'historique affichés avant une origine
FUTURE_CONTEXT = 60           # points d'historique affichés avant la prévision réelle
MIN_TRAIN_ROWS = 20
NATIVE_MULTI = {"knn", "tree", "rf"}   # modèles scikit-learn à sortie multiple native ; les autres : un modèle par pas

STRATEGY_INFO = {
    "one_step": {"name": "One-step", "desc": "Prévoit y(t+1) à partir des valeurs réelles."},
    "recursive": {"name": "Multi-pas récursif", "desc": "Un modèle one-step appliqué H fois, en réinjectant ses prévisions."},
    "oneshot": {"name": "Multi-pas one-shot", "desc": "Un modèle MIMO qui prédit les H valeurs d'un coup."},
}


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def clean_config(raw):
    raw = raw if isinstance(raw, dict) else {}
    model = raw.get("model")
    if model not in ms.MODELS:
        model = "rf"
    if not ms.available(model):
        lib = ms.MODELS[model]["lib"]
        raise ValueError(f"Le modèle « {ms.MODELS[model]['name']} » n'est pas utilisable : installez {lib} (pip install {lib}).")
    try:
        horizon = int(raw.get("horizon", DEFAULT_HORIZON))
    except (TypeError, ValueError):
        horizon = DEFAULT_HORIZON
    horizon = max(MIN_HORIZON, min(MAX_HORIZON, horizon))
    try:
        window = int(raw.get("window_size", ms.DEFAULT_WINDOW_SIZE))
    except (TypeError, ValueError):
        window = ms.DEFAULT_WINDOW_SIZE
    window = max(2, min(50, window))
    params = ms._clean_params({model: raw.get("params") or {}})[model]
    return {"model": model, "horizon": horizon, "window_size": window, "params": params,
            "refit_full": bool(raw.get("refit_full", True))}


# ---------------------------------------------------------------------------------------------
# reconstruction de la série et des variables à partir du dataset fenêtré
# ---------------------------------------------------------------------------------------------
def _rebuild(d):
    """Série cible complète y(0..N-1) + noms des colonnes exogènes, retrouvés à partir de X / y du dataset fenêtré.
    La ligne r de X correspond à l'instant i = r + W ; ses lags contiennent y(i-1)…y(i-W)."""
    X = d["X"].reset_index(drop=True)
    W = int(d["window_size"])
    lag_cols = [f"lag_{k}" for k in range(1, W + 1)]
    head = X.loc[0, lag_cols[::-1]].to_numpy(dtype=float)               # y(0) … y(W-1)
    y_rows = np.asarray(d["y_raw"], dtype=float)                          # y(W) … y(N-1)
    y = np.concatenate([head, y_rows])
    base = set(lag_cols) | {"roll_mean", "roll_std", "roll_min", "roll_max"}
    exo_feat = [c for c in X.columns if c not in base]
    return X, y, y_rows, exo_feat


def _features(hist, exo, columns, W, exo_feat):
    """Mêmes variables que model_selection._build_sliding_window, calculées sur une fenêtre `hist` (n, W) du plus ancien
    au plus récent (la dernière colonne est y(t)). `exo` : (n, nb_exo), valeurs de la variable exogène à t."""
    f = {}
    for k in range(1, W + 1):
        f[f"lag_{k}"] = hist[:, W - k]
    f["roll_mean"] = hist.mean(axis=1)
    f["roll_std"] = hist.std(axis=1, ddof=1) if W > 1 else np.zeros(len(hist))
    f["roll_min"] = hist.min(axis=1)
    f["roll_max"] = hist.max(axis=1)
    for j, c in enumerate(exo_feat):
        f[c] = exo[:, j]
    return pd.DataFrame(f)[list(columns)]


def _last_exo(dataset_name, d, X, exo_feat):
    """Dernière valeur connue de chaque variable exogène (valeur à l'instant N-1). Repli : dernière ligne de X."""
    if not exo_feat:
        return np.zeros((1, 0))
    fallback = X.iloc[[-1]][exo_feat].to_numpy(dtype=float)
    try:
        df, _, _ = pp.get_pipeline_data(dataset_name)
        summary = d.get("summary") or {}
        date_col = summary.get("date_column")
        if date_col and date_col in df.columns:
            df = df.sort_values(by=date_col).reset_index(drop=True)
        ok = pd.to_numeric(df[d["target"]], errors="coerce").notna()
        df = df[ok]
        vals = [float(pd.to_numeric(df[c[:-5]], errors="coerce").iloc[-1]) for c in exo_feat]
        out = np.array([vals], dtype=float)
        return np.where(np.isnan(out), fallback, out)
    except Exception:
        return fallback


# ---------------------------------------------------------------------------------------------
# dates (axe des temps, y compris pour la prévision future)
# ---------------------------------------------------------------------------------------------
class _Dates:
    """Étiquettes de dates normalisées pour les instants i >= W (les dates du dataset fenêtré) + extrapolation future."""

    def __init__(self, dates, W):
        self.W = W
        self.raw = [str(x) for x in dates]
        self.parsed = None
        self.fmt = "%Y-%m-%d"
        try:
            p = pd.to_datetime(pd.Series(self.raw), errors="coerce", utc=True)
            if len(p) >= 3 and p.notna().all():
                self.parsed = p
                has_time = bool(((p.dt.hour != 0) | (p.dt.minute != 0) | (p.dt.second != 0)).any())
                self.fmt = "%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d"
                self.labels = p.dt.strftime(self.fmt).tolist()
        except Exception:
            self.parsed = None
        if self.parsed is None:
            self.labels = self.raw

    def label(self, j):
        """Date de l'instant j de la série (j >= W)."""
        return self.labels[j - self.W]

    def future(self, h):
        if self.parsed is None:
            return [f"t+{k}" for k in range(1, h + 1)]
        tail = self.parsed.iloc[-300:]
        last = tail.iloc[-1]
        off = None
        try:
            freq = pd.infer_freq(pd.DatetimeIndex(tail))
            if freq:
                off = pd.tseries.frequencies.to_offset(freq)
        except Exception:
            off = None
        if off is not None:
            out = [last + k * off for k in range(1, h + 1)]
        else:
            delta = tail.diff().dropna().median()
            if pd.isna(delta) or delta <= pd.Timedelta(0):
                return [f"t+{k}" for k in range(1, h + 1)]
            out = [last + k * delta for k in range(1, h + 1)]
        return [pd.Timestamp(t).strftime(self.fmt) for t in out]


# ---------------------------------------------------------------------------------------------
# modèles
# ---------------------------------------------------------------------------------------------
def _pipeline_multi(X, key, params):
    """Pipeline à sortie vectorielle : natif pour KNN / Arbre / RF, sinon un régresseur par horizon (MultiOutput)."""
    pipe = ms._pipeline(X, key, params)
    if key not in NATIVE_MULTI:
        pipe.set_params(m=MultiOutputRegressor(pipe.named_steps["m"]))
    return pipe


def _fit(key, params, X, y, multi):
    notes = []
    if key == "svm" and len(X) > ms.SVM_MAX_TRAIN:
        X, y = ms._take(X, y, ms._sub_chrono(len(X), ms.SVM_MAX_TRAIN))
        notes.append(f"SVR entraîné sur un échantillon chronologique de {ms.SVM_MAX_TRAIN} lignes.")
    pipe = _pipeline_multi(X, key, params) if multi else ms._pipeline(X, key, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe, notes


def _metrics(y_true, pred):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ms._forecasting_metrics(y_true, pred)


def _by_horizon(Ytrue, P):
    """Métriques pour chaque horizon h (colonne) : {'rmse': [...], 'mae': [...], 'r2': [...], 'ev': [...], 'mape': [...]}."""
    keys = ("rmse", "mae", "r2", "ev", "mape")
    out = {k: [] for k in keys}
    for h in range(Ytrue.shape[1]):
        m = _metrics(Ytrue[:, h], P[:, h])
        for k in keys:
            out[k].append(m[k])
    return out


def _recursive(model, hist0, exo, columns, W, exo_feat, H):
    """Prévision récursive par lot : toutes les origines avancent d'un pas à la fois (H appels à predict)."""
    hist = hist0.copy()
    P = np.empty((len(hist), H), dtype=float)
    for h in range(H):
        p = np.asarray(model.predict(_features(hist, exo, columns, W, exo_feat)), dtype=float).ravel()
        P[:, h] = p
        hist = np.concatenate([hist[:, 1:], p[:, None]], axis=1)
    return P


def _sub_idx(n, cap):
    if n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).round().astype(int))


# ---------------------------------------------------------------------------------------------
# synthèse en français
# ---------------------------------------------------------------------------------------------
def _insights(out):
    H = out["horizon"]
    rec, one, nai = out["recursive"], out["oneshot"], out["naive"]
    r_rmse, o_rmse, n_rmse = rec["by_horizon"]["rmse"], one["by_horizon"]["rmse"], nai["by_horizon"]["rmse"]
    msgs = []

    def growth(r):
        return r[-1] / r[0] if r[0] and r[-1] is not None else None
    g_rec, g_one = growth(r_rmse), growth(o_rmse)
    accum = g_rec is not None and g_one is not None and g_rec > 1.25 * g_one     # l'erreur du récursif croît nettement plus vite
    ok = [h for h in range(H) if r_rmse[h] is not None and o_rmse[h] is not None]
    if ok:
        a, b = rec["metrics"]["rmse"], one["metrics"]["rmse"]
        if a is not None and b is not None:
            best, other = ("récursive", "one-shot") if a <= b else ("one-shot", "récursive")
            lo, hi = (a, b) if a <= b else (b, a)
            gap = (hi - lo) / hi * 100 if hi else 0
            msgs.append(f"Sur l'ensemble des horizons 1 à {H}, la stratégie {best} est la plus précise "
                        f"(RMSE moyen {lo:.3f} contre {hi:.3f} pour la stratégie {other}, soit {gap:.1f} % d'erreur en moins).")
        win = ["récursif" if r_rmse[h] < o_rmse[h] else "one-shot" for h in ok]
        final = win[-1]
        k = len(ok) - 1                                   # plus petit indice à partir duquel `final` gagne jusqu'au bout
        while k > 0 and win[k - 1] == final:
            k -= 1
        start = ok[k] + 1
        loser = "one-shot" if final == "récursif" else "récursif"
        if k == 0:
            msgs.append(f"Le {final} est meilleur à tous les horizons"
                        + (" : le modèle one-step est assez précis pour que l'accumulation d'erreur reste limitée." if final == "récursif"
                           else " : il évite l'accumulation d'erreur du récursif." if accum else "."))
        else:
            msgs.append(f"Aux premiers pas (h < {start}) les deux stratégies sont proches ou alternent ; "
                        f"à partir de h = {start}, le {final} reste durablement meilleur que le {loser}"
                        + (" : les erreurs réinjectées par le récursif s'accumulent avec l'horizon." if (final == "one-shot" and accum) else "."))
    if g_rec is not None:
        msgs.append(f"Erreur du récursif multipliée par ×{g_rec:.1f} entre h = 1 et h = {H}"
                    + (f" (one-shot : ×{g_one:.1f})." if g_one is not None else "."))
    worse = [h + 1 for h in range(H) if n_rmse[h] is not None and r_rmse[h] is not None and o_rmse[h] is not None
             and min(r_rmse[h], o_rmse[h]) > n_rmse[h]]
    if not worse:
        msgs.append("À tous les horizons, la meilleure stratégie fait mieux que la simple persistance (dernière valeur observée).")
    elif len(worse) == 1:
        msgs.append(f"À l'horizon h = {worse[0]}, la simple persistance (dernière valeur observée) fait mieux que les deux stratégies.")
    elif worse == list(range(worse[0], H + 1)):
        msgs.append(f"À partir de h = {worse[0]}, aucune des deux stratégies ne bat la simple persistance (dernière valeur observée) : "
                    "la prévision à ces horizons est peu fiable.")
    else:
        shown = ", ".join(str(h) for h in worse[:8]) + ("…" if len(worse) > 8 else "")
        msgs.append(f"Aux horizons h = {shown}, la simple persistance (dernière valeur observée) fait mieux que les deux stratégies.")
    if out.get("exo_cols"):
        msgs.append("Variables exogènes : leurs valeurs futures étant inconnues, elles sont maintenues à leur dernière valeur connue dans la stratégie récursive.")
    return msgs


# ---------------------------------------------------------------------------------------------
# calcul principal
# ---------------------------------------------------------------------------------------------
def _compute(dataset_name, cfg, progress=None):
    t_start = time.time()
    key, H, W = cfg["model"], cfg["horizon"], cfg["window_size"]
    total = 6
    state = {"i": 0}

    def tick(name):
        if progress:
            progress(state["i"], total, name)
        state["i"] += 1

    tick("Chargement des fenêtres")
    ms.ensure_window_xlsx(dataset_name, [W])
    d = ms._dataset(dataset_name, window_size=W)
    X, y, y_rows, exo_feat = _rebuild(d)
    columns = list(X.columns)
    n_rows = len(X)
    test = np.asarray(d["test"], dtype=bool)
    if not test.any():
        raise ValueError("Aucun jeu de test : définissez une part de test > 0 à l'étape Split.")
    t0 = int(np.flatnonzero(test)[0])                 # première ligne du test
    n_test = n_rows - t0
    last_origin = n_rows - H                           # dernière origine ayant H valeurs futures connues
    n_train_shot = t0 - H + 1                          # lignes d'entraînement one-shot (cibles avant le test)
    if last_origin < t0:
        raise ValueError(f"Jeu de test trop court ({n_test} lignes) pour un horizon de {H} pas : "
                         f"réduisez l'horizon ou augmentez la part de test à l'étape Split.")
    if n_train_shot < MIN_TRAIN_ROWS:
        raise ValueError(f"Apprentissage trop court ({t0} lignes, {max(n_train_shot, 0)} pour le one-shot) pour un horizon de {H} pas.")

    dates = _Dates(d["dates"], W)
    Ymat = sliding_window_view(y[W:], H)               # (n_rows-H+1, H) : ligne r = y(r+W) … y(r+W+H-1)
    params = cfg["params"]

    # ---- 1) one-step : un modèle, évalué sur toutes les lignes du test avec l'historique réel
    tick("Entraînement one-step")
    m1, notes1 = _fit(key, params, X.iloc[:t0].reset_index(drop=True), y_rows[:t0], multi=False)
    Xte = X.iloc[t0:].reset_index(drop=True)
    yte = y_rows[t0:]
    p1 = np.asarray(m1.predict(Xte), dtype=float)
    step = max(1, n_test // ms.MAX_POINTS)
    sub = np.arange(0, n_test, step)
    one_step = {
        "metrics": _metrics(yte, p1),
        "timeline": {"dates": [dates.label(t0 + W + int(i)) for i in sub],
                     "actual": [ms._num(yte[i], 4) for i in sub],
                     "pred": [ms._num(p1[i], 4) for i in sub]},
    }

    # ---- 2) one-shot : un modèle MIMO entraîné sur des lignes dont les H cibles précèdent le test
    tick("Entraînement one-shot (MIMO)")
    mm, notes2 = _fit(key, params, X.iloc[:n_train_shot].reset_index(drop=True), Ymat[:n_train_shot], multi=True)

    # ---- 3) évaluation sur les mêmes origines
    tick("Évaluation récursive et one-shot")
    all_origins = np.arange(t0, last_origin + 1)
    sel = all_origins[_sub_idx(len(all_origins), MAX_ORIGINS)]
    Ytrue = Ymat[sel]
    hist0 = sliding_window_view(y, W)[sel]             # fenêtre observée à chaque origine : y(r) … y(r+W-1)
    exo0 = X.iloc[sel][exo_feat].to_numpy(dtype=float) if exo_feat else np.zeros((len(sel), 0))
    P_rec = _recursive(m1, hist0, exo0, columns, W, exo_feat, H)
    P_one = np.asarray(mm.predict(X.iloc[sel].reset_index(drop=True)), dtype=float).reshape(len(sel), H)
    P_nai = np.repeat(y[sel + W - 1][:, None], H, axis=1)

    def pack(P):
        return {"metrics": _metrics(Ytrue.ravel(), P.ravel()), "by_horizon": _by_horizon(Ytrue, P)}

    rec, one, nai = pack(P_rec), pack(P_one), pack(P_nai)

    ex_idx = _sub_idx(len(sel), N_EXAMPLES)
    examples = []
    for k in ex_idx:
        r = int(sel[k])
        o = r + W - 1                                   # dernier instant observé
        c0 = max(W, o - CONTEXT + 1)
        examples.append({
            "origin": dates.label(o),
            "context": {"dates": [dates.label(j) for j in range(c0, o + 1)],
                        "actual": [ms._num(y[j], 4) for j in range(c0, o + 1)]},
            "dates": [dates.label(o + 1 + h) for h in range(H)],
            "actual": [ms._num(v, 4) for v in Ytrue[k]],
            "recursive": [ms._num(v, 4) for v in P_rec[k]],
            "oneshot": [ms._num(v, 4) for v in P_one[k]],
        })

    # ---- 4) prévision réelle au-delà de la dernière observation
    tick("Réentraînement sur toute la série" if cfg["refit_full"] else "Préparation de la prévision")
    notes3 = []
    if cfg["refit_full"]:
        m1f, notes3a = _fit(key, params, X, y_rows, multi=False)
        mmf, notes3b = _fit(key, params, X.iloc[:n_rows - H + 1].reset_index(drop=True), Ymat, multi=True)
        notes3 = notes3a + notes3b
    else:
        m1f, mmf = m1, mm
    tick("Prévision future")
    hist_f = y[-W:][None, :]
    exo_f = _last_exo(dataset_name, d, X, exo_feat)
    f_rec = _recursive(m1f, hist_f, exo_f, columns, W, exo_feat, H)[0]
    f_one = np.asarray(mmf.predict(_features(hist_f, exo_f, columns, W, exo_feat)), dtype=float).reshape(-1)
    N = len(y)
    c0 = max(W, N - FUTURE_CONTEXT)
    future = {
        "dates": dates.future(H),
        "context": {"dates": [dates.label(j) for j in range(c0, N)], "actual": [ms._num(y[j], 4) for j in range(c0, N)]},
        "one_step": [ms._num(f_rec[0], 4)],
        "recursive": [ms._num(v, 4) for v in f_rec],
        "oneshot": [ms._num(v, 4) for v in f_one],
        "refit_full": bool(cfg["refit_full"]),
    }

    notes = []
    for n_ in notes1 + notes2 + notes3:
        if n_ not in notes:
            notes.append(n_)
    if len(sel) < len(all_origins):
        notes.append(f"{len(sel)} origines de prévision régulièrement échantillonnées sur {len(all_origins)} (limite {MAX_ORIGINS}).")

    out = {
        "task": "forecasting", "group": "strategies", "schema": 3,
        "target": d["target"], "model": key, "model_name": ms.MODELS[key]["name"],
        "window_size": W, "horizon": H, "params": params,
        "n_train": int(t0), "n_test": int(n_test), "n_train_oneshot": int(n_train_shot),
        "n_origins": int(len(sel)), "n_origins_total": int(len(all_origins)),
        "native_multioutput": key in NATIVE_MULTI,
        "exo_cols": [c[:-5] for c in exo_feat],
        "horizons": list(range(1, H + 1)),
        "strategies": STRATEGY_INFO,
        "one_step": one_step, "recursive": rec, "oneshot": one, "naive": nai,
        "examples": examples, "future": future, "notes": notes,
        "source": "preprocessed" if d.get("is_pre") else "raw",
        "seconds": round(time.time() - t_start, 2),
    }
    out["insights"] = _insights(out)
    tick("")
    return out


def run(dataset_name, raw_cfg, progress=None, refresh=False, save=True):
    """Évalue les trois stratégies et prévoit H pas au-delà de la fin de la série. Résultat mis en cache et enregistré."""
    cfg = clean_config(raw_cfg)
    params = {"cfg": cfg, "v": 3, **ms._input_signature(dataset_name, cfg["window_size"])}
    if not refresh:
        hit = step_cache.get(dataset_name, "forecast_strategies", params)
        if hit is not None:
            if progress:
                progress(6, 6, "")
            if save:
                cur = get_saved(dataset_name)
                if not cur or cur.get("created_at") != hit.get("created_at"):
                    ms._save(dataset_name, "forecasting", "strategies", hit, hit.get("created_at"))
            return hit
    out = _compute(dataset_name, cfg, progress)
    if save:
        out["created_at"] = ms._save(dataset_name, "forecasting", "strategies", out)
    step_cache.put(dataset_name, "forecast_strategies", params, out)
    return out


def get_saved(dataset_name):
    """Dernière évaluation enregistrée (dict) ou None."""
    return ms.get_results(dataset_name, "forecasting", "strategies")


# ---------------------------------------------------------------------------------------------
# COMPARAISON DES MODÈLES PAR STRATÉGIE : one-step · multi-pas récursif · multi-pas one-shot
# ---------------------------------------------------------------------------------------------
COMPARE_HORIZONS = (3, 6, 12, 24)       # mêmes horizons que l'étape Forecasting Prep
COMPARE_GROUP = "strategy_compare"
COMPARE_MAX_MODELS = 8
METRIC_KEYS = ("rmse", "mae", "r2", "ev", "mape")


def clean_compare_config(raw):
    """Valide la comparaison : modèles (disponibles), horizons ⊆ {3, 6, 12, 24}, fenêtre W."""
    raw = raw if isinstance(raw, dict) else {}
    models = []
    for m in (raw.get("models") if isinstance(raw.get("models"), (list, tuple)) else []):
        if m in ms.MODELS and m not in models and ms.MODELS[m]["group"] in ("individual", "ensemble"):
            models.append(m)
    models = models[:COMPARE_MAX_MODELS]
    if not models:
        raise ValueError("Choisissez au moins un modèle à comparer.")
    unavailable = [ms.MODELS[m]["name"] for m in models if not ms.available(m)]
    if unavailable:
        raise ValueError("Modèle(s) non utilisable(s) (bibliothèque manquante) : " + ", ".join(unavailable) + ".")
    hs = set()
    for h in (raw.get("horizons") if isinstance(raw.get("horizons"), (list, tuple)) else []):
        try:
            hs.add(int(h))
        except (TypeError, ValueError):
            pass
    horizons = [h for h in COMPARE_HORIZONS if h in hs] or list(COMPARE_HORIZONS)
    try:
        window = int(raw.get("window_size", ms.DEFAULT_WINDOW_SIZE))
    except (TypeError, ValueError):
        window = ms.DEFAULT_WINDOW_SIZE
    return {"models": models, "horizons": horizons, "window_size": max(2, min(50, window))}


def _at(by_h, h):
    """Métriques au pas h exactement (h >= 1)."""
    return {k: by_h[k][h - 1] for k in METRIC_KEYS}


# --- Stockage durable des cellules (modèle × horizon × fenêtre) --------------------------------
# Le cache d'étapes ne garde que 40 entrées par type (8 modèles × 4 horizons = 32 : une 2e fenêtre efface la 1re) et
# model_runs ne garde que la DERNIÈRE comparaison. Chaque cellule calculée est donc rangée ici, sans limite d'entrées :
# elle n'est recalculée que si les données, le split ou le prétraitement changent (clé = make_key).
_CELL_SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_compare_cells (
    dataset    TEXT NOT NULL,
    cache_key  TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (dataset, cache_key)
);
"""


def _cell_key(dataset_name, model, H, W):
    params = {"model": model, "H": int(H), "W": int(W), "v": 2, **ms._input_signature(dataset_name, W)}
    return step_cache.make_key(ae.clean_dataset_name(dataset_name), "strategy_compare_cell", params)


def _cell_get(dataset_name, model, H, W):
    """Cellule déjà calculée et enregistrée dans analysis.db, ou None (aucun entraînement)."""
    name = ae.clean_dataset_name(dataset_name)
    try:
        conn = step_cache._connect()
        try:
            conn.executescript(_CELL_SCHEMA)
            row = conn.execute("SELECT payload FROM strategy_compare_cells WHERE dataset=? AND cache_key=?",
                               (name, _cell_key(name, model, H, W))).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]) if row else None
    except Exception:
        return None


def _cell_put(dataset_name, model, H, W, cell):
    name = ae.clean_dataset_name(dataset_name)
    try:
        conn = step_cache._connect()
        try:
            conn.executescript(_CELL_SCHEMA)
            conn.execute("INSERT OR REPLACE INTO strategy_compare_cells (dataset, cache_key, payload, created_at) VALUES (?,?,?,?)",
                         (name, _cell_key(name, model, H, W), json.dumps(cell, default=step_cache._jsonable),
                          datetime.now().isoformat(timespec="seconds")))
        finally:
            conn.close()
    except Exception:
        pass                                       # échec d'écriture : le résultat est quand même renvoyé


def compare(dataset_name, raw_cfg, progress=None, refresh=False):
    """Pour chaque modèle et chaque horizon H : évalue one-step, récursif et one-shot sur les mêmes origines de test.
    Résultat enregistré (task = forecasting, groupe = strategy_compare)."""
    t_start = time.time()
    cfg = clean_compare_config(raw_cfg)
    models, horizons, W = cfg["models"], cfg["horizons"], cfg["window_size"]
    total = len(models) * len(horizons)
    done = 0
    rows, notes, target, n_train, n_test = {}, [], None, None, None
    n_db = n_trained = 0
    for key in models:
        entry = {"one_step": None, "by_h": {}}
        for H in horizons:
            label = f"{ms.MODELS[key]['name']} · H = {H}"
            cached = None if refresh else _cell_get(dataset_name, key, H, W)
            if progress:
                progress(done, total, label + (" (lu dans la base)" if cached else ""))
            done += 1
            if cached:                                               # déjà en base : aucun entraînement
                n_db += 1
                target, n_train, n_test = cached["target"], cached["n_train"], cached["n_test"]
                entry["one_step"] = entry["one_step"] or cached["one_step"]
                entry["by_h"][str(H)] = cached["cell"]
                for n_ in cached.get("notes", []):
                    if n_ not in notes:
                        notes.append(n_)
                continue
            try:
                out = run(dataset_name, {"model": key, "horizon": H, "window_size": W, "refit_full": False},
                          refresh=refresh, save=False)
            except Exception as e:                                   # ex. jeu de test trop court pour H : on continue
                msg = str(e).strip("'\"") if isinstance(e, (KeyError, FileNotFoundError, ValueError)) else f"{type(e).__name__}: {e}"
                entry["by_h"][str(H)] = {"error": msg}
                continue
            n_trained += 1
            target, n_train, n_test = out["target"], out["n_train"], out["n_test"]
            entry["one_step"] = entry["one_step"] or out["one_step"]["metrics"]
            cell = {"n_origins": out["n_origins"], "n_train_oneshot": out["n_train_oneshot"]}
            for name in ("recursive", "oneshot", "naive"):
                cell[name] = {"mean": out[name]["metrics"], "at_h": _at(out[name]["by_horizon"], H)}
            entry["by_h"][str(H)] = cell
            cell_notes = [n_ for n_ in out.get("notes", []) if "origines" not in n_]
            for n_ in cell_notes:
                if n_ not in notes:
                    notes.append(n_)
            _cell_put(dataset_name, key, H, W, {"target": target, "n_train": n_train, "n_test": n_test,
                                                "one_step": out["one_step"]["metrics"], "cell": cell, "notes": cell_notes})
        rows[key] = entry
    if progress:
        progress(total, total, "")
    res = {
        "task": "forecasting", "group": COMPARE_GROUP, "schema": 3,
        "target": target, "window_size": W, "horizons": horizons, "n_train": n_train, "n_test": n_test,
        "models": [{"id": k, "name": ms.MODELS[k]["name"]} for k in models],
        "rows": rows, "notes": notes, "n_from_db": n_db, "n_trained": n_trained,
        "seconds": round(time.time() - t_start, 2),
    }
    res["created_at"] = ms._save(dataset_name, "forecasting", COMPARE_GROUP, res)
    return res


def get_saved_compare(dataset_name):
    return ms.get_results(dataset_name, "forecasting", COMPARE_GROUP)
