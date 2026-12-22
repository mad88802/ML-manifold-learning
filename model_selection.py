"""
Étape 04 — MANIFOLD LEARNING (Réduction de Dimension Non Linéaire).

Pipeline : EDA -> Prétraitement -> Split -> Manifold Learning

Algorithmes supportés :
  1. Kernel PCA (k-PCA) — projection non linéaire via noyau (RBF, Polynomial, Sigmoïde, Cosinus)
  2. t-SNE              — préservation des voisinages locaux (Student-t / divergence KL)
  3. Isomap             — préservation des distances géodésiques sur le graphe des k-voisins
  4. UMAP               — approximation topologique uniforme de variété (graphe flou riemannien)

Métriques de qualité (non supervisées et supervisées si cible catégorielle) :
  - Trustworthiness T(k) : absence de faux voisins dans l'espace projeté
  - Continuity C(k)      : conservation des vrais voisins d'origine
  - Préservation k-NN    : recouvrement moyen des k plus proches voisins
  - Corrélation Shepard  : corrélation de Spearman des distances par paires (structure globale)
  - Score composite      : 0.45 * Trustworthiness + 0.35 * Continuity + 0.20 * max(0, Shepard)
  - Silhouette & Neighborhood Hit (si une variable cible catégorielle est disponible)

Les résultats sont stockés dans la table `model_runs` (base SQLite).
"""
import importlib.util
import json
import math
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import KernelPCA, PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import Isomap, TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import analysis_engine as ae
import image_ingest
import preprocessing as pp
import split as sp
import step_cache

SEED = 42
SCHEMA_VERSION = 4
DEFAULT_MAX_ROWS = 1500
MAX_ROWS_CAP = 6500
STUDY_MAX_ROWS = 900
METRIC_SAMPLE = 900
SHEPARD_POINTS = 350
DEFAULT_K_NEIGHBORS = 12
VAL_FRACTION = 0.2            # conservé pour compatibilité éventuelle avec scenario_report

GROUPS_MANIFOLD = {
    "kpca": {
        "title": "Kernel PCA (k-PCA)",
        "sub": "Noyau · projection non linéaire dans un espace de Hilbert",
        "models": ["kpca"],
    },
    "tsne": {
        "title": "t-SNE",
        "sub": "Voisinages locaux · divergence KL (Student-t)",
        "models": ["tsne"],
    },
    "isomap": {
        "title": "Isomap",
        "sub": "Distances géodésiques · graphe des k-voisins",
        "models": ["isomap"],
    },
    "umap": {
        "title": "UMAP",
        "sub": "Topologie de variété · graphe flou riemannien",
        "models": ["umap"],
    },
}

GROUPS = GROUPS_MANIFOLD
MANIFOLD_ORDER = ("kpca", "tsne", "isomap", "umap")


def get_groups(task="manifold"):
    return GROUPS_MANIFOLD


def _P(k, label, typ, default, **kw):
    return {"k": k, "label": label, "type": typ, "default": default, **kw}


MODELS = {
    "kpca": {
        "name": "Kernel PCA (k-PCA)",
        "group": "kpca",
        "scaled": True,
        "lib": None,
        "names": {"manifold": "KernelPCA"},
        "desc": "Projette les données dans un espace de Hilbert via un noyau non linéaire (RBF, Polynomial, Sigmoïde, Cosinus) puis extrait les composantes principales.",
        "params": [
            _P("n_components", "Dimensions", "choice", "2", choices=["2", "3"]),
            _P("kernel", "Noyau", "choice", "rbf", choices=["rbf", "poly", "sigmoid", "cosine"]),
            _P("gamma", "Gamma (auto si vide)", "float", None, min=0.0001, max=10.0, nullable=True),
            _P("degree", "Degré (poly)", "int", 3, min=2, max=6),
        ],
    },
    "tsne": {
        "name": "t-SNE",
        "group": "tsne",
        "scaled": True,
        "lib": None,
        "names": {"manifold": "TSNE"},
        "desc": "Préserve les probabilités de voisinage local entre l'espace d'origine et la projection 2D/3D en minimisant la divergence KL (noyau de Student-t).",
        "params": [
            _P("n_components", "Dimensions", "choice", "2", choices=["2", "3"]),
            _P("perplexity", "Perplexité", "float", 30.0, min=5.0, max=100.0),
            _P("learning_rate", "Learning rate", "choice", "auto", choices=["auto", "50", "200", "500"]),
            _P("metric", "Distance", "choice", "euclidean", choices=["euclidean", "cosine", "manhattan"]),
            _P("max_iter", "Itérations", "int", 1000, min=250, max=3000),
        ],
    },
    "isomap": {
        "name": "Isomap",
        "group": "isomap",
        "scaled": True,
        "lib": None,
        "names": {"manifold": "Isomap"},
        "desc": "Estime les distances géodésiques le long de la variété par plus courts chemins sur le graphe des k-voisins, puis réalise une projection MDS.",
        "params": [
            _P("n_components", "Dimensions", "choice", "2", choices=["2", "3"]),
            _P("n_neighbors", "k (voisins)", "int", 10, min=3, max=100),
            _P("metric", "Distance", "choice", "euclidean", choices=["euclidean", "manhattan", "cosine"]),
        ],
    },
    "umap": {
        "name": "UMAP",
        "group": "umap",
        "scaled": True,
        "lib": "umap",
        "names": {"manifold": "UMAP"},
        "desc": "Modélise la variété riemannienne par un complexe simplicial flou et optimise une projection préservant à la fois la structure locale et la topologie globale.",
        "params": [
            _P("n_components", "Dimensions", "choice", "2", choices=["2", "3"]),
            _P("n_neighbors", "k (voisins)", "int", 15, min=2, max=200),
            _P("min_dist", "Min. dist", "float", 0.1, min=0.0, max=0.99),
            _P("metric", "Distance", "choice", "euclidean", choices=["euclidean", "cosine", "manhattan"]),
        ],
    },
}

MANIFOLD_VARIANTS = {
    "kpca": [
        ("rbf-auto", "RBF · gamma = auto", {"kernel": "rbf", "gamma": None}),
        ("rbf-0.01", "RBF · gamma = 0.01", {"kernel": "rbf", "gamma": 0.01}),
        ("rbf-0.05", "RBF · gamma = 0.05", {"kernel": "rbf", "gamma": 0.05}),
        ("rbf-0.2", "RBF · gamma = 0.2", {"kernel": "rbf", "gamma": 0.2}),
        ("poly-2", "Polynomial · degré 2", {"kernel": "poly", "degree": 2, "gamma": None}),
        ("poly-3", "Polynomial · degré 3", {"kernel": "poly", "degree": 3, "gamma": None}),
        ("cosine", "Cosinus", {"kernel": "cosine", "gamma": None}),
        ("sigmoid", "Sigmoïde", {"kernel": "sigmoid", "gamma": None}),
    ],
    "tsne": [
        ("perp-10", "Perplexité = 10 · Euclidienne", {"perplexity": 10.0, "metric": "euclidean"}),
        ("perp-20", "Perplexité = 20 · Euclidienne", {"perplexity": 20.0, "metric": "euclidean"}),
        ("perp-30", "Perplexité = 30 · Euclidienne", {"perplexity": 30.0, "metric": "euclidean"}),
        ("perp-50", "Perplexité = 50 · Euclidienne", {"perplexity": 50.0, "metric": "euclidean"}),
        ("cos-30", "Perplexité = 30 · Cosinus", {"perplexity": 30.0, "metric": "cosine"}),
        ("manh-30", "Perplexité = 30 · Manhattan", {"perplexity": 30.0, "metric": "manhattan"}),
    ],
    "isomap": [
        ("k5-euc", "k = 5 · Euclidienne", {"n_neighbors": 5, "metric": "euclidean"}),
        ("k10-euc", "k = 10 · Euclidienne", {"n_neighbors": 10, "metric": "euclidean"}),
        ("k15-euc", "k = 15 · Euclidienne", {"n_neighbors": 15, "metric": "euclidean"}),
        ("k30-euc", "k = 30 · Euclidienne", {"n_neighbors": 30, "metric": "euclidean"}),
        ("k15-manh", "k = 15 · Manhattan", {"n_neighbors": 15, "metric": "manhattan"}),
        ("k15-cos", "k = 15 · Cosinus", {"n_neighbors": 15, "metric": "cosine"}),
    ],
    "umap": [
        ("k5-d0.1", "k = 5 · min_dist = 0.1", {"n_neighbors": 5, "min_dist": 0.1, "metric": "euclidean"}),
        ("k15-d0.01", "k = 15 · min_dist = 0.01", {"n_neighbors": 15, "min_dist": 0.01, "metric": "euclidean"}),
        ("k15-d0.1", "k = 15 · min_dist = 0.1", {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean"}),
        ("k15-d0.5", "k = 15 · min_dist = 0.5", {"n_neighbors": 15, "min_dist": 0.5, "metric": "euclidean"}),
        ("k30-d0.1", "k = 30 · min_dist = 0.1", {"n_neighbors": 30, "min_dist": 0.1, "metric": "euclidean"}),
        ("k15-cos", "k = 15 · Cosinus", {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"}),
    ],
}

MANIFOLD_STUDY_SHORT = {
    "kpca": "8 variantes (RBF · Poly · Cosinus · Sigmoïde) + balayage de gamma",
    "tsne": "6 variantes (perplexité × distances) + courbe de perplexité",
    "isomap": "6 variantes (k voisins × distances) + balayage de k",
    "umap": "6 variantes (k voisins × min_dist × distances) + balayage de k",
}

MANIFOLD_SWEEP = {
    "kpca": ("gamma", "Gamma (noyau RBF)", [0.005, 0.01, 0.05, 0.1, 0.25, 0.5]),
    "tsne": ("perplexity", "Perplexité", [5, 10, 20, 30, 50, 75]),
    "isomap": ("n_neighbors", "k (plus proches voisins)", [5, 10, 15, 25, 40, 60]),
    "umap": ("n_neighbors", "k (plus proches voisins)", [5, 10, 15, 30, 50]),
}

_IMPORT_ERR = {}


def available(key):
    """True si la bibliothèque du modèle s'importe sans erreur."""
    if key not in MODELS:
        return False
    lib = MODELS[key]["lib"]
    if lib is None:
        return True
    if _IMPORT_ERR.get(lib) is None and lib in _IMPORT_ERR:
        return True
    try:
        importlib.import_module(lib)
        _IMPORT_ERR[lib] = None
    except Exception as e:
        _IMPORT_ERR[lib] = f"{type(e).__name__}: {e}"
    return _IMPORT_ERR[lib] is None


def install_hint(key):
    lib = MODELS[key]["lib"]
    pkg = "umap-learn" if lib == "umap" else lib
    return f'"{sys.executable}" -m pip install {pkg}' if pkg else None


# ---------------------------------------------------------------------------------------------
# Stockage SQLite (table `model_runs`)
# ---------------------------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_runs (
    dataset    TEXT NOT NULL,
    task       TEXT NOT NULL,
    grp        TEXT NOT NULL,
    result     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (dataset, task, grp)
);
"""


def _connect():
    conn = ae._connect(ae.RESULTS_DIR)
    conn.executescript(_SCHEMA)
    return conn


def _purge_old_schema(conn):
    """Purge les anciens schémas obsolètes (forecasting / anomaly)."""
    conn.execute(f"""DELETE FROM model_runs WHERE result NOT LIKE '%"schema": {SCHEMA_VERSION}%'""")


def _rkey(dataset_name):
    """Clé de rangement dans model_runs : <dataset> ou <dataset>::<cible>."""
    name = ae.clean_dataset_name(dataset_name)
    target = step_cache.active_target(name)
    return f"{name}::{step_cache.target_slug(target)}" if target else name


def get_results(dataset_name, task, group):
    """Résultats sauvegardés : dict ou None."""
    name = _rkey(dataset_name)
    conn = _connect()
    try:
        _purge_old_schema(conn)
        row = conn.execute(
            "SELECT result, created_at FROM model_runs WHERE dataset=? AND task=? AND grp=?",
            (name, task, group),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    res = json.loads(row[0])
    res["created_at"] = row[1]
    return res


def saved_overview(dataset_name):
    """{task: {group: created_at}} pour la cible active."""
    name = _rkey(dataset_name)
    out = {"manifold": {}}
    try:
        conn = _connect()
        try:
            _purge_old_schema(conn)
            for task, grp, at in conn.execute("SELECT task, grp, created_at FROM model_runs WHERE dataset=?", (name,)):
                out.setdefault(task, {})[grp] = at
        finally:
            conn.close()
    except Exception:
        pass
    return out


def has_results(dataset_name):
    return any(v for v in saved_overview(dataset_name).values())


def delete_results(dataset_name, all_targets=False):
    """Supprime les résultats de la cible active (ou de toutes les cibles si all_targets=True)."""
    name = _rkey(dataset_name)
    try:
        conn = _connect()
        try:
            if all_targets:
                base = ae.clean_dataset_name(dataset_name)
                pre = base + "::"
                conn.execute("DELETE FROM model_runs WHERE dataset=? OR substr(dataset, 1, ?)=?", (base, len(pre), pre))
            else:
                conn.execute("DELETE FROM model_runs WHERE dataset=?", (name,))
        finally:
            conn.close()
    except Exception:
        pass


def _save(dataset_name, task, group, result, created_at=None):
    name = _rkey(dataset_name)
    now = created_at or datetime.now().isoformat(timespec="seconds")
    conn = _connect()
    try:
        conn.execute("DELETE FROM model_runs WHERE dataset=? AND task=? AND grp=?", (name, task, group))
        conn.execute(
            "INSERT INTO model_runs (dataset, task, grp, result, created_at) VALUES (?,?,?,?,?)",
            (name, task, group, json.dumps(result, default=step_cache._jsonable), now),
        )
    finally:
        conn.close()
    return now


# ---------------------------------------------------------------------------------------------
# Préparation des données pour Manifold Learning
# ---------------------------------------------------------------------------------------------
def _num(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _target_and_split(dataset_name, summary, info):
    sc = sp.get_config(dataset_name) or {}
    target = sc.get("target") or info.get("target") or summary.get("target_class")
    return target, sc


def _input_signature(dataset_name):
    if image_ingest.is_image_dataset(dataset_name):
        imeta = image_ingest.get_image_prep_meta(dataset_name) or {}
        return {"data": ("image_prep", imeta.get("created_at"), imeta.get("config"))}
    rep = pp.load_report(dataset_name)
    return {"data": ("preprocessed", rep.get("created_at")) if rep else ("raw", None)}


def _is_categorical_series(s):
    if pp._is_classification(s):
        return True
    if not pp._is_num(s):
        return True
    return int(s.nunique(dropna=True)) <= 12


def _dataset_manifold_image(dataset_name, max_rows=DEFAULT_MAX_ROWS, standardize_mode="prep", pca_dim="prep"):
    """Charge la matrice prétraitée d'images (Phase 2) et applique un sous-échantillonnage stratifié optionnel."""
    img = image_ingest.load_image_matrix(dataset_name)
    meta = img["meta"]
    cfg_prep = meta["config"]
    X_norm = img["X_norm"]
    y_all = img["y"].astype(str)
    indices_all = img["indices"]
    fnames_all = img["filenames"].astype(str)

    use_saved = (standardize_mode in (None, "prep")) and (pca_dim in (None, "prep"))
    if use_saved:
        X_mat = img["X"]
        std_flag = cfg_prep["standardize"]
        pca_flag = cfg_prep["pca_components"]
    else:
        std_flag = cfg_prep["standardize"] if standardize_mode in (None, "prep") else (standardize_mode == "scaled")
        pca_flag = cfg_prep["pca_components"] if pca_dim in (None, "prep") else int(pca_dim)
        X_mat = StandardScaler().fit_transform(X_norm) if std_flag else X_norm.copy()
        if pca_flag > 0 and X_mat.shape[1] > pca_flag and X_mat.shape[0] > pca_flag:
            X_mat = PCA(n_components=pca_flag, random_state=SEED).fit_transform(X_mat)

    n_total = int(len(X_mat))
    max_r = int(max_rows) if max_rows is not None else DEFAULT_MAX_ROWS
    if max_r == 0 or max_r >= n_total:
        sel = np.arange(n_total)
    else:
        max_r = max(50, min(MAX_ROWS_CAP, max_r))
        rng = np.random.default_rng(SEED)
        uniq = np.unique(y_all)
        picks = []
        for u in uniq:
            idxs = np.flatnonzero(y_all == u)
            k = max(1, int(round(len(idxs) / n_total * max_r)))
            k = min(k, len(idxs))
            picks.append(rng.choice(idxs, size=k, replace=False))
        sel = np.sort(np.concatenate(picks))[:max_r]

    X_sub = np.asarray(X_mat[sel], dtype=np.float32)
    y_sub = y_all[sel]
    idx_sub = [int(indices_all[i]) for i in sel]
    fn_sub = [str(fnames_all[i]) for i in sel]
    mean_int = [_num(float(v), 3) for v in X_norm[sel].mean(axis=1)]

    is_cat = len(np.unique(y_sub)) >= 2
    color_vars = {}
    if is_cat:
        color_vars["label"] = {"type": "cat", "values": y_sub.tolist()}
    color_vars["Intensité moyenne"] = {"type": "num", "values": mean_int}
    default_color = "label" if is_cat else "Intensité moyenne"

    res = cfg_prep["resolution"]
    feat_names = (
        [f"PC{i + 1}" for i in range(X_sub.shape[1])]
        if pca_flag > 0
        else [f"px_{i}" for i in range(X_sub.shape[1])]
    )
    return {
        "X": None,
        "X_scaled": X_sub,
        "feature_names": feat_names,
        "n_samples": int(len(X_sub)),
        "n_total": n_total,
        "n_features": int(X_sub.shape[1]),
        "is_subsampled": len(X_sub) < n_total,
        "is_pre": True,
        "is_image": True,
        "image_prep": {"resolution": res, "color_mode": cfg_prep["color_mode"], "standardize": std_flag, "pca_components": pca_flag},
        "target": "label" if is_cat else None,
        "is_cat_target": is_cat,
        "target_labels": y_sub if is_cat else None,
        "default_color": default_color,
        "color_vars": color_vars,
        "indices": idx_sub,
        "filenames": fn_sub,
        "summary": ae.load_summary(dataset_name) or {},
    }


def _dataset_manifold(dataset_name, data=None, max_rows=DEFAULT_MAX_ROWS, standardize_mode="prep", pca_dim="prep"):
    """
    Charge et prépare les variables pour le Manifold Learning :
    - Si dataset d'images : charge la matrice prétraitée (Phase 2)
    - Sinon : données prétraitées ou brutes standardisées
    """
    if data is None and image_ingest.is_image_dataset(dataset_name):
        return _dataset_manifold_image(dataset_name, max_rows=max_rows, standardize_mode=standardize_mode, pca_dim=pca_dim)
    if data is None:
        summary, _ = pp._load(dataset_name)
        df, is_pre, info = pp.get_pipeline_data(dataset_name)
    else:
        summary = ae.load_summary(dataset_name) or {}
        df, is_pre, info = data

    target, sc = _target_and_split(dataset_name, summary, info)
    df = df.copy()
    date_col = summary.get("date_column")
    excluded = set(sc.get("excluded") or [])
    drop_cols = {pp.SPLIT_COL} | excluded
    if date_col and date_col in df.columns:
        drop_cols.add(date_col)
    drop_cols |= {c for c in df.columns if str(df[c].dtype).startswith("datetime")}

    if target not in df.columns:
        target = None

    # Colonnes numériques candidates (hors cible si d'autres colonnes existent)
    cand_num = [
        c for c in df.columns
        if c not in drop_cols and c != target and pp._is_num(df[c]) and float(pd.to_numeric(df[c], errors="coerce").std() or 0) > 1e-8
    ]
    if len(cand_num) < 2:
        # Fallback : inclure d'éventuelles catégorielles faibles cardinalités (one-hot) ou la cible si numérique
        cat_cols = [
            c for c in df.columns
            if c not in drop_cols and c != target and not pp._is_num(df[c]) and 2 <= int(df[c].nunique(dropna=True)) <= 20
        ]
        if cat_cols:
            dummies = pd.get_dummies(df[cat_cols], prefix=cat_cols, drop_first=True, dtype=float)
            for dc in dummies.columns:
                df[dc] = dummies[dc]
            cand_num.extend(list(dummies.columns))
    if len(cand_num) < 2 and target and target in df.columns and pp._is_num(df[target]):
        if float(pd.to_numeric(df[target], errors="coerce").std() or 0) > 1e-8:
            cand_num.append(target)

    if len(cand_num) < 2:
        raise ValueError("Il faut au moins 2 variables numériques exploitables pour le Manifold Learning.")

    n_total = int(len(df))
    if n_total < 15:
        raise ValueError(f"Trop peu d'observations ({n_total}) pour appliquer une réduction de dimension.")

    max_rows = max(50, min(MAX_ROWS_CAP, int(max_rows or DEFAULT_MAX_ROWS)))

    # Sous-échantillonnage déterministe (stratifié si la cible est catégorielle)
    if n_total > max_rows:
        rng = np.random.default_rng(SEED)
        if target and target in df.columns and _is_categorical_series(df[target]):
            # Échantillonnage stratifié approximatif
            groups = df.groupby(df[target].astype(str), sort=False).groups
            picks = []
            for _, idxs in groups.items():
                idxs_arr = np.array(list(idxs))
                k = max(1, int(round(len(idxs_arr) / n_total * max_rows)))
                k = min(k, len(idxs_arr))
                picks.append(rng.choice(idxs_arr, size=k, replace=False))
            sel_idx = np.sort(np.concatenate(picks))[:max_rows]
        else:
            sel_idx = np.linspace(0, n_total - 1, max_rows).astype(int)
        df_sub = df.iloc[sel_idx].reset_index(drop=True)
        orig_indices = [int(i) for i in sel_idx]
    else:
        df_sub = df.reset_index(drop=True)
        orig_indices = list(range(n_total))

    X_raw = df_sub[cand_num].apply(pd.to_numeric, errors="coerce")
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X_raw), columns=cand_num)
    scaling = sc.get("scaling", "standard")
    if scaling == "minmax":
        X_scaled = MinMaxScaler().fit_transform(X_imp)
    elif scaling == "none":
        X_scaled = X_imp.to_numpy(dtype=float)
    else:
        X_scaled = StandardScaler().fit_transform(X_imp)
    pca_c = int(sc.get("pca_components") or 0)
    if pca_c > 0 and X_scaled.shape[1] > pca_c and X_scaled.shape[0] > pca_c:
        X_scaled = PCA(n_components=pca_c, random_state=SEED).fit_transform(X_scaled)

    # Préparation des variables de coloration (cible en priorité + top variables numériques)
    color_vars = {}
    default_color = None
    is_cat_target = False
    target_labels = None

    if target and target in df_sub.columns:
        s_t = df_sub[target]
        is_cat_target = _is_categorical_series(s_t)
        if is_cat_target:
            vals = s_t.fillna("NA").astype(str).tolist()
            color_vars[target] = {"type": "cat", "values": vals}
            target_labels = np.array(vals)
        else:
            vals = [_num(v, 3) for v in pd.to_numeric(s_t, errors="coerce").fillna(0.0).tolist()]
            color_vars[target] = {"type": "num", "values": vals}
        default_color = target

    # Ajouter jusqu'à 8 variables numériques pour coloration interactive
    for col in cand_num[:8]:
        if col not in color_vars:
            vals = [_num(v, 3) for v in X_imp[col].tolist()]
            color_vars[col] = {"type": "num", "values": vals}
    if default_color is None:
        default_color = cand_num[0]

    return {
        "X": X_imp,
        "X_scaled": X_scaled,
        "feature_names": cand_num,
        "n_samples": int(len(df_sub)),
        "n_total": n_total,
        "n_features": len(cand_num),
        "is_subsampled": n_total > max_rows,
        "is_pre": is_pre,
        "target": target,
        "is_cat_target": is_cat_target,
        "target_labels": target_labels,
        "default_color": default_color,
        "color_vars": color_vars,
        "indices": orig_indices,
        "summary": summary,
    }


# ---------------------------------------------------------------------------------------------
# Ajustement des 4 algorithmes de Manifold Learning
# ---------------------------------------------------------------------------------------------
def _fit_manifold_model(key, X_scaled, params):
    """Ajuste un modèle (kpca | tsne | isomap | umap) sur X_scaled et renvoie (Z, used_params, extra)."""
    p = dict(params or {})
    n_samples, n_features = X_scaled.shape
    n_comp = 3 if str(p.get("n_components", "2")) == "3" else 2
    extra = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if key == "kpca":
            kernel = p.get("kernel", "rbf")
            if kernel not in ("rbf", "poly", "sigmoid", "cosine", "linear"):
                kernel = "rbf"
            gamma = p.get("gamma")
            if gamma in (None, "", "None"):
                gamma = 0.001 if n_features >= 500 else None
            else:
                gamma = float(gamma)
            degree = int(p.get("degree", 3) or 3)
            used = {"n_components": n_comp, "kernel": kernel, "gamma": gamma, "degree": degree}
            est = KernelPCA(
                n_components=n_comp,
                kernel=kernel,
                gamma=gamma,
                degree=degree,
                random_state=SEED,
                n_jobs=-1,
            )
            Z = est.fit_transform(X_scaled)
            if hasattr(est, "eigenvalues_") and est.eigenvalues_ is not None:
                lam = np.maximum(0.0, np.asarray(est.eigenvalues_, dtype=float))
                tot = float(np.sum(lam))
                if tot > 1e-12:
                    extra["component_variance"] = [_num(v / tot, 4) for v in lam[:n_comp]]

        elif key == "tsne":
            perp = float(p.get("perplexity", 30.0) or 30.0)
            max_perp = max(2.0, min(100.0, (n_samples - 1) / 3.0))
            perp = max(2.0, min(max_perp, perp))
            lr_raw = p.get("learning_rate", "auto")
            lr = "auto" if str(lr_raw) == "auto" else float(lr_raw)
            metric = p.get("metric", "euclidean")
            if metric not in ("euclidean", "cosine", "manhattan"):
                metric = "euclidean"
            max_iter = int(p.get("max_iter", 1000) or 1000)
            max_iter = max(250, min(3000, max_iter))
            method = "exact" if n_samples < 60 else "barnes_hut"
            used = {
                "n_components": n_comp,
                "perplexity": _num(perp, 1),
                "learning_rate": str(lr_raw),
                "metric": metric,
                "max_iter": max_iter,
            }
            est = TSNE(
                n_components=n_comp,
                perplexity=perp,
                learning_rate=lr,
                metric=metric,
                max_iter=max_iter,
                init="pca" if n_features >= n_comp else "random",
                method=method,
                random_state=SEED,
            )
            Z = est.fit_transform(X_scaled)
            if hasattr(est, "kl_divergence_"):
                extra["kl_divergence"] = _num(float(est.kl_divergence_), 4)

        elif key == "isomap":
            k = int(p.get("n_neighbors", 15) or 15)
            k = max(2, min(n_samples - 1, k))
            metric = p.get("metric", "euclidean")
            if metric not in ("euclidean", "manhattan", "cosine"):
                metric = "euclidean"
            used = {"n_components": n_comp, "n_neighbors": k, "metric": metric}
            est = Isomap(n_neighbors=k, n_components=n_comp, metric=metric, n_jobs=-1)
            Z = est.fit_transform(X_scaled)
            try:
                extra["reconstruction_error"] = _num(float(est.reconstruction_error()), 4)
            except Exception:
                pass

        elif key == "umap":
            import umap
            k = int(p.get("n_neighbors", 15) or 15)
            k = max(2, min(n_samples - 1, k))
            min_dist = float(p.get("min_dist", 0.1) if p.get("min_dist") is not None else 0.1)
            min_dist = max(0.0, min(0.99, min_dist))
            metric = p.get("metric", "euclidean")
            if metric not in ("euclidean", "cosine", "manhattan"):
                metric = "euclidean"
            used = {"n_components": n_comp, "n_neighbors": k, "min_dist": _num(min_dist, 3), "metric": metric}
            est = umap.UMAP(
                n_components=n_comp,
                n_neighbors=k,
                min_dist=min_dist,
                metric=metric,
                random_state=SEED,
            )
            Z = est.fit_transform(X_scaled)

        else:
            raise ValueError(f"Algorithme de Manifold Learning inconnu : {key}")

    Z = np.nan_to_num(np.asarray(Z, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return Z, used, extra


# ---------------------------------------------------------------------------------------------
# Métriques de qualité de variété (Trustworthiness, Continuity, k-NN, Shepard, Silhouette)
# ---------------------------------------------------------------------------------------------
def _manifold_metrics(X_scaled, Z, labels=None, is_cat_label=False, k=DEFAULT_K_NEIGHBORS, include_shepard=False):
    n = len(X_scaled)
    if n > METRIC_SAMPLE:
        idx = np.linspace(0, n - 1, METRIC_SAMPLE).astype(int)
        Xm, Zm = X_scaled[idx], Z[idx]
        lm = labels[idx] if labels is not None else None
    else:
        Xm, Zm = X_scaled, Z
        lm = labels

    nm = len(Xm)
    k_eff = max(2, min(k, (nm - 1) // 2 - 1))

    # 1. Trustworthiness & Continuity (Venna & Kaski)
    trust = float(trustworthiness(Xm, Zm, n_neighbors=k_eff))
    cont = float(trustworthiness(Zm, Xm, n_neighbors=k_eff))

    # 2. Préservation des k plus proches voisins (Jaccard / Overlap moyen)
    nn_x = NearestNeighbors(n_neighbors=k_eff + 1).fit(Xm).kneighbors(return_distance=False)[:, 1:]
    nn_z = NearestNeighbors(n_neighbors=k_eff + 1).fit(Zm).kneighbors(return_distance=False)[:, 1:]
    overlaps = [len(set(nn_x[i]).intersection(nn_z[i])) / k_eff for i in range(nm)]
    knn_pres = float(np.mean(overlaps))

    # 3. Corrélation de Shepard (Spearman sur les distances par paires)
    if nm > SHEPARD_POINTS:
        s_idx = np.linspace(0, nm - 1, SHEPARD_POINTS).astype(int)
        Xs, Zs = Xm[s_idx], Zm[s_idx]
    else:
        Xs, Zs = Xm, Zm
    dx = pdist(Xs)
    dz = pdist(Zs)
    corr_res = spearmanr(dx, dz)
    dist_corr = float(corr_res.statistic) if hasattr(corr_res, "statistic") else float(corr_res[0])
    if not math.isfinite(dist_corr):
        dist_corr = 0.0

    # Score composite (0 -> 1)
    quality = 0.45 * trust + 0.35 * cont + 0.20 * max(0.0, dist_corr)

    out = {
        "trustworthiness": _num(trust, 4),
        "continuity": _num(cont, 4),
        "knn_preservation": _num(knn_pres, 4),
        "dist_corr": _num(dist_corr, 4),
        "quality": _num(quality, 4),
        "k_eval": int(k_eff),
    }

    # 4. Métriques supervisées optionnelles si cible catégorielle
    if is_cat_label and lm is not None:
        uniq = np.unique(lm)
        if 2 <= len(uniq) <= 30:
            try:
                sil = float(silhouette_score(Zm, lm))
                out["silhouette"] = _num(sil, 4)
            except Exception:
                out["silhouette"] = None
            try:
                hit = float(np.mean([np.mean(lm[nn_z[i]] == lm[i]) for i in range(nm)]))
                out["neighborhood_hit"] = _num(hit, 4)
            except Exception:
                out["neighborhood_hit"] = None

    if include_shepard:
        n_pairs = len(dx)
        if n_pairs > 350:
            p_idx = np.linspace(0, n_pairs - 1, 350).astype(int)
            dx_s, dz_s = dx[p_idx], dz[p_idx]
        else:
            dx_s, dz_s = dx, dz
        out["shepard"] = {
            "orig": [_num(v, 3) for v in dx_s],
            "emb": [_num(v, 3) for v in dz_s],
        }

    return out


# ---------------------------------------------------------------------------------------------
# Étude des variantes et balayage d'hyperparamètre
# ---------------------------------------------------------------------------------------------
def _manifold_study(key, X_scaled, labels, is_cat_label, base_params, tick):
    """Teste plusieurs variantes de réglage + balaye le paramètre clé, puis ajuste sur tout l'échantillon."""
    meta = MODELS[key]
    name = meta["name"]
    n_comp = 3 if str(base_params.get("n_components", "2")) == "3" else 2

    if len(X_scaled) > STUDY_MAX_ROWS:
        idx = np.linspace(0, len(X_scaled) - 1, STUDY_MAX_ROWS).astype(int)
        Xs = X_scaled[idx]
        ls = labels[idx] if labels is not None else None
    else:
        Xs = X_scaled
        ls = labels

    variants = []
    win = None

    for vid, label, vp in MANIFOLD_VARIANTS[key]:
        tick(f"{name} · {label}")
        p = {**base_params, **vp, "n_components": str(n_comp)}
        t0 = time.time()
        try:
            Z_v, used_p, extra = _fit_manifold_model(key, Xs, p)
            m = _manifold_metrics(Xs, Z_v, labels=ls, is_cat_label=is_cat_label, include_shepard=False)
        except Exception as e:
            variants.append({"id": vid, "label": label, "params": {**vp}, "error": f"{type(e).__name__}: {e}"[:160]})
            continue
        item = {
            "id": vid,
            "label": label,
            "params": used_p,
            **m,
            **extra,
            "seconds": round(time.time() - t0, 2),
        }
        variants.append(item)
        if win is None or (item["quality"] or -1e9) > (win[0]["quality"] or -1e9):
            win = (item, vp)

    if win is None:
        raise ValueError(f"{name} : échec de l'entraînement des variantes.")

    w_item, w_vp = win

    # Balayage du paramètre principal (sweep)
    sw_param, sw_label, sw_values = MANIFOLD_SWEEP[key]
    tick(f"{name} · balayage de {sw_param}")
    sweep_pts = []
    sweep_base = {**base_params, **w_vp, "n_components": str(n_comp)}
    if key == "kpca":
        sweep_base["kernel"] = "rbf"
    for val in sw_values:
        if key == "tsne" and val >= (len(Xs) - 1) / 3.0:
            continue
        if key in ("isomap", "umap") and val >= len(Xs):
            continue
        try:
            Z_s, _, _ = _fit_manifold_model(key, Xs, {**sweep_base, sw_param: val})
            ms = _manifold_metrics(Xs, Z_s, labels=ls, is_cat_label=is_cat_label, include_shepard=False)
            sweep_pts.append({
                "value": val,
                "quality": ms["quality"],
                "trustworthiness": ms["trustworthiness"],
                "continuity": ms["continuity"],
                "dist_corr": ms["dist_corr"],
            })
        except Exception:
            continue

    chosen_val = w_item["params"].get(sw_param)
    if sweep_pts:
        best_sw = max(sweep_pts, key=lambda r: r["quality"] or -1e9)
        if key != "kpca" or w_vp.get("kernel") == "rbf":
            if (best_sw["quality"] or -1e9) > (w_item["quality"] or -1e9):
                w_vp = {**w_vp, sw_param: best_sw["value"]}
                chosen_val = best_sw["value"]

    tick(f"{name} · projection finale")
    final_cfg = {**base_params, **w_vp, "n_components": str(n_comp)}
    t_fin = time.time()
    Z_final, used_final, extra_final = _fit_manifold_model(key, X_scaled, final_cfg)
    metrics_final = _manifold_metrics(X_scaled, Z_final, labels=labels, is_cat_label=is_cat_label, include_shepard=True)
    elapsed_final = round(time.time() - t_fin, 2)

    learner = {
        "id": key,
        "name": name,
        "variants": variants,
        "best_variant": w_item["id"],
        "best_label": w_item["label"],
        "sweep": {
            "param": sw_param,
            "label": sw_label,
            "points": sweep_pts,
            "chosen": chosen_val,
        },
        "sample_rows": int(len(Xs)),
        "final_params": used_final,
    }
    return Z_final, used_final, extra_final, metrics_final, learner, w_item["label"], elapsed_final


# ---------------------------------------------------------------------------------------------
# Validation & Nettoyage de configuration
# ---------------------------------------------------------------------------------------------
def _clean_param(spec, raw):
    default = spec["default"]
    if raw is None or raw == "":
        return default if not spec.get("nullable") else None
    try:
        if spec["type"] == "choice":
            s = str(raw)
            return s if s in spec["choices"] else default
        v = float(raw) if spec["type"] == "float" else int(float(raw))
        return min(spec["max"], max(spec["min"], v))
    except (TypeError, ValueError):
        return default


def _clean_params(raw):
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key, meta in MODELS.items():
        r = raw.get(key) if isinstance(raw.get(key), dict) else {}
        out[key] = {sp_["k"]: _clean_param(sp_, r.get(sp_["k"], sp_["default"])) for sp_ in meta["params"]}
    return out


def clean_config(raw):
    raw = raw if isinstance(raw, dict) else {}
    task = "manifold"
    group = raw.get("group") if raw.get("group") in GROUPS_MANIFOLD else "kpca"
    wanted = [m for m in (raw.get("models") or GROUPS_MANIFOLD[group]["models"]) if m in MODELS]
    models = [m for m in wanted if available(m)]
    if not models:
        missing = sorted({MODELS[m]["lib"] for m in wanted if m in MODELS and MODELS[m]["lib"]})
        raise ValueError(
            "Aucun algorithme utilisable sélectionné"
            + (f" : installez {' '.join(missing)} (pip install {' '.join(missing)})." if missing else ".")
        )
    try:
        mr_raw = int(raw.get("max_rows", DEFAULT_MAX_ROWS))
        max_rows = 0 if mr_raw == 0 else max(100, min(MAX_ROWS_CAP, mr_raw))
    except (TypeError, ValueError):
        max_rows = DEFAULT_MAX_ROWS
    std_mode = raw.get("standardize_mode") if raw.get("standardize_mode") in ("prep", "scaled", "norm") else "prep"
    pca_dim = str(raw.get("pca_dim")) if str(raw.get("pca_dim")) in ("prep", "0", "50", "100") else "prep"

    return {
        "task": task,
        "group": group,
        "models": models,
        "skipped": [m for m in wanted if m not in models],
        "study": bool(raw.get("study", True)),
        "max_rows": max_rows,
        "standardize_mode": std_mode,
        "pca_dim": pca_dim,
        "params": _clean_params(raw.get("params")),
    }


# ---------------------------------------------------------------------------------------------
# Profils & Synthèses pour l'UI
# ---------------------------------------------------------------------------------------------
def get_overview(dataset_name):
    """Page d'accueil de l'étape Manifold Learning."""
    d = _dataset_manifold(dataset_name)
    cards = []
    saved = saved_overview(dataset_name).get("manifold", {})
    for mid in MANIFOLD_ORDER:
        meta = MODELS[mid]
        cards.append({
            "id": mid,
            "name": meta["name"],
            "sub": GROUPS_MANIFOLD[mid]["sub"],
            "desc": meta["desc"],
            "available": available(mid),
            "pip": install_hint(mid),
            "saved": bool(saved.get(mid)),
        })
    return {
        "target": d["target"],
        "is_cat_target": d["is_cat_target"],
        "n_rows": d["n_samples"],
        "n_total": d["n_total"],
        "n_features": d["n_features"],
        "feature_names": d["feature_names"],
        "is_subsampled": d["is_subsampled"],
        "source": "preprocessed" if d["is_pre"] else "raw",
        "is_image": bool(d.get("is_image")),
        "image_prep": d.get("image_prep"),
        "cards": cards,
        "saved": saved,
        "compare_saved": bool(saved.get("compare")),
    }


def get_task_profile(dataset_name, task="manifold"):
    """Profil complet pour la page d'entraînement / comparaison Manifold Learning."""
    d = _dataset_manifold(dataset_name)
    notes = [
        f"Manifold Learning non supervisé sur {d['n_features']} variables standardisées.",
        "4 algorithmes complémentaires : Kernel PCA (noyaux), t-SNE (voisinages locaux), Isomap (distances géodésiques) et UMAP (topologie floue).",
        "Évaluation par Trustworthiness, Continuity, préservation k-NN et corrélation de Shepard.",
    ]
    if d.get("is_subsampled"):
        notes.append(f"Échantillonnage déterministe de {d['n_samples']:,} observations (sur {d['n_total']:,} lignes) pour une réactivité optimale.")

    groups = {}
    for gid, g in GROUPS_MANIFOLD.items():
        groups[gid] = {
            "title": g["title"],
            "sub": g["sub"],
            "saved": get_results(dataset_name, "manifold", gid),
            "models": [
                {
                    "id": m,
                    "name": MODELS[m]["name"],
                    "sk": MODELS[m]["names"].get("manifold", m),
                    "desc": MODELS[m]["desc"],
                    "params": MODELS[m]["params"],
                    "available": available(m),
                    "lib": MODELS[m]["lib"],
                    "pip": install_hint(m),
                    "error": _IMPORT_ERR.get(MODELS[m]["lib"]),
                    "study": {"short": MANIFOLD_STUDY_SHORT.get(m, ""), "overridden": []},
                }
                for m in g["models"]
            ],
        }

    return {
        "target": d["target"],
        "is_cat_target": d["is_cat_target"],
        "n_rows": d["n_samples"],
        "n_total": d["n_total"],
        "n_features": d["n_features"],
        "feature_names": d["feature_names"],
        "source": "preprocessed" if d["is_pre"] else "raw",
        "is_image": bool(d.get("is_image")),
        "image_prep": d.get("image_prep"),
        "task": "manifold",
        "notes": notes,
        "groups": groups,
        "default_max_rows": DEFAULT_MAX_ROWS,
        "python": sys.executable,
    }


# ---------------------------------------------------------------------------------------------
# Exécution d'un algorithme de Manifold Learning
# ---------------------------------------------------------------------------------------------
def _embedding_payload(Z, d, shepard=None):
    n_comp = int(Z.shape[1])
    coords = {
        "x": [_num(v, 4) for v in Z[:, 0]],
        "y": [_num(v, 4) for v in Z[:, 1]],
    }
    if n_comp >= 3:
        coords["z"] = [_num(v, 4) for v in Z[:, 2]]
    return {
        "n_components": n_comp,
        "coords": coords,
        "indices": d["indices"],
        "filenames": d.get("filenames"),
        "default_color": d["default_color"],
        "color_vars": d["color_vars"],
        "shepard": shepard,
    }


def run(dataset_name, raw_cfg, save=True, progress=None, refresh=False):
    cfg = clean_config(raw_cfg)
    params = {"cfg": cfg, "v": SCHEMA_VERSION, **_input_signature(dataset_name)}
    if not refresh:
        hit = step_cache.get(dataset_name, "manifold_run", params)
        if hit is not None:
            if progress:
                progress(1, 1, "")
            if save:
                cur = get_results(dataset_name, hit["task"], hit["group"])
                if not cur or cur.get("created_at") != hit.get("created_at"):
                    _save(dataset_name, hit["task"], hit["group"], hit, hit.get("created_at"))
            return hit

    out = _run_manifold_compute(dataset_name, cfg, save=save, progress=progress)
    step_cache.put(dataset_name, "manifold_run", params, out)
    return out


def _run_manifold_compute(dataset_name, cfg, save=True, progress=None):
    d = _dataset_manifold(
        dataset_name,
        max_rows=cfg["max_rows"],
        standardize_mode=cfg.get("standardize_mode", "prep"),
        pca_dim=cfg.get("pca_dim", "prep"),
    )
    X_scaled = d["X_scaled"]
    labels = d["target_labels"]
    is_cat = d["is_cat_target"]
    study = bool(cfg.get("study", True))

    key = cfg["models"][0]
    meta = MODELS[key]
    m_params = cfg["params"].get(key, {})

    total = (len(MANIFOLD_VARIANTS[key]) + 2) if study else 1
    state = {"i": 0}

    def tick(label):
        if progress:
            progress(min(state["i"], max(0, total - 1)), total, label)
        state["i"] += 1

    t0_all = time.time()
    learner = None
    variant_label = None

    if study:
        Z, used_p, extra, metrics, learner, variant_label, elapsed = _manifold_study(
            key, X_scaled, labels, is_cat, m_params, tick
        )
    else:
        tick(meta["name"])
        t0 = time.time()
        Z, used_p, extra = _fit_manifold_model(key, X_scaled, m_params)
        metrics = _manifold_metrics(X_scaled, Z, labels=labels, is_cat_label=is_cat, include_shepard=True)
        elapsed = round(time.time() - t0, 2)

    if progress:
        progress(total, total, "Terminé")

    shepard = metrics.pop("shepard", None)
    res_item = {
        "id": key,
        "name": meta["name"],
        "variant": variant_label,
        "params": used_p,
        **metrics,
        **extra,
        "seconds": elapsed,
    }

    out = {
        "dataset": ae.clean_dataset_name(dataset_name),
        "task": "manifold",
        "group": cfg["group"],
        "target": d["target"],
        "is_cat_target": is_cat,
        "n_samples": d["n_samples"],
        "n_total": d["n_total"],
        "n_features": d["n_features"],
        "feature_names": d["feature_names"],
        "source": "preprocessed" if d["is_pre"] else "raw",
        "study": study,
        "results": [res_item],
        "best": key,
        "learners": {key: learner} if learner else None,
        "embedding": _embedding_payload(Z, d, shepard=shepard),
        "total_seconds": round(time.time() - t0_all, 2),
        "schema": SCHEMA_VERSION,
    }

    if save:
        out["created_at"] = _save(dataset_name, "manifold", cfg["group"], out)
    return out


# ---------------------------------------------------------------------------------------------
# Comparaison globale des 4 algorithmes (k-PCA · t-SNE · Isomap · UMAP)
# ---------------------------------------------------------------------------------------------
def get_manifold_compare(dataset_name):
    return get_results(dataset_name, "manifold", "compare")


def compare_manifolds(dataset_name, raw_cfg=None, progress=None, refresh=False):
    """
    Exécute k-PCA, t-SNE, Isomap et UMAP sur exactement le même échantillon et compare :
    - Trustworthiness, Continuity, Préservation k-NN, Corrélation Shepard, Silhouette (si cible cat.)
    - Embeddings 2D/3D côte à côte avec coloration synchronisée
    - Diagrammes de Shepard
    """
    raw = raw_cfg if isinstance(raw_cfg, dict) else {}
    n_comp = "3" if str(raw.get("n_components", "2")) == "3" else "2"
    try:
        mr_raw = int(raw.get("max_rows", DEFAULT_MAX_ROWS))
        max_rows = 0 if mr_raw == 0 else max(100, min(MAX_ROWS_CAP, mr_raw))
    except (TypeError, ValueError):
        max_rows = DEFAULT_MAX_ROWS
    study = bool(raw.get("study", False))
    std_mode = raw.get("standardize_mode") if raw.get("standardize_mode") in ("prep", "scaled", "norm") else "prep"
    pca_dim = str(raw.get("pca_dim")) if str(raw.get("pca_dim")) in ("prep", "0", "50", "100") else "prep"

    models_req = [m for m in (raw.get("models") or MANIFOLD_ORDER) if m in MANIFOLD_ORDER and available(m)]
    if not models_req:
        models_req = [m for m in MANIFOLD_ORDER if available(m)]

    params_sig = {"models": models_req, "n_components": n_comp, "max_rows": max_rows, "study": study, "std": std_mode, "pca": pca_dim, "v": SCHEMA_VERSION, **_input_signature(dataset_name)}
    if not refresh:
        hit = step_cache.get(dataset_name, "manifold_compare", params_sig)
        if hit is not None:
            if progress:
                progress(len(models_req), len(models_req), "")
            _save(dataset_name, "manifold", "compare", hit, hit.get("created_at"))
            return hit

    d = _dataset_manifold(dataset_name, max_rows=max_rows, standardize_mode=std_mode, pca_dim=pca_dim)
    X_scaled = d["X_scaled"]
    labels = d["target_labels"]
    is_cat = d["is_cat_target"]

    t0_all = time.time()
    results = []
    embeddings = {}
    total = len(models_req)

    for i, key in enumerate(models_req):
        meta = MODELS[key]
        if progress:
            progress(i, total, meta["name"])
        base_p = {sp_["k"]: sp_["default"] for sp_ in meta["params"]}
        base_p["n_components"] = n_comp
        # Si l'utilisateur a déjà sauvegardé des réglages pour cet algo, on réutilise ses paramètres finaux
        prev = get_results(dataset_name, "manifold", key)
        if prev and prev.get("results"):
            prev_p = prev["results"][0].get("params") or {}
            for pk, pv in prev_p.items():
                if pk != "n_components" and pv is not None:
                    base_p[pk] = pv

        t0 = time.time()
        try:
            if study:
                Z, used_p, extra, metrics, _, variant_label, elapsed = _manifold_study(
                    key, X_scaled, labels, is_cat, base_p, lambda _msg: None
                )
            else:
                Z, used_p, extra = _fit_manifold_model(key, X_scaled, base_p)
                metrics = _manifold_metrics(X_scaled, Z, labels=labels, is_cat_label=is_cat, include_shepard=True)
                elapsed = round(time.time() - t0, 2)
                variant_label = None

            shepard = metrics.pop("shepard", None)
            coords = {"x": [_num(v, 4) for v in Z[:, 0]], "y": [_num(v, 4) for v in Z[:, 1]]}
            if int(Z.shape[1]) >= 3:
                coords["z"] = [_num(v, 4) for v in Z[:, 2]]
            embeddings[key] = {"coords": coords, "shepard": shepard}

            results.append({
                "id": key,
                "name": meta["name"],
                "variant": variant_label,
                "params": used_p,
                **metrics,
                **extra,
                "seconds": elapsed,
            })
        except Exception as e:
            results.append({
                "id": key,
                "name": meta["name"],
                "error": f"{type(e).__name__}: {e}"[:180],
                "seconds": round(time.time() - t0, 2),
            })

    if progress:
        progress(total, total, "Comparaison terminée")

    ok = [r for r in results if not r.get("error")]
    ok.sort(key=lambda r: -(r.get("quality") or -1e9))
    best_id = ok[0]["id"] if ok else None

    out = {
        "dataset": ae.clean_dataset_name(dataset_name),
        "task": "manifold",
        "group": "compare",
        "target": d["target"],
        "is_cat_target": is_cat,
        "n_components": int(n_comp),
        "n_samples": d["n_samples"],
        "n_total": d["n_total"],
        "n_features": d["n_features"],
        "feature_names": d["feature_names"],
        "source": "preprocessed" if d["is_pre"] else "raw",
        "results": results,
        "best": best_id,
        "embeddings": embeddings,
        "indices": d["indices"],
        "filenames": d.get("filenames"),
        "default_color": d["default_color"],
        "color_vars": d["color_vars"],
        "total_seconds": round(time.time() - t0_all, 2),
        "schema": SCHEMA_VERSION,
    }

    step_cache.put(dataset_name, "manifold_compare", params_sig, out)
    out["created_at"] = _save(dataset_name, "manifold", "compare", out)
    return out
