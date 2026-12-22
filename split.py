"""
Étape 03 — SPLIT TRAIN / TEST (séparée du prétraitement).

Pipeline : EDA -> Prétraitement -> Split -> Model Selection

Cette étape se fait en 3 temps :
  1. identifier X (variables explicatives) et y (variable cible),
  2. choisir la stratégie de découpage (aléatoire / stratifié / chronologique),
  3. choisir le ratio (part du jeu de test, 0 = pas de split),
et affiche l'aperçu du découpage.

Le prétraitement relit cette configuration : il applique le découpage avant toute étape apprise
(imputation, outliers, encodage, SMOTE) pour éviter toute fuite de données du test vers le train.
La config est stockée dans la table `split_config` (même base SQLite que le reste du pipeline).
"""
import json
from datetime import datetime

import pandas as pd

import analysis_engine as ae
import forecast_prep
import image_ingest
import preprocessing as pp
import step_cache

DEFAULT_TEST_SIZE = 0.0
MAX_TEST_SIZE = 0.5
STRATEGIES = ("random", "stratified", "chronological")
SCALINGS = ("standard", "minmax", "none")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS split_config (
    dataset    TEXT PRIMARY KEY,
    config     TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _connect():
    conn = ae._connect(ae.RESULTS_DIR)
    conn.executescript(_SCHEMA)
    return conn


def get_config(dataset_name):
    """Config sauvegardée {'test_size': float, 'target': str|None, 'created_at': str} ou None."""
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        row = conn.execute("SELECT config, created_at FROM split_config WHERE dataset=?", (name,)).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    cfg = json.loads(row[0])
    cfg["created_at"] = row[1]
    return cfg


def delete_config(dataset_name):
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        conn.execute("DELETE FROM split_config WHERE dataset=?", (name,))
        conn.commit()
    finally:
        conn.close()


def _clean(raw, columns, default_target):
    raw = raw if isinstance(raw, dict) else {}
    target = raw.get("target", default_target)
    target = target if target in columns else None
    feats = raw.get("features")
    if isinstance(feats, (list, tuple)):
        feats = [str(c) for c in feats if str(c) in columns and str(c) != target]
        if len(feats) == len([c for c in columns if c != target]):
            feats = None
    else:
        feats = None
    excluded = [c for c in columns if c != target and feats is not None and c not in feats]
    scaling = raw.get("scaling", "standard")
    if scaling not in SCALINGS:
        scaling = "standard"
    try:
        pca_c = int(raw.get("pca_components", 0))
    except (TypeError, ValueError):
        pca_c = 0
    if pca_c not in (0, 50, 100):
        pca_c = 0
    return {
        "test_size": 0.0,
        "target": target,
        "features": feats,
        "excluded": excluded,
        "strategy": "auto",
        "scaling": scaling,
        "pca_components": pca_c,
    }


def _forecast_ctx(dataset_name):
    """Contexte de l'étape Forecasting Prep (cible, type, fenêtres, feuilles générées) ou None.
    Quand il existe, la cible, X et la stratégie viennent de cette étape : le split ne les redemande pas."""
    try:
        gen = forecast_prep.get_generated(dataset_name)
        cfg = forecast_prep.get_config(dataset_name)
    except Exception:
        return None
    if not gen or not cfg or not cfg.get("target"):
        return None
    return {"target": cfg["target"], "mode": cfg["mode"], "horizon": cfg.get("horizon", 1), "strategies": cfg.get("strategies") or ["one_step"],
            "horizons": cfg.get("horizons") or [], "windows": cfg["windows"],
            "features": cfg.get("features") or [], "sheets": gen["sheets"], "file": gen["file"],
            "created_at": gen["created_at"]}


def _force(cfg, ctx):
    """Impose la cible de Forecasting Prep, toutes les entrées et le découpage chronologique."""
    if ctx:
        cfg.update({"target": ctx["target"], "features": None, "excluded": [], "strategy": "chronological"})
    return cfg


def _preview_forecast(cfg, ctx):
    """Découpage chronologique de chaque dataset (feuille) généré : les dernières lignes forment le test."""
    wins = []
    for sh in ctx["sheets"]:
        n = int(sh["n_rows"])
        n_test = 0 if (cfg["test_size"] <= 0 or n < 10) else min(max(1, int(round(n * cfg["test_size"]))), n - 1)
        wins.append({"sheet": sh["sheet"], "window": sh["window"], "n_rows": n, "n_train": n - n_test, "n_test": n_test})
    first = wins[0] if wins else {"n_rows": 0, "n_train": 0, "n_test": 0}
    return {"forecast": True, "n_rows": first["n_rows"], "n_train": first["n_train"], "n_test": first["n_test"],
            "mode": "chronologique", "classes": None, "windows": wins,
            "note": "Les lignes sont déjà des fenêtres : le test regroupe les plus récentes, sans mélange avec le train."}


def _preview(dataset_name, cfg, refresh=False):
    """Aperçu du découpage : relu dans la base si ces réglages ont déjà été calculés sur ces données."""
    return step_cache.get_or_compute(dataset_name, "split_preview", cfg,
                                     lambda: _preview_compute(dataset_name, cfg), refresh=refresh, with_split=False)


def _load_df(dataset_name):
    if image_ingest.is_image_dataset(dataset_name):
        summary = ae.load_summary(ae.clean_dataset_name(dataset_name)) or {}
        manifest = image_ingest.load_manifest(dataset_name)
        df = pd.DataFrame({"label": [m["label"] for m in manifest]}) if manifest else pd.DataFrame()
        return summary, df
    return pp._load(dataset_name)


def _preview_compute(dataset_name, cfg):
    """Aperçu de la matrice d'entrée (X, y) pour le Manifold Learning."""
    summary, df = _load_df(dataset_name)
    is_img = image_ingest.is_image_dataset(dataset_name)
    target = cfg["target"]
    if is_img:
        imeta = image_ingest.get_image_prep_meta(dataset_name) or {}
        eda = image_ingest.load_image_eda(dataset_name)
        n_rows = int(imeta.get("n_images") or eda.get("n_images") or len(df))
        res = int((imeta.get("config") or {}).get("resolution", 64))
        cm = (imeta.get("config") or {}).get("color_mode", "L")
        raw_d = res * res * (3 if cm == "RGB" else 1)
        d_final = int(cfg["pca_components"]) if cfg["pca_components"] > 0 and raw_d > cfg["pca_components"] else raw_d
        return {
            "n_rows": n_rows,
            "n_features": d_final,
            "n_raw_features": raw_d,
            "zero_var_cols": int(imeta.get("zero_var_pixels", 0)),
            "classes": eda.get("classes"),
            "scaling": cfg["scaling"],
            "pca_components": cfg["pca_components"],
            "is_image": True,
        }

    if target and target in df.columns:
        df = df.dropna(subset=[target])
    n = int(len(df))
    date_col = summary.get("date_column")
    drop = set(cfg.get("excluded") or []) | ({target} if target else set()) | ({date_col} if date_col else set())
    x_cols = [c for c in df.columns if c not in drop and pp._is_num(df[c])]
    zero_var = int(sum(1 for c in x_cols if float(pd.to_numeric(df[c], errors="coerce").std() or 0) <= 1e-8))
    raw_d = len(x_cols) - zero_var
    d_final = int(cfg["pca_components"]) if cfg["pca_components"] > 0 and raw_d > cfg["pca_components"] else raw_d
    classes = None
    if target and target in df.columns and pp._is_classification(df[target]):
        vc = df[target].astype(str).value_counts()
        classes = [{"label": str(k), "count": int(vc.get(k, 0))} for k in vc.index[:12]]
    return {
        "n_rows": n,
        "n_features": max(0, d_final),
        "n_raw_features": max(0, raw_d),
        "zero_var_cols": zero_var,
        "classes": classes,
        "scaling": cfg["scaling"],
        "pca_components": cfg["pca_components"],
        "is_image": False,
    }


def get_profile(dataset_name):
    summary, df = _load_df(dataset_name)
    is_img = image_ingest.is_image_dataset(dataset_name)
    date_col = summary.get("date_column") if summary.get("date_column") in df.columns else None
    detected = summary.get("target_class") if summary.get("target_class") in df.columns else None
    saved = get_config(dataset_name)
    columns = [str(c) for c in df.columns if c != date_col]
    default_raw = {"target": detected, "scaling": "standard", "pca_components": 0}
    if is_img:
        imeta = image_ingest.get_image_prep_meta(dataset_name) or {}
        icfg = imeta.get("config") or {}
        default_raw["scaling"] = "standard" if icfg.get("standardize", True) else "none"
        default_raw["pca_components"] = int(icfg.get("pca_components", 0))
    cfg = _clean(saved or default_raw, columns, detected)
    info = []
    for c in columns:
        s = df[c]
        try:
            classif = bool(pp._is_classification(s))
        except Exception:
            classif = False
        info.append({"name": c, "numeric": bool(pp._is_num(s)), "classif": classif, "n_unique": int(s.nunique(dropna=True))})
    return {
        "columns": columns,
        "column_info": info,
        "n_rows": int(len(df)),
        "dataset_type": summary.get("dataset_type") or pp._dtype(summary),
        "is_image": is_img,
        "image_prep": image_ingest.get_image_prep_meta(dataset_name) if is_img else None,
        "date_column": date_col,
        "detected_target": detected,
        "config": cfg,
        "saved": bool(saved),
        "saved_at": saved["created_at"] if saved else None,
        "preview": _preview_compute(dataset_name, cfg),
    }


def preview(dataset_name, raw_cfg):
    """Aperçu sans sauvegarde (pour mettre à jour la page pendant que l'on règle les paramètres)."""
    summary, df = _load_df(dataset_name)
    date_col = summary.get("date_column")
    columns = [str(c) for c in df.columns if c != date_col]
    cfg = _clean(raw_cfg, columns, summary.get("target_class"))
    return {"config": cfg, "preview": _preview_compute(dataset_name, cfg)}


def save(dataset_name, raw_cfg):
    summary, df = _load_df(dataset_name)
    date_col = summary.get("date_column")
    columns = [str(c) for c in df.columns if c != date_col]
    cfg = _clean(raw_cfg, columns, summary.get("target_class"))
    name = ae.clean_dataset_name(dataset_name)
    if image_ingest.is_image_dataset(name):
        imeta = image_ingest.get_image_prep_meta(name)
        cur_cfg = dict((imeta or {}).get("config") or image_ingest.DEFAULT_IMG_PREP)
        cur_cfg["standardize"] = (cfg["scaling"] == "standard")
        cur_cfg["pca_components"] = int(cfg["pca_components"])
        image_ingest.preprocess_images(name, cur_cfg)
    now = datetime.now().isoformat(timespec="seconds")
    conn = _connect()
    try:
        conn.execute("DELETE FROM split_config WHERE dataset=?", (name,))
        conn.execute("INSERT INTO split_config (dataset, config, created_at) VALUES (?,?,?)",
                     (name, json.dumps(cfg), now))
        conn.commit()
    finally:
        conn.close()
    return {"config": cfg, "saved_at": now, "preview": _preview_compute(dataset_name, cfg)}
