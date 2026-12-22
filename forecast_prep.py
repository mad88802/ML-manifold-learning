"""
Étape 03 — FORECASTING PREPARATION (après le prétraitement, avant le split train / test).

Pipeline : EDA -> Prétraitement -> Forecasting Preparation -> Split -> Model Selection

Cette étape transforme la série (déjà nettoyée) en problèmes d'apprentissage supervisé par fenêtre glissante :
  1. choisir le type de prévision :
       - univarié      : seules les W dernières valeurs de la cible servent d'entrées,
       - multivarié    : les W dernières valeurs de la cible ET des variables exogènes choisies servent d'entrées,
  2. choisir une ou plusieurs tailles de fenêtre W,
  3. choisir la ou les STRATÉGIES de prévision et, pour le multi-pas, les horizons (3, 6, 12, 24) :
       - one_step   : prévoir y(t+1),
       - recursive  : multi-pas récursif — un modèle one-step réutilisé H fois (même dataset que le one-step),
       - oneshot    : multi-pas one-shot (MIMO) — un modèle qui prédit y(t+1) … y(t+H) d'un coup,
  4. générer un dataset par fenêtre et les ranger dans UN fichier xlsx : une feuille = un dataset.

Pour une fenêtre W, chaque ligne contient les valeurs aux instants t-(W-1) ... t, puis les cibles y(t+1) ... y(t+K).
K = 1 sans one-shot ; K = plus grand horizon choisi avec one-shot (un horizon H plus court utilise les H premières cibles).
La colonne `date` est la date de la première cible y(t+1) : elle permet le split chronologique ensuite.

La config et le résumé de la dernière génération sont stockés dans la table `forecast_prep_config`
(même base SQLite que le reste du pipeline) ; le fichier xlsx est écrit dans results/<dataset>/forecasting/.
"""
import json
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_engine as ae
import preprocessing as pp

MODES = ("univariate", "multivariate")
DEFAULT_WINDOWS = [3, 6, 12, 24]
STRATEGIES = ("one_step", "recursive", "oneshot")
MULTI_STRATEGIES = ("recursive", "oneshot")
HORIZONS = (3, 6, 12, 24)           # horizons proposés pour les stratégies multi-pas
DEFAULT_STRATEGIES = list(STRATEGIES)
DEFAULT_HORIZONS = list(HORIZONS)
MAX_WINDOWS = 8                     # nombre maximum de feuilles (datasets) générées en une fois
MAX_WINDOW = 365                    # taille de fenêtre maximale
MAX_CELLS = 40_000_000              # garde-fou : au-delà, la génération du xlsx serait trop longue / trop lourde
EXCEL_MAX_ROWS = 1_048_575          # lignes de données (1 ligne d'en-tête)
EXCEL_MAX_COLS = 16_384
SAMPLE_ROWS = 5
WRITE_CHUNK = 5_000
OUT_SUBDIR = "forecasting"
DATE_COL = "date"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_prep_config (
    dataset    TEXT PRIMARY KEY,
    config     TEXT NOT NULL,
    generated  TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecast_prep_archive (
    dataset    TEXT NOT NULL,
    target     TEXT NOT NULL,
    config     TEXT NOT NULL,
    generated  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (dataset, target)
);
"""


# ---------------------------------------------------------------------------------------------
# stockage (config + résumé de la dernière génération)
# ---------------------------------------------------------------------------------------------
def _connect():
    conn = ae._connect(ae.RESULTS_DIR)
    conn.executescript(_SCHEMA)
    return conn


def _row(dataset_name):
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        return conn.execute("SELECT config, generated, created_at FROM forecast_prep_config WHERE dataset=?",
                            (name,)).fetchone()
    finally:
        conn.close()


def get_config(dataset_name):
    """Config sauvegardée ou None."""
    row = _row(dataset_name)
    if not row:
        return None
    cfg = json.loads(row[0])
    cfg["created_at"] = row[2]
    return cfg


def get_generated(dataset_name):
    """Résumé de la dernière génération (feuilles, fichier, date) ou None si le fichier n'existe plus."""
    row = _row(dataset_name)
    if not row or not row[1]:
        return None
    gen = json.loads(row[1])
    if not file_path(dataset_name, gen).exists():
        return None
    return gen


def has_generated(dataset_name):
    try:
        return get_generated(dataset_name) is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------
# archive : un fichier xlsx + sa config PAR CIBLE (changer de cible ne détruit plus la précédente)
# ---------------------------------------------------------------------------------------------
def _archive_put(conn, name, cfg, gen, created_at):
    mode_key = str(cfg.get("mode") or "univariate")
    if mode_key == "multivariate":
        mode_key += "__" + hashlib.sha1(json.dumps(cfg.get("features") or [], sort_keys=True).encode("utf-8")).hexdigest()[:10]
    conn.execute("INSERT OR REPLACE INTO forecast_prep_archive (dataset, target, config, generated, created_at) VALUES (?,?,?,?,?)",
                 (name, f"{cfg.get('target')}::{mode_key}", json.dumps(cfg), json.dumps(gen), created_at))


def list_generated(dataset_name):
    """Générations conservées, une par cible : [{target, file, created_at, sheets, active}]. Seuls les fichiers encore présents."""
    name = ae.clean_dataset_name(dataset_name)
    active = (get_config(name) or {}).get("target")
    out = []
    conn = _connect()
    try:
        rows = conn.execute("SELECT target, generated, created_at FROM forecast_prep_archive WHERE dataset=? ORDER BY created_at DESC",
                            (name,)).fetchall()
    finally:
        conn.close()
    for target, gen_json, at in rows:
        gen = json.loads(gen_json)
        if file_path(name, gen).exists():
            out.append({"target": target, "file": gen.get("file"), "created_at": at,
                        "sheets": len(gen.get("sheets") or []), "active": target == active})
    return out


def activate(dataset_name, target):
    """Remet en service la génération déjà faite pour `target` (config + fichier) sans rien recalculer. Renvoie le résultat ou None."""
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        row = conn.execute("SELECT config, generated, created_at FROM forecast_prep_archive WHERE dataset=? AND (target=? OR target LIKE ?) ORDER BY created_at DESC LIMIT 1",
                           (name, str(target), str(target) + "::%")).fetchone()
        if not row or not file_path(name, json.loads(row[1])).exists():
            return None
        conn.execute("DELETE FROM forecast_prep_config WHERE dataset=?", (name,))
        conn.execute("INSERT INTO forecast_prep_config (dataset, config, generated, created_at) VALUES (?,?,?,?)",
                     (name, row[0], row[1], row[2]))
        conn.commit()
    finally:
        conn.close()
    return {"config": json.loads(row[0]), "generated": json.loads(row[1]), "stale": False, "reused": True}


def _out_dir(dataset_name):
    return Path(ae.RESULTS_DIR) / ae.clean_dataset_name(dataset_name) / OUT_SUBDIR


def file_path(dataset_name, generated=None):
    gen = generated or {}
    fname = gen.get("file") or f"{ae.clean_dataset_name(dataset_name)}_forecast_windows.xlsx"
    return _out_dir(dataset_name) / Path(fname).name


def delete_generated(dataset_name):
    """Supprime le fichier xlsx et son résumé (config conservée)."""
    name = ae.clean_dataset_name(dataset_name)
    row = _row(name)
    if row and row[1]:
        try:
            file_path(name, json.loads(row[1])).unlink(missing_ok=True)
        except OSError:
            pass
    conn = _connect()
    try:
        if row:
            try:
                conn.execute("DELETE FROM forecast_prep_archive WHERE dataset=? AND target=?",
                             (name, json.loads(row[0]).get("target")))
            except (ValueError, TypeError):
                pass
        conn.execute("UPDATE forecast_prep_config SET generated=NULL WHERE dataset=?", (name,))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------
# données source
# ---------------------------------------------------------------------------------------------
def _source(dataset_name):
    """(summary, df trié chronologiquement, date_col, is_preprocessed, info). La colonne de dates sert d'ordre."""
    summary = ae.load_summary(dataset_name) or {}
    df, is_pre, info = pp.get_pipeline_data(dataset_name)
    df = df.drop(columns=[pp.SPLIT_COL], errors="ignore")
    date_col = summary.get("date_column")
    date_col = date_col if date_col in df.columns else None
    if date_col:
        key = ae.to_datetime_safe(df[date_col])
        order = np.argsort(key.to_numpy(dtype="datetime64[ns]"), kind="stable")   # NaT en fin de tableau
        df = df.iloc[order].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    return summary, df, date_col, is_pre, info


def _date_strings(df, date_col):
    if not date_col:
        return np.array([f"t{i}" for i in range(len(df))], dtype=object)
    s = df[date_col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").to_numpy(dtype=object)
    return s.astype(str).to_numpy(dtype=object)


def _numeric_columns(df, date_col):
    out = []
    for c in df.columns:
        if c == date_col or str(df[c].dtype).startswith("datetime"):
            continue
        if pp._is_num(df[c]):
            out.append(str(c))
    return out


def _source_signature(is_pre, info):
    return {"source": "preprocessed" if is_pre else "raw", "created_at": info.get("created_at")}


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def _clean_windows(raw):
    out = []
    for w in (raw if isinstance(raw, (list, tuple)) else []):
        try:
            w = int(w)
        except (TypeError, ValueError):
            continue
        if 1 <= w <= MAX_WINDOW and w not in out:
            out.append(w)
    out = sorted(out)[:MAX_WINDOWS]
    return out or list(DEFAULT_WINDOWS)


def _clean(raw, numeric_cols, default_target):
    raw = raw if isinstance(raw, dict) else {}
    target = raw.get("target", default_target)
    target = target if target in numeric_cols else (default_target if default_target in numeric_cols else None)
    exo_all = [c for c in numeric_cols if c != target]
    feats = raw.get("features")
    if isinstance(feats, (list, tuple)):
        feats = [str(c) for c in feats if str(c) in exo_all]
    else:
        feats = list(exo_all)                     # par défaut : toutes les autres variables numériques
    mode = raw.get("mode") if raw.get("mode") in MODES else "univariate"
    if mode == "multivariate" and not feats:
        mode = "univariate"                       # rien à ajouter à la cible : retombe sur l'univarié
    strategies = raw.get("strategies")
    if isinstance(strategies, (list, tuple)):
        strategies = [x for x in STRATEGIES if x in strategies]          # ordre canonique, sans doublon
    else:
        strategies = list(DEFAULT_STRATEGIES)
    strategies = strategies or ["one_step"]
    horizons = raw.get("horizons")
    if isinstance(horizons, (list, tuple)):
        hs = set()
        for h in horizons:
            try:
                hs.add(int(h))
            except (TypeError, ValueError):
                pass
        horizons = [h for h in HORIZONS if h in hs]
    else:
        horizons = list(DEFAULT_HORIZONS)
    if not horizons and any(x in MULTI_STRATEGIES for x in strategies):
        horizons = list(DEFAULT_HORIZONS)                                  # multi-pas sans horizon : valeurs par défaut
    cfg = {"mode": mode, "target": target, "features": feats, "windows": _clean_windows(raw.get("windows")),
           "strategies": strategies, "horizons": horizons if any(x in MULTI_STRATEGIES for x in strategies) else []}
    cfg["n_targets"] = _n_targets(cfg)
    cfg["horizon"] = max([1] + cfg["horizons"])                            # plus grand pas prévu (compatibilité Split)
    return cfg


def _n_targets(cfg):
    """Nombre de colonnes cibles y(t+1)…y(t+K) de chaque feuille : K = plus grand horizon si one-shot, sinon 1."""
    if "oneshot" in cfg["strategies"] and cfg["horizons"]:
        return max(cfg["horizons"])
    return 1


def _default_target(summary, info, numeric_cols):
    for cand in (info.get("target"), summary.get("target_class")):
        if cand in numeric_cols:
            return cand
    return numeric_cols[0] if numeric_cols else None


def _variables(cfg):
    """Variables d'entrée : la cible d'abord, puis les exogènes (multivarié seulement)."""
    return [cfg["target"]] + (cfg["features"] if cfg["mode"] == "multivariate" else [])


# ---------------------------------------------------------------------------------------------
# construction des fenêtres
# ---------------------------------------------------------------------------------------------
def _col_names(cfg, w):
    cols = []
    for v in _variables(cfg):
        for k in range(w - 1, -1, -1):                 # du plus ancien (t-(W-1)) au plus récent (t)
            cols.append(f"{v}(t-{k})" if k else f"{v}(t)")
    return cols, [f"{cfg['target']}(t+{k})" for k in range(1, cfg["n_targets"] + 1)]


def _values(df, cfg):
    return {v: pd.to_numeric(df[v], errors="coerce").to_numpy(dtype=float) for v in _variables(cfg)}


def _valid_samples(values, cfg, w):
    """Indices de départ des fenêtres sans valeur manquante (entrées ET cible) + nombre de fenêtres possibles."""
    n = len(next(iter(values.values())))
    k = cfg["n_targets"]
    m = n - (w - 1) - k
    if m <= 0:
        return np.empty(0, dtype=np.int64), 0
    ok = np.ones(m, dtype=bool)
    for arr in values.values():
        c = np.concatenate([[0], np.cumsum(np.isnan(arr))])
        ok &= (c[w:w + m] - c[:m]) == 0                          # aucune valeur manquante dans la fenêtre
    y = values[cfg["target"]]
    for j in range(1, k + 1):
        ok &= ~np.isnan(y[w - 1 + j:w - 1 + j + m])                # toutes les cibles y(t+1)…y(t+K) connues
    return np.flatnonzero(ok), m


def _matrix(values, cfg, w, idx, dates):
    """Matrice (len(idx) x (nb entrées + K)) : entrées, cibles y(t+1)…y(t+K) ; + dates de la première cible."""
    cols = []
    for v in _variables(cfg):
        arr = values[v]
        for k in range(w - 1, -1, -1):
            cols.append(arr[idx + (w - 1 - k)])
    for j in range(1, cfg["n_targets"] + 1):
        cols.append(values[cfg["target"]][idx + (w - 1 + j)])
    return np.column_stack(cols), dates[idx + w]


def _window_info(values, cfg, w):
    idx, m = _valid_samples(values, cfg, w)
    n_in = w * len(_variables(cfg))
    k = cfg["n_targets"]
    return {"window": w, "sheet": f"W{w}", "n_inputs": n_in, "n_targets": k, "n_columns": n_in + 1 + k,   # + date + cibles
            "n_possible": int(m), "n_rows": int(len(idx)), "n_dropped": int(m - len(idx))}, idx


def _sample(values, cfg, w, idx, dates):
    cols, ycols = _col_names(cfg, w)
    if not len(idx):
        return {"columns": [DATE_COL] + cols + ycols, "rows": []}
    mat, d = _matrix(values, cfg, w, idx[:SAMPLE_ROWS], dates)
    rows = [[str(d[i])] + [None if np.isnan(x) else round(float(x), 5) for x in mat[i]] for i in range(len(mat))]
    return {"columns": [DATE_COL] + cols + ycols, "rows": rows}


# ---------------------------------------------------------------------------------------------
# profil / aperçu
# ---------------------------------------------------------------------------------------------
def _preview_from(df, cfg, date_col):
    values = _values(df, cfg)
    dates = _date_strings(df, date_col)
    infos, samples = [], {}
    for w in cfg["windows"]:
        info, idx = _window_info(values, cfg, w)
        infos.append(info)
        samples[str(w)] = _sample(values, cfg, w, idx, dates)
    total = sum(i["n_rows"] * i["n_columns"] for i in infos)
    notes = []
    too_big = [i["sheet"] for i in infos if i["n_rows"] > EXCEL_MAX_ROWS or i["n_columns"] > EXCEL_MAX_COLS]
    if too_big:
        notes.append("Dépasse la taille maximale d'une feuille Excel : " + ", ".join(too_big) + ".")
    if total > MAX_CELLS:
        notes.append(f"Trop volumineux ({total:,} cellules, maximum {MAX_CELLS:,}) : réduisez les fenêtres ou les variables.".replace(",", " "))
    elif total > 5_000_000:
        notes.append("Fichier volumineux : la génération peut prendre plusieurs dizaines de secondes.")
    short = [i["sheet"] for i in infos if i["n_rows"] < 10]
    if short:
        notes.append("Très peu de lignes (< 10) pour : " + ", ".join(short) + ".")
    return {"windows": infos, "samples": samples, "total_cells": int(total), "notes": notes,
            "blocked": bool(too_big) or total > MAX_CELLS or not any(i["n_rows"] for i in infos)}


def get_profile(dataset_name):
    summary, df, date_col, is_pre, info = _source(dataset_name)
    numeric = _numeric_columns(df, date_col)
    default_target = _default_target(summary, info, numeric)
    saved = get_config(dataset_name)
    cfg = _clean(saved or {"target": default_target}, numeric, default_target)
    gen = get_generated(dataset_name)
    sig = _source_signature(is_pre, info)
    return {
        "numeric_columns": numeric,
        "n_rows": int(len(df)),
        "dataset_type": pp._dtype(summary),
        "date_column": date_col,
        "source": sig["source"],
        "default_target": default_target,
        "config": cfg,
        "saved": bool(saved),
        "generated": gen,
        "stale": bool(gen and gen.get("source") != sig),
        "preview": _preview_from(df, cfg, date_col) if cfg["target"] else None,
        "limits": {"max_windows": MAX_WINDOWS, "max_window": MAX_WINDOW},
        "default_windows": DEFAULT_WINDOWS,
        "strategies": list(STRATEGIES), "horizons": list(HORIZONS),
    }


def preview(dataset_name, raw_cfg):
    summary, df, date_col, is_pre, info = _source(dataset_name)
    numeric = _numeric_columns(df, date_col)
    cfg = _clean(raw_cfg, numeric, _default_target(summary, info, numeric))
    if not cfg["target"]:
        raise ValueError("Aucune variable numérique disponible pour la prévision.")
    return {"config": cfg, "preview": _preview_from(df, cfg, date_col)}


# ---------------------------------------------------------------------------------------------
# génération du xlsx (une feuille par fenêtre)
# ---------------------------------------------------------------------------------------------
def _write_xlsx(path, sheets):
    """sheets : liste de (nom de feuille, colonnes, générateur de blocs de lignes). xlsxwriter si présent, sinon openpyxl."""
    try:
        import xlsxwriter
    except ImportError:
        xlsxwriter = None
    if xlsxwriter:
        wb = xlsxwriter.Workbook(str(path), {"constant_memory": True, "nan_inf_to_errors": True})
        try:
            head = wb.add_format({"bold": True})
            for name, cols, blocks in sheets:
                ws = wb.add_worksheet(name)
                ws.write_row(0, 0, cols, head)
                ws.freeze_panes(1, 1)
                r = 1
                for block in blocks:
                    for row in block:
                        ws.write_row(r, 0, row)
                        r += 1
        finally:
            wb.close()
        return
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font
    wb = Workbook(write_only=True)
    bold = Font(bold=True)
    for name, cols, blocks in sheets:
        ws = wb.create_sheet(name)
        ws.freeze_panes = "B2"
        head = []
        for c in cols:
            cell = WriteOnlyCell(ws, value=c)
            cell.font = bold
            head.append(cell)
        ws.append(head)
        for block in blocks:
            for row in block:
                ws.append(row)
    wb.save(str(path))


def _blocks(values, cfg, w, idx, dates):
    for i in range(0, len(idx), WRITE_CHUNK):
        mat, d = _matrix(values, cfg, w, idx[i:i + WRITE_CHUNK], dates)
        mat = mat.tolist()
        yield [[str(d[j])] + mat[j] for j in range(len(mat))]


def generate(dataset_name, raw_cfg):
    """Construit un dataset par fenêtre, les écrit dans un xlsx (une feuille chacun) et enregistre config + résumé."""
    summary, df, date_col, is_pre, info = _source(dataset_name)
    numeric = _numeric_columns(df, date_col)
    cfg = _clean(raw_cfg, numeric, _default_target(summary, info, numeric))
    if not cfg["target"]:
        raise ValueError("Aucune variable numérique disponible pour la prévision.")
    pv = _preview_from(df, cfg, date_col)
    if pv["blocked"]:
        raise ValueError(" ".join(pv["notes"]) or "Aucun dataset ne peut être généré avec ces réglages (série trop courte).")

    # Déjà généré pour cette cible avec les mêmes réglages et les mêmes données ? -> on le relit, rien n'est recalculé.
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        arow = None
        for candidate in conn.execute("SELECT config, generated FROM forecast_prep_archive WHERE dataset=?", (name,)).fetchall():
            candidate_cfg = json.loads(candidate[0])
            if candidate_cfg == cfg:
                arow = candidate
                break
    finally:
        conn.close()
    if arow:
        try:
            old_cfg, old_gen = json.loads(arow[0]), json.loads(arow[1])
            if (old_cfg == cfg and old_gen.get("source") == _source_signature(is_pre, info)
                    and file_path(name, old_gen).exists()):
                reused = activate(name, cfg["target"])
                if reused:
                    return reused
        except (ValueError, TypeError):
            pass

    values = _values(df, cfg)
    dates = _date_strings(df, date_col)
    sheets, metas = [], []
    for w in cfg["windows"]:
        meta, idx = _window_info(values, cfg, w)
        if not len(idx):
            continue                                          # série trop courte pour cette fenêtre : pas de feuille vide
        cols, ycols = _col_names(cfg, w)
        sheets.append((meta["sheet"], [DATE_COL] + cols + ycols, _blocks(values, cfg, w, idx, dates)))
        metas.append(meta)

    out_dir = _out_dir(dataset_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    import step_cache
    base_fname = (f"{ae.clean_dataset_name(dataset_name)}_forecast_windows__"
                  f"{step_cache.target_slug(cfg['target'])}.xlsx")
    if cfg["mode"] == "univariate":
        fname = base_fname
    else:
        config_token = hashlib.sha1(
            json.dumps({"mode": cfg["mode"], "features": cfg["features"]}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        fname = (f"{ae.clean_dataset_name(dataset_name)}_forecast_windows__"
                 f"{step_cache.target_slug(cfg['target'])}__multivariate__{config_token}.xlsx")
    fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=out_dir)
    os.close(fd)
    try:
        _write_xlsx(tmp, sheets)
        os.replace(tmp, out_dir / fname)                      # le fichier précédent n'est remplacé qu'en cas de succès
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise

    now = datetime.now().isoformat(timespec="seconds")
    gen = {"file": fname, "created_at": now, "sheets": metas, "strategies": cfg["strategies"], "horizons": cfg["horizons"],
           "source": _source_signature(is_pre, info),
           "size_bytes": int((out_dir / fname).stat().st_size)}
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        # Migration : l'ancienne génération active (autre cible, ancien nom de fichier) est archivée avant d'être remplacée.
        prev = conn.execute("SELECT config, generated, created_at FROM forecast_prep_config WHERE dataset=?", (name,)).fetchone()
        if prev and prev[1]:
            try:
                pcfg, pgen = json.loads(prev[0]), json.loads(prev[1])
                if str(pcfg.get("target")) != str(cfg["target"]) and file_path(name, pgen).exists():
                    exists = conn.execute("SELECT 1 FROM forecast_prep_archive WHERE dataset=? AND target=?",
                                          (name, str(pcfg.get("target")))).fetchone()
                    if not exists:
                        _archive_put(conn, name, pcfg, pgen, prev[2])
            except (ValueError, TypeError):
                pass
        conn.execute("DELETE FROM forecast_prep_config WHERE dataset=?", (name,))
        conn.execute("INSERT INTO forecast_prep_config (dataset, config, generated, created_at) VALUES (?,?,?,?)",
                     (name, json.dumps(cfg), json.dumps(gen), now))
        _archive_put(conn, name, cfg, gen, now)
        conn.commit()
    finally:
        conn.close()
    return {"config": cfg, "generated": gen, "stale": False}


def import_xlsx(dataset_name, source_path, raw_cfg, original_name=None):
    """Register an existing forecast workbook as the active prepared dataset."""
    summary, df, date_col, is_pre, info = _source(dataset_name)
    numeric = _numeric_columns(df, date_col)
    cfg = _clean(raw_cfg, numeric, _default_target(summary, info, numeric))
    if not cfg["target"]:
        raise ValueError("Aucune variable numÃ©rique disponible pour la prÃ©vision.")
    source = Path(source_path)
    if source.suffix.lower() != ".xlsx":
        raise ValueError("Le fichier doit Ãªtre au format .xlsx.")
    try:
        import openpyxl
        book = openpyxl.load_workbook(source, read_only=True, data_only=True)
        sheets = []
        for sheet in book.worksheets:
            if not sheet.title.startswith("W"):
                continue
            header = next(sheet.iter_rows(max_row=1, values_only=True), ())
            sheets.append({"window": int(sheet.title[1:]), "sheet": sheet.title,
                           "n_inputs": max(0, len(header) - 1 - cfg["n_targets"]),
                           "n_targets": cfg["n_targets"], "n_columns": len(header),
                           "n_rows": max(0, sheet.max_row - 1), "n_dropped": 0})
        book.close()
    except Exception as exc:
        raise ValueError(f"Impossible de lire le fichier XLSX : {exc}") from exc
    if not sheets:
        raise ValueError("Le fichier ne contient aucune feuille W3, W6, etc.")
    name = ae.clean_dataset_name(dataset_name)
    out_dir = _out_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = secure_name = Path(original_name or source.name).name
    if not filename.lower().endswith(".xlsx"):
        filename += ".xlsx"
    destination = out_dir / filename
    shutil.copy2(source, destination)
    now = datetime.now().isoformat(timespec="seconds")
    gen = {"file": filename, "created_at": now, "sheets": sheets,
           "strategies": cfg["strategies"], "horizons": cfg["horizons"],
           "source": _source_signature(is_pre, info),
           "size_bytes": int(destination.stat().st_size), "imported": True}
    conn = _connect()
    try:
        conn.execute("DELETE FROM forecast_prep_config WHERE dataset=?", (name,))
        conn.execute("INSERT INTO forecast_prep_config (dataset, config, generated, created_at) VALUES (?,?,?,?)",
                     (name, json.dumps(cfg), json.dumps(gen), now))
        _archive_put(conn, name, cfg, gen, now)
        conn.commit()
    finally:
        conn.close()
    return {"config": cfg, "generated": gen, "stale": False, "imported": True}
