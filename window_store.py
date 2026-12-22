"""
Stockage xlsx des datasets par fenêtre glissante (sliding window).

Un classeur par dataset ET par cible : results/windows/<dataset>__<cible>_windows.xlsx

    Feuille « _meta »  : dataset, signature des entrées, cible, colonnes exogènes, test_size, tableau des fenêtres
    Feuille « W3 »     : date | lag_1 … lag_3 | roll_mean | roll_std | roll_min | roll_max | <exo>_lag1 | y | split
    Feuille « W6 »     : idem avec 6 retards
    Feuille « W9 », « W12 », « W24 » …

`split` vaut « train » ou « test » (découpage chronologique : les dernières lignes sont le test).

Au ré-entraînement, model_selection._dataset() relit directement la feuille de la fenêtre demandée
au lieu de recharger le CSV et de reconstruire les lags. Le classeur n'est utilisé que si sa signature
correspond aux entrées actuelles (fichier source, prétraitement, cible, test_size) ; sinon il est refait.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_engine as ae
import step_cache

META_SHEET = "_meta"
DATE_COL, TARGET_COL, SPLIT_COL = "date", "y", "split"
FORMAT_VERSION = 1


def path(dataset_name):
    """Un classeur PAR CIBLE : results/windows/<dataset>__<cible>_windows.xlsx (changer de cible n'écrase plus l'ancien)."""
    name = ae.clean_dataset_name(dataset_name)
    target = step_cache.active_target(name)
    suffix = f"__{step_cache.target_slug(target)}" if target else ""
    return Path(ae.RESULTS_DIR) / "windows" / f"{name}{suffix}_windows.xlsx"


def sheet_name(w):
    return f"W{int(w)}"


def _read_meta(p):
    """Dict {clé: valeur} de la feuille _meta, ou None si le classeur est absent / illisible."""
    if not p.exists():
        return None
    try:
        m = pd.read_excel(p, sheet_name=META_SHEET, dtype=str, engine="openpyxl")
        return {str(k): ("" if pd.isna(v) else str(v)) for k, v in zip(m["key"], m["value"])}
    except Exception:
        return None


def available(dataset_name, signature):
    """Fenêtres déjà présentes dans le classeur ET valides pour cette signature (ensemble d'entiers)."""
    meta = _read_meta(path(dataset_name))
    if not meta or meta.get("signature") != signature or meta.get("format") != str(FORMAT_VERSION):
        return set()
    try:
        return {int(w) for w in json.loads(meta.get("windows", "[]"))}
    except (ValueError, TypeError):
        return set()


def _frame(d):
    """DataFrame d'une feuille à partir du dict renvoyé par model_selection._dataset_compute()."""
    X = d["X"].reset_index(drop=True)
    df = pd.DataFrame({DATE_COL: [str(x) for x in d["dates"]]})
    df = pd.concat([df, X], axis=1)
    df[TARGET_COL] = np.asarray(d["y_raw"], dtype=float)
    df[SPLIT_COL] = np.where(np.asarray(d["test"], dtype=bool), "test", "train")
    return df


def _read_sheet(p, w):
    return pd.read_excel(p, sheet_name=sheet_name(w), engine="openpyxl")


def save(dataset_name, built, signature):
    """
    Écrit (ou complète) le classeur. `built` = {W: dict de _dataset_compute()}.
    Si le classeur existant a la même signature, ses autres feuilles sont conservées ;
    sinon il est entièrement refait.
    """
    if not built:
        return None
    p = path(dataset_name)
    p.parent.mkdir(parents=True, exist_ok=True)

    frames = {}
    kept = available(dataset_name, signature)
    for w in sorted(kept - set(built)):
        try:
            frames[w] = _read_sheet(p, w)
        except Exception:
            pass                                    # feuille illisible : elle sera refaite à la prochaine demande
    for w, d in built.items():
        frames[int(w)] = _frame(d)

    ref = built[sorted(built)[0]]
    rows = []
    for w in sorted(frames):
        df = frames[w]
        is_test = df[SPLIT_COL] == "test"
        rows.append({"window": w, "n_rows": int(len(df)), "n_train": int((~is_test).sum()),
                     "n_test": int(is_test.sum()), "n_features": int(df.shape[1] - 3)})

    meta = [
        ("format", str(FORMAT_VERSION)),
        ("dataset", ae.clean_dataset_name(dataset_name)),
        ("signature", signature),
        ("created_at", datetime.now().isoformat(timespec="seconds")),
        ("target", ref["target"]),
        ("exo_cols", json.dumps(list(ref["exo_cols"]), ensure_ascii=False)),
        ("is_preprocessed", str(bool(ref["is_pre"]))),
        ("split_mode", ref["mode"]),
        ("windows", json.dumps(sorted(frames))),
    ]
    meta_df = pd.DataFrame(meta, columns=["key", "value"])
    summary_df = pd.DataFrame(rows)

    tmp = p.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="xlsxwriter") as xw:
        meta_df.to_excel(xw, sheet_name=META_SHEET, index=False)
        summary_df.to_excel(xw, sheet_name=META_SHEET, index=False, startcol=4)
        xw.sheets[META_SHEET].set_column(0, 0, 18)
        xw.sheets[META_SHEET].set_column(1, 1, 60)
        for w in sorted(frames):
            df = frames[w]
            df.to_excel(xw, sheet_name=sheet_name(w), index=False)
            ws = xw.sheets[sheet_name(w)]
            ws.freeze_panes(1, 1)
            ws.set_column(0, 0, 20)
            ws.set_column(1, max(1, df.shape[1] - 1), 13)
    tmp.replace(p)                                  # écriture atomique : jamais de classeur à moitié écrit
    return p


def load(dataset_name, w, signature):
    """
    Relit la feuille W<w> et renvoie le même dict que model_selection._dataset_compute(),
    ou None si le classeur / la feuille est absent ou périmé (le code appelant recalcule alors).
    """
    p = path(dataset_name)
    meta = _read_meta(p)
    if not meta or meta.get("signature") != signature or meta.get("format") != str(FORMAT_VERSION):
        return None
    try:
        if int(w) not in {int(x) for x in json.loads(meta.get("windows", "[]"))}:
            return None
        df = _read_sheet(p, w)
        exo_cols = json.loads(meta.get("exo_cols", "[]"))
    except Exception:
        return None
    if not {DATE_COL, TARGET_COL, SPLIT_COL}.issubset(df.columns):
        return None

    test_mask = (df[SPLIT_COL].astype(str) == "test").to_numpy()
    feats = [c for c in df.columns if c not in (DATE_COL, TARGET_COL, SPLIT_COL)]
    X = df[feats].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").reset_index(drop=True)
    n = len(X)
    return {
        "X": X, "y_raw": y, "test": test_mask, "dates": df[DATE_COL].astype(str).tolist(),
        "target": meta.get("target"), "is_pre": meta.get("is_preprocessed") == "True",
        "mode": meta.get("split_mode") or "chronologique (anti-fuite)",
        "window_size": int(w), "exo_cols": exo_cols,
        "n_samples": n, "n_train": int(n - test_mask.sum()), "n_test": int(test_mask.sum()),
        "from_xlsx": True,
    }
