"""
Phase 1 & Phase 2 pour les datasets d'images (ex. Alzheimer's MRI Dataset) :
  - Phase 1 (EDA Images) : inventaire des classes, dimensions, formats, mode couleur (L / RGB),
    images corrompues, doublons exacts (MD5), déséquilibre des classes, indice de regroupement patient,
    et tirage d'exemples aléatoires par classe.
  - Phase 2 (Prétraitement Images) : conversion en niveaux de gris (ou RGB), redimensionnement
    (32x32, 64x64 par défaut, 128x128), normalisation [0, 1], mise à plat en matrice X (n x d),
    option StandardScaler, et option PCA 50D uniforme.

Les résultats EDA sont enregistrés dans `results/analysis.db` (dataset_type = 'image_folder')
et les matrices prétraitées dans `results/<dataset>/image_matrix.npz`.
"""
import base64
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import analysis_engine as ae
import covers

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_FOLDER_NAMES = {"train", "test", "val", "valid", "validation"}
MAX_IMAGES_CAP = 20000
PATIENT_PREFIX_RE = re.compile(r"^([A-Za-z0-9_-]+?)(?:\s*\(\d+\)|_\d+)?\.[^.]+$")


def is_image_dataset(dataset_name):
    """True si le dataset enregistré dans analysis.db est de type 'image_folder'."""
    try:
        s = ae.load_summary(ae.clean_dataset_name(dataset_name))
        return bool(s) and s.get("dataset_type") == "image_folder"
    except Exception:
        return False


def _infer_label_and_split(rel_parts):
    """Déduit (label, origin_split) depuis les sous-dossiers d'une image."""
    dirs = [p for p in rel_parts[:-1] if p and p != "."]
    if not dirs:
        return "unlabeled", "all"
    last = dirs[-1]
    if last.lower() not in SPLIT_FOLDER_NAMES:
        split_name = dirs[-2].lower() if len(dirs) >= 2 and dirs[-2].lower() in SPLIT_FOLDER_NAMES else "all"
        return last, split_name
    if len(dirs) >= 2:
        return dirs[-2], last.lower()
    return last, last.lower()


def _patient_prefix(filename):
    m = PATIENT_PREFIX_RE.match(filename)
    if m:
        return m.group(1)
    return Path(filename).stem


def _dataset_dir(dataset_name):
    d = ae.RESULTS_DIR / ae.clean_dataset_name(dataset_name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _inspect_one_file(args):
    idx, path, root = args
    rel = path.relative_to(root)
    label, split_name = _infer_label_and_split(rel.parts)
    ext = path.suffix.lower()
    try:
        raw = path.read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            mode = im.mode
        return {
            "idx": idx,
            "path": str(path),
            "relpath": rel.as_posix(),
            "filename": path.name,
            "label": label,
            "split": split_name,
            "ext": ext,
            "width": int(w),
            "height": int(h),
            "mode": str(mode),
            "md5": md5,
            "ok": True,
        }
    except Exception as e:
        return {
            "idx": idx,
            "path": str(path),
            "relpath": rel.as_posix(),
            "filename": path.name,
            "label": label,
            "split": split_name,
            "ext": ext,
            "ok": False,
            "error": f"{type(e).__name__}: {e}"[:120],
        }


def run_image_eda(folder_path, dataset_name=None, max_images=MAX_IMAGES_CAP):
    """Phase 1 : analyse exploratoire complète d'un dossier d'images et enregistrement dans analysis.db."""
    root = Path(folder_path).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dossier d'images introuvable : {folder_path}")

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:max_images]
    if not files:
        raise ValueError(f"Aucune image (.jpg, .png, .bmp, .webp, .tif) trouvée dans '{root.name}'.")

    clean_name = ae.clean_dataset_name(dataset_name or root.name)
    tasks = [(i, p, root) for i, p in enumerate(files)]
    with ThreadPoolExecutor(max_workers=min(8, max(2, (os.cpu_count() or 4)))) as ex:
        records = list(ex.map(_inspect_one_file, tasks))

    valid = [r for r in records if r["ok"]]
    corrupted = [r for r in records if not r["ok"]]
    if not valid:
        raise ValueError("Toutes les images du dossier sont illisibles ou corrompues.")

    class_counter = Counter(r["label"] for r in valid)
    split_counter = Counter(r["split"] for r in valid)
    dim_counter = Counter((r["width"], r["height"]) for r in valid)
    mode_counter = Counter(r["mode"] for r in valid)
    fmt_counter = Counter(r["ext"] for r in valid)
    md5_counter = Counter(r["md5"] for r in valid)
    n_duplicates = int(sum(c - 1 for c in md5_counter.values() if c > 1))

    n_valid = len(valid)
    classes_sorted = [
        {
            "label": lbl,
            "count": int(cnt),
            "percent": round(cnt / n_valid * 100.0, 2),
        }
        for lbl, cnt in class_counter.most_common()
    ]
    max_c = classes_sorted[0]["count"]
    min_c = classes_sorted[-1]["count"]
    imbalance_ratio = round(max_c / max(1, min_c), 2)

    # Indice de regroupement patient / tranches multiples (ex. "26 (19).jpg", "26 (20).jpg")
    prefixes = Counter(_patient_prefix(r["filename"]) for r in valid)
    multi_slice_groups = sum(1 for _, c in prefixes.items() if c > 1)
    sample_multi = [p for p, c in prefixes.most_common(3) if c > 1]
    patient_note = (
        f"{multi_slice_groups} préfixes partagés entre plusieurs images (ex. '{sample_multi[0]}') : "
        f"plusieurs coupes peuvent provenir d'un même sujet."
        if multi_slice_groups > 0
        else "Chaque nom de fichier est unique (pas de préfixe de sujet répété détecté)."
    )

    dims_list = [
        {"width": int(w), "height": int(h), "count": int(cnt)}
        for (w, h), cnt in dim_counter.most_common()
    ]
    mode_labels = {"L": "L (Niveaux de gris)", "RGB": "RGB (Couleur)", "RGBA": "RGBA (Couleur + Alpha)", "1": "1 (Binaire)"}
    modes_dict = {mode_labels.get(m, m): int(c) for m, c in mode_counter.most_common()}

    # Manifeste léger (pour affichage aléatoire & prétraitement)
    manifest = [
        {
            "idx": i,
            "path": r["path"],
            "relpath": r["relpath"],
            "filename": r["filename"],
            "label": r["label"],
            "split": r["split"],
            "width": r["width"],
            "height": r["height"],
            "mode": r["mode"],
        }
        for i, r in enumerate(valid)
    ]

    ds_dir = _dataset_dir(clean_name)
    (ds_dir / "image_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    eda_payload = {
        "dataset": clean_name,
        "image_root": str(root),
        "n_total_files": len(records),
        "n_images": n_valid,
        "n_corrupted": len(corrupted),
        "corrupted_samples": [{"relpath": r["relpath"], "error": r["error"]} for r in corrupted[:10]],
        "n_duplicates": n_duplicates,
        "n_classes": len(classes_sorted),
        "classes": classes_sorted,
        "imbalance_ratio": imbalance_ratio,
        "splits": dict(split_counter),
        "dimensions": dims_list,
        "formats": dict(fmt_counter),
        "color_modes": modes_dict,
        "raw_modes": dict(mode_counter),
        "patient_note": patient_note,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (ds_dir / "image_eda.json").write_text(json.dumps(eda_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Enregistrement dans analysis.db pour compatibilité complète avec le hub / pipeline
    class_balance_df = pd.DataFrame([{"label": c["label"], "count": c["count"], "percent": c["percent"]} for c in classes_sorted])
    summary = {
        "dataset": clean_name,
        "source_file": str(root),
        "dataset_type": "image_folder",
        "date_column": None,
        "target_class": "label" if len(classes_sorted) >= 2 else None,
        "n_rows": n_valid,
        "n_columns": 4096,
        "numeric_columns": [],
        "categorical_columns": ["label"] if len(classes_sorted) >= 2 else [],
        "total_missing": len(corrupted),
        "duplicate_rows": n_duplicates,
        "class_balance": classes_sorted,
        "image_eda": eda_payload,
        "created_at": eda_payload["created_at"],
    }
    ae.save_results_to_db(clean_name, summary, {"class_balance": (class_balance_df, False)}, {})

    # Miniature du dataset sur la page d'accueil
    try:
        covers.save_custom_cover(clean_name, Path(valid[0]["path"]).read_bytes())
    except Exception:
        pass

    return eda_payload


def extract_zip_to_uploads(zip_path, dataset_name=None):
    """Extrait les images d'une archive .zip vers uploads/image_datasets/<dataset>/ puis lance l'EDA."""
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"Archive introuvable : {zip_path}")

    clean_name = ae.clean_dataset_name(dataset_name or zpath.stem)
    dest_root = (ae.UPLOADS_DIR / "image_datasets" / clean_name).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(zpath, "r") as zf:
        members = sorted(
            (
                m for m in zf.infolist()
                if not m.is_dir()
                and not m.filename.startswith("__MACOSX/")
                and Path(m.filename).suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda m: m.filename,
        )[:MAX_IMAGES_CAP]
        if not members:
            raise ValueError("L'archive ZIP ne contient aucune image (.jpg, .png, .bmp, .webp, .tif).")

        for m in members:
            parts = [ae.clean_dataset_name(p) if i < len(Path(m.filename).parts) - 1 else Path(m.filename).name
                     for i, p in enumerate(Path(m.filename).parts) if p not in ("", ".", "..")]
            if not parts:
                continue
            target = (dest_root / Path(*parts)).resolve()
            if dest_root not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(m))
            count += 1

    if not count:
        raise ValueError("Aucune image valide extraite depuis l'archive ZIP.")
    return run_image_eda(dest_root, dataset_name=clean_name)


def load_image_eda(dataset_name):
    ds_dir = _dataset_dir(dataset_name)
    p = ds_dir / "image_eda.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    s = ae.load_summary(ae.clean_dataset_name(dataset_name))
    if s and s.get("image_eda"):
        return s["image_eda"]
    raise FileNotFoundError(f"Analyse d'images introuvable pour '{dataset_name}'.")


def load_manifest(dataset_name):
    p = _dataset_dir(dataset_name) / "image_manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"Manifeste d'images introuvable pour '{dataset_name}'.")
    return json.loads(p.read_text(encoding="utf-8"))


def get_image_bytes(dataset_name, idx):
    manifest = load_manifest(dataset_name)
    if idx < 0 or idx >= len(manifest):
        raise IndexError("Index d'image hors limites.")
    p = Path(manifest[idx]["path"])
    if not p.exists():
        raise FileNotFoundError(f"Fichier image introuvable : {p.name}")
    return p


def get_random_samples(dataset_name, per_class=6, seed=None):
    """Sélectionne `per_class` images aléatoires par classe pour la galerie EDA (Phase 1 Step 2)."""
    manifest = load_manifest(dataset_name)
    rng = np.random.default_rng(seed)
    by_cls = {}
    for item in manifest:
        by_cls.setdefault(item["label"], []).append(item)

    samples = {}
    for lbl in sorted(by_cls):
        pool = by_cls[lbl]
        k = min(int(per_class), len(pool))
        chosen = rng.choice(len(pool), size=k, replace=False)
        samples[lbl] = [
            {
                "idx": pool[i]["idx"],
                "filename": pool[i]["filename"],
                "relpath": pool[i]["relpath"],
                "width": pool[i]["width"],
                "height": pool[i]["height"],
                "mode": pool[i]["mode"],
                "split": pool[i]["split"],
            }
            for i in chosen
        ]
    return samples


# ---------------------------------------------------------------------------------------------
# Phase 2 — Prétraitement des images -> Matrice numérique X (n x d)
# ---------------------------------------------------------------------------------------------
DEFAULT_IMG_PREP = {
    "resolution": 64,
    "color_mode": "L",
    "standardize": True,
    "pca_components": 0,
    "max_images": 0,
}


def clean_prep_config(raw):
    raw = raw if isinstance(raw, dict) else {}
    try:
        res = int(raw.get("resolution", 64))
    except (TypeError, ValueError):
        res = 64
    if res not in (32, 64, 128):
        res = 64
    cmode = "RGB" if str(raw.get("color_mode", "L")).upper() == "RGB" else "L"
    try:
        pca_c = int(raw.get("pca_components", 0))
    except (TypeError, ValueError):
        pca_c = 0
    if pca_c not in (0, 50, 100):
        pca_c = 0
    try:
        max_img = max(0, int(raw.get("max_images", 0)))
    except (TypeError, ValueError):
        max_img = 0
    return {
        "resolution": res,
        "color_mode": cmode,
        "standardize": bool(raw.get("standardize", True)),
        "pca_components": pca_c,
        "max_images": max_img,
    }


def _img_to_b64_png(arr_01):
    arr_u8 = np.clip(arr_01 * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr_u8)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def preprocess_images(dataset_name, raw_cfg=None):
    """
    Phase 2 : charge les images, convertit en L/RGB, redimensionne à res x res,
    normalise dans [0, 1], aplatit en vecteurs X, et applique optionnellement
    StandardScaler et PCA (50D). Sauvegarde results/<ds>/image_matrix.npz.
    """
    cfg = clean_prep_config(raw_cfg)
    manifest = load_manifest(dataset_name)
    res = cfg["resolution"]
    cmode = cfg["color_mode"]

    # Sous-échantillonnage stratifié optionnel si max_images > 0
    if cfg["max_images"] > 0 and len(manifest) > cfg["max_images"]:
        rng = np.random.default_rng(42)
        by_cls = {}
        for item in manifest:
            by_cls.setdefault(item["label"], []).append(item)
        picked = []
        n_tot = len(manifest)
        for _, pool in by_cls.items():
            k = max(1, int(round(len(pool) / n_tot * cfg["max_images"])))
            k = min(k, len(pool))
            idx_sel = rng.choice(len(pool), size=k, replace=False)
            picked.extend(pool[i] for i in idx_sel)
        manifest_sel = sorted(picked, key=lambda x: x["idx"])[:cfg["max_images"]]
    else:
        manifest_sel = manifest

    def _load_vec(item):
        try:
            with Image.open(item["path"]) as im:
                im2 = im.convert(cmode).resize((res, res), Image.Resampling.BILINEAR)
                arr = np.asarray(im2, dtype=np.float32) / 255.0
                return arr.ravel(), item["label"], item["idx"], item["filename"], item["relpath"]
        except Exception:
            return None

    vecs, labels, idxs, fnames, relpaths = [], [], [], [], []
    with ThreadPoolExecutor(max_workers=min(8, max(2, (os.cpu_count() or 4)))) as ex:
        for out in ex.map(_load_vec, manifest_sel):
            if out is None:
                continue
            v, lbl, ix, fn, rp = out
            vecs.append(v)
            labels.append(lbl)
            idxs.append(ix)
            fnames.append(fn)
            relpaths.append(rp)

    if not vecs:
        raise ValueError("Aucune image n'a pu être prétraitée.")

    X_norm = np.vstack(vecs).astype(np.float32)
    y = np.array(labels)

    # Diagnostic de variance des pixels (ex. pixels de fond noirs des IRM)
    pixel_vars = np.var(X_norm, axis=0)
    zero_var_pixels = int(np.sum(pixel_vars < 1e-6))

    X_work = StandardScaler().fit_transform(X_norm).astype(np.float32) if cfg["standardize"] else X_norm.copy()

    pca_var = None
    if cfg["pca_components"] > 0 and X_work.shape[1] > cfg["pca_components"] and X_work.shape[0] > cfg["pca_components"]:
        pca = PCA(n_components=cfg["pca_components"], random_state=42)
        X_work = pca.fit_transform(X_work).astype(np.float32)
        pca_var = round(float(np.sum(pca.explained_variance_ratio_)) * 100.0, 2)

    # Aperçus avant / après redimensionnement pour 4 classes distinctes
    previews = []
    seen_cls = set()
    for pos, lbl in enumerate(labels):
        if lbl in seen_cls:
            continue
        seen_cls.add(lbl)
        arr_flat = X_norm[pos]
        img_shape = (res, res, 3) if cmode == "RGB" else (res, res)
        previews.append({
            "idx": int(idxs[pos]),
            "label": lbl,
            "filename": fnames[pos],
            "processed_b64": _img_to_b64_png(arr_flat.reshape(img_shape)),
        })
        if len(previews) >= 6:
            break

    ds_dir = _dataset_dir(dataset_name)
    np.savez_compressed(
        ds_dir / "image_matrix.npz",
        X=X_work,
        X_norm=X_norm,
        y=y,
        indices=np.array(idxs, dtype=np.int32),
        filenames=np.array(fnames),
    )

    meta = {
        "dataset": ae.clean_dataset_name(dataset_name),
        "config": cfg,
        "n_images": int(X_work.shape[0]),
        "n_raw_features": int(X_norm.shape[1]),
        "n_features": int(X_work.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "classes": sorted(set(labels)),
        "zero_var_pixels": zero_var_pixels,
        "pixel_stats": {
            "norm_min": round(float(X_norm.min()), 4),
            "norm_max": round(float(X_norm.max()), 4),
            "norm_mean": round(float(X_norm.mean()), 4),
            "norm_std": round(float(X_norm.std()), 4),
            "work_mean": round(float(X_work.mean()), 4),
            "work_std": round(float(X_work.std()), 4),
        },
        "pca_explained_pct": pca_var,
        "previews": previews,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (ds_dir / "image_prep.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def get_image_prep_meta(dataset_name):
    p = _dataset_dir(dataset_name) / "image_prep.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def load_image_matrix(dataset_name):
    """Charge (X, X_norm, y, indices, filenames, meta). Prétraitement auto (64x64 L) si pas encore généré."""
    ds_dir = _dataset_dir(dataset_name)
    npz_path = ds_dir / "image_matrix.npz"
    meta = get_image_prep_meta(dataset_name)
    if not npz_path.exists() or meta is None:
        meta = preprocess_images(dataset_name, DEFAULT_IMG_PREP)
    data = np.load(npz_path, allow_pickle=False)
    return {
        "X": data["X"],
        "X_norm": data["X_norm"],
        "y": data["y"],
        "indices": data["indices"],
        "filenames": data["filenames"],
        "meta": meta,
    }


def list_local_image_datasets(base_dir=None):
    """Détecte les dossiers locaux contenant des images à la racine du projet."""
    root = Path(base_dir or ae.BASE_DIR)
    skip = {".venv", ".git", ".idea", ".vscode", "__pycache__", "results", "static", "templates", "uploads"}
    found = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name in skip or entry.name.startswith("."):
            continue
        imgs = [p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not imgs:
            continue
        classes = sorted({
            _infer_label_and_split(p.relative_to(entry).parts)[0]
            for p in imgs[:500]
        })
        found.append({
            "name": entry.name,
            "clean_name": ae.clean_dataset_name(entry.name),
            "n_images": len(imgs),
            "classes": classes,
        })
    return found
