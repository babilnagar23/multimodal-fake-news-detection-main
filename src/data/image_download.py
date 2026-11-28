"""Concurrent, idempotent image downloading and image integrity reporting."""

from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.constants import DATA_PROCESSED_DIR, IMAGES_DIR, RESULTS_DIR
from src.inference.preprocessing import categorize_domain, validate_and_open_image


_thread_local = threading.local()


def _get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        retry = Retry(
            total=2,
            backoff_factor=0.3,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; MultimodalVerifier/2.0)"})
        _thread_local.session = session
    return session


def _download_one(
    row: dict,
    image_dir: Path,
    timeout: float = 12.0,
) -> dict:
    image_id = str(row["id"])
    image_url = str(row["image_url"])
    label = int(row["2_way_label"])
    domain = row.get("domain")
    domain_cat = categorize_domain(domain)
    dest_path = image_dir / f"{image_id}.jpg"

    if dest_path.is_file() and dest_path.stat().st_size > 0:
        try:
            with Image.open(dest_path) as existing:
                existing.verify()
            return {
                "id": image_id,
                "status": "cached",
                "image_path": str(dest_path),
                "label": label,
                "domain_category": domain_cat,
                "error": "",
            }
        except Exception:
            dest_path.unlink(missing_ok=True)

    try:
        session = _get_session()
        resp = session.get(image_url, timeout=timeout)
        if resp.status_code != 200:
            return {
                "id": image_id,
                "status": "failed_http",
                "image_path": "",
                "label": label,
                "domain_category": domain_cat,
                "error": f"HTTP {resp.status_code}",
            }

        rgb_img = validate_and_open_image(resp.content)
        tmp_path = image_dir / f"{image_id}.tmp.jpg"
        rgb_img.save(tmp_path, format="JPEG", quality=95)
        tmp_path.replace(dest_path)
        return {
            "id": image_id,
            "status": "downloaded",
            "image_path": str(dest_path),
            "label": label,
            "domain_category": domain_cat,
            "error": "",
        }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if "Invalid or corrupted image" in str(exc) or isinstance(exc, UnidentifiedImageError):
            status = "invalid_image"
        else:
            status = "failed_network"
        return {
            "id": image_id,
            "status": status,
            "image_path": "",
            "label": label,
            "domain_category": domain_cat,
            "error": str(exc)[:200],
        }
    except Exception as exc:
        return {
            "id": image_id,
            "status": "failed_network",
            "image_path": "",
            "label": label,
            "domain_category": domain_cat,
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }


def download_split_images(
    df: pd.DataFrame,
    split_name: str,
    original_split_rows: int,
    available_url_rows: int,
    max_workers: int = 24,
    timeout: float = 12.0,
) -> tuple[pd.DataFrame, dict]:
    """Download and validate images for a prepared dataframe and return clean records + report."""
    image_dir = IMAGES_DIR / split_name
    image_dir.mkdir(parents=True, exist_ok=True)

    records = df[["id", "image_url", "2_way_label"] + (["domain"] if "domain" in df.columns else [])].to_dict("records")
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_download_one, rec, image_dir, timeout) for rec in records]
        for fut in as_completed(futures):
            results.append(fut.result())

    res_df = pd.DataFrame(results)
    ok_mask = res_df["status"].isin(["downloaded", "cached"])
    ok_df = res_df[ok_mask][["id", "image_path"]].copy()

    merged = df.merge(ok_df, on="id", how="inner")
    merged = merged[merged["image_path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)

    # Save manifest CSV for this split
    manifest_csv = DATA_PROCESSED_DIR / f"multimodal_{split_name}.csv"
    merged.to_csv(manifest_csv, index=False)

    failed_df = res_df[~ok_mask].copy()
    failed_csv = RESULTS_DIR / f"{split_name}_failed_images.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failed_df.to_csv(failed_csv, index=False)

    per_class = {}
    for lbl in [0, 1]:
        sub = res_df[res_df["label"] == lbl]
        n_total = int(len(sub))
        n_ok = int(sub["status"].isin(["downloaded", "cached"]).sum())
        per_class[str(lbl)] = {
            "attempted": n_total,
            "success": n_ok,
            "failed": n_total - n_ok,
            "success_rate": round(n_ok / n_total, 4) if n_total else 0.0,
        }

    per_domain_cat = {}
    for cat, sub in res_df.groupby("domain_category"):
        n_total = int(len(sub))
        n_ok = int(sub["status"].isin(["downloaded", "cached"]).sum())
        per_domain_cat[str(cat)] = {
            "attempted": n_total,
            "success": n_ok,
            "failed": n_total - n_ok,
            "success_rate": round(n_ok / n_total, 4) if n_total else 0.0,
        }

    report = {
        "split": split_name,
        "original_records": int(original_split_rows),
        "records_with_image_url": int(available_url_rows),
        "attempted_records": int(len(df)),
        "successfully_downloaded": int((res_df["status"] == "downloaded").sum()),
        "already_cached": int((res_df["status"] == "cached").sum()),
        "valid_images_total": int(len(merged)),
        "invalid_images": int((res_df["status"] == "invalid_image").sum()),
        "failed_downloads": int(res_df["status"].isin(["failed_http", "failed_network"]).sum()),
        "final_class_distribution": {
            str(int(k)): int(v) for k, v in merged["2_way_label"].value_counts().sort_index().items()
        },
        "per_class_download_stats": per_class,
        "per_domain_category_download_stats": per_domain_cat,
        "manifest_csv": str(manifest_csv),
    }

    return merged, report
