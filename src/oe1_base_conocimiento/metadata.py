"""OE1: Obtención de metadata desde CGSpace (discover/search)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.common.paths import abs_path
from src.oe1_base_conocimiento.cgspace_client import CGSpaceClient

logger = logging.getLogger(__name__)

# Criterios del reporte: Región Andina + Centroamérica, 2000-2025
SEARCH_QUERY = (
    '(Peru OR Bolivia OR Ecuador OR Colombia OR Panama OR "Costa Rica" '
    'OR Chile OR Venezuela) AND ("International Potato Center" OR CIP)'
)
ITEM_TYPES = [
    "Journal Article",
    "Report",
    "Conference Paper",
    "Brief",
    "Manual",
    "Working Paper",
    "Book Chapter",
    "Book",
    "Training Material",
]
COMMON_FACETS = {
    "f.dateIssued": "[2000 TO 2026],equals",
    "f.accessRights": "Open Access,equals",
    "f.subject": "potatoes,equals",
}
PAGE_SIZE = 100


def _extract_metadata_dict(item_json: dict[str, Any]) -> dict[str, Any]:
    """Normaliza metadata DSpace a dict."""
    md = item_json.get("metadata", {})
    if isinstance(md, dict):
        return md
    if isinstance(md, list):
        out: dict[str, list] = {}
        for m in md:
            key = m.get("key")
            val = m.get("value")
            if not key:
                continue
            out.setdefault(key, []).append({"value": val})
        return out
    return {}


def _values_for(md_dict: dict[str, Any], keys: list[str]) -> list[str]:
    out = []
    for k in keys:
        entries = md_dict.get(k, [])
        if not isinstance(entries, list):
            continue
        for e in entries:
            v = (e or {}).get("value")
            if v:
                out.append(str(v))
    return out


def _first_or_none(lst: list[str]) -> str:
    return lst[0] if lst else ""


def run_metadata(cfg: dict[str, Any], root: Path, outputs_dir: Path) -> None:
    """
    Obtiene metadata desde CGSpace discover/search y guarda metadata.csv.
    Criterios: acceso abierto, papa, países Región Andina + Centroamérica, 2000-2026.
    """
    download_cfg = cfg.get("download", {})
    user_agent = download_cfg.get("user_agent", "asistente_papa/0.1")
    timeout = download_cfg.get("timeout_sec", 60)

    oe1_cfg = cfg.get("oe1", {})
    metadata_csv = abs_path(root, oe1_cfg.get("metadata_csv", "outputs/oe1/metadata.csv"))
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    client = CGSpaceClient(user_agent=user_agent, timeout=timeout)
    items_by_uuid: dict[str, dict[str, Any]] = {}

    for itype in tqdm(ITEM_TYPES, desc="Metadata por tipo"):
        page = 0
        while True:
            data = client.discover_search(
                query=SEARCH_QUERY,
                facets=COMMON_FACETS,
                item_type=itype,
                page=page,
                size=PAGE_SIZE,
            )
            items = CGSpaceClient.extract_indexable_objects(data)
            if not items:
                break
            for item in items:
                uuid_val = item.get("uuid")
                if uuid_val:
                    items_by_uuid[str(uuid_val)] = item
            sr = data.get("_embedded", {}).get("searchResult", {})
            page_info = sr.get("page", {})
            total_pages = page_info.get("totalPages", 1)
            if page + 1 >= total_pages:
                break
            page += 1

    rows = []
    for uuid_val, idx_item in items_by_uuid.items():
        md = _extract_metadata_dict(idx_item)

        title = _first_or_none(_values_for(md, ["dc.title", "dcterms.title"]))
        authors = _values_for(md, ["dc.contributor.author", "dc.creator", "dcterms.creator"])
        date_issued = _first_or_none(_values_for(md, ["dc.date.issued", "dcterms.issued"]))
        item_type = _first_or_none(_values_for(md, ["itemtype", "dspace.entity.type", "dc.type"]))
        countries = _values_for(md, ["cg.coverage.country", "country"])
        handle = _first_or_none(_values_for(md, ["dc.identifier.uri", "dcterms.identifier"]))

        metadata_cfg = cfg.get("metadata", {})
        fetch_doi = metadata_cfg.get("fetch_doi", False)
        doi = client.get_doi_for_item(uuid_val) or "" if fetch_doi else ""

        rows.append({
            "uuid": uuid_val,
            "title": title,
            "authors": "; ".join(authors) if authors else "",
            "date_issued": date_issued,
            "type": item_type,
            "countries": "; ".join(countries) if countries else "",
            "handle_or_uri": handle,
            "doi": doi,
        })

    df = pd.DataFrame(rows)
    df.to_csv(metadata_csv, index=False, encoding="utf-8")
    logger.info("metadata.csv guardado: %s (%d filas)", metadata_csv, len(df))
