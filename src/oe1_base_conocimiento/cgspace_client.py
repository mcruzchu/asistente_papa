"""Cliente REST para CGSpace (DSpace 7). Descubrimiento, items, bundles y bitstreams."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class CGSpaceClient:
    """
    Cliente para la API REST de CGSpace (DSpace 7).
    Usa discover/search, items, bundles y bitstreams sin scraping HTML.
    """

    def __init__(
        self,
        base_url: str = "https://cgspace.cgiar.org",
        user_agent: str = "asistente_papa/1.0",
        timeout: int = 60,
        delay_sec: float = 1.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.delay_sec = delay_sec
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})
        retry = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503],
        )
        self._session.mount("https://", HTTPAdapter(max_retries=retry))

    def _url(self, path: str) -> str:
        path = path.lstrip("/")
        return f"{self.base_url}/server/api/{path}"

    def discover_search(
        self,
        query: str,
        facets: dict[str, str],
        item_type: str,
        page: int = 0,
        size: int = 100,
    ) -> dict[str, Any]:
        """
        Busca en discover/search/objects.
        Devuelve el JSON completo de la respuesta.
        """
        params: list[tuple[str, str]] = [
            ("query", query),
            ("page", str(page)),
            ("size", str(size)),
            ("dsoType", "item"),
            ("configuration", "default"),
            ("f.itemtype", f"{item_type},equals"),
        ]
        for k, v in facets.items():
            params.append((k, v))

        r = self._session.get(
            self._url("discover/search/objects"),
            params=params,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    @staticmethod
    def extract_indexable_objects(search_json: dict[str, Any]) -> list[dict[str, Any]]:
        """Extrae la lista de indexableObject desde la respuesta de discover."""
        objs = (
            search_json.get("_embedded", {})
            .get("searchResult", {})
            .get("_embedded", {})
            .get("objects", [])
            or []
        )
        items = []
        for obj in objs:
            idx = obj.get("_embedded", {}).get("indexableObject")
            if idx:
                items.append(idx)
        return items

    def get_item_bundles(self, uuid: str) -> dict[str, Any] | None:
        """
        GET /api/core/items/{uuid}/bundles
        Devuelve los bundles del item (ORIGINAL, THUMBNAIL, etc.).
        """
        try:
            r = self._session.get(
                self._url(f"core/items/{uuid}/bundles"),
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            return None

    def get_pdf_url_from_bundles(self, bundles_data: dict[str, Any]) -> str | None:
        """
        Extrae la URL de descarga del PDF principal desde la respuesta de bundles.
        Busca el bundle ORIGINAL y el primer bitstream PDF.
        """
        bundles = bundles_data.get("_embedded", {}).get("bundles", [])
        for bundle in bundles:
            if bundle.get("name") != "ORIGINAL":
                continue
            bitstreams = bundle.get("_embedded", {}).get("bitstreams", [])
            for bs in bitstreams:
                name = (bs.get("name") or "").lower()
                fmt = str(
                    (bs.get("metadata", {}).get("dc.format", [{}]) or [{}])[0].get("value", "")
                ).lower()
                if name.endswith(".pdf") or "application/pdf" in fmt:
                    content_link = (
                        bs.get("_links", {}).get("content", {}).get("href")
                        or bs.get("_links", {}).get("content", {}).get("href")
                    )
                    if content_link:
                        return content_link
            if bitstreams:
                first = bitstreams[0]
                content_link = first.get("_links", {}).get("content", {}).get("href")
                if content_link:
                    return content_link
        return None

    def get_pdf_url_for_item(self, uuid: str) -> str | None:
        """
        Obtiene la URL de descarga del PDF para un item (vía API, sin scraping).
        """
        bundles = self.get_item_bundles(uuid)
        if not bundles:
            return None
        url = self.get_pdf_url_from_bundles(bundles)
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return url

    def download_pdf(self, url: str, dest_path: Path) -> bool:
        """Descarga un PDF desde url a dest_path. Devuelve True si OK."""
        dest_path = Path(dest_path)
        if dest_path.exists():
            return True
        try:
            with self._session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with dest_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            return True
        except Exception:
            return False

    def get_item_metadata(self, uuid: str) -> dict[str, Any] | None:
        """GET /api/core/items/{uuid} - metadata completo."""
        try:
            r = self._session.get(
                self._url(f"core/items/{uuid}"),
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            return None

    def get_doi_for_item(self, uuid: str) -> str | None:
        """Obtiene el DOI del item vía API (metadata o identifiers)."""
        data = self.get_item_metadata(uuid)
        if not data:
            return None
        return self._extract_doi_from_metadata(data.get("metadata", {}))

    @staticmethod
    def _extract_doi_from_metadata(md: dict[str, Any]) -> str | None:
        """Extrae DOI de metadata en formato DSpace."""
        if not isinstance(md, dict):
            return None
        for k, entries in md.items():
            if "doi" not in k.lower():
                continue
            if isinstance(entries, list):
                for e in entries:
                    v = (e or {}).get("value")
                    if isinstance(v, str) and v.strip().startswith("10."):
                        return v.strip()
            elif isinstance(entries, dict):
                v = entries.get("value")
                if isinstance(v, str) and v.strip().startswith("10."):
                    return v.strip()
        for entries in md.values():
            if isinstance(entries, list):
                for e in entries:
                    v = (e or {}).get("value")
                    if isinstance(v, str) and v.strip().startswith("10."):
                        return v.strip()
        return None
