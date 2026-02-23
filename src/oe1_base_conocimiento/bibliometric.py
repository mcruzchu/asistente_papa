"""OE1: Análisis bibliométrico del corpus de papa."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.paths import abs_path
from src.oe1_base_conocimiento.ontology import POTATO_ONTOLOGY_V2


def _extract_year(date_val: Any) -> int | None:
    """Extrae año numérico de date_issued (ej. 2015-12-06, 2020-06, 2012)."""
    if pd.isna(date_val):
        return None
    s = str(date_val).strip()
    m = re.search(r"(\d{4})", s)
    return int(m.group(1)) if m else None


def _split_authors(authors_str: str) -> list[str]:
    """Separa autores por ; (formato: 'Apellido, N.; Apellido2, N.2')."""
    if pd.isna(authors_str) or not str(authors_str).strip():
        return []
    s = str(authors_str).strip()
    parts = re.split(r"\s*;\s*", s)
    return [p.strip() for p in parts if p.strip()]


def _split_countries(countries_str: str) -> list[str]:
    """Separa países por ; (formato: 'Peru; Bolivia; Ecuador')."""
    if pd.isna(countries_str) or not str(countries_str).strip():
        return []
    s = str(countries_str).strip()
    parts = re.split(r"\s*;\s*", s)
    return [p.strip() for p in parts if p.strip()]


def run_bibliometric(
    cfg: dict[str, Any],
    root: Path,
    outputs_dir: Path,
) -> None:
    """
    Ejecuta análisis bibliométrico sobre metadata.csv.
    - Extrae año, prepara texto para etiquetado
    - Etiqueta con ontología de papa
    - Genera estadísticas y gráficos
    """
    root = Path(root)
    outputs_dir = Path(outputs_dir)
    oe1_cfg = cfg.get("oe1", {})
    metadata_csv = abs_path(root, oe1_cfg.get("metadata_csv", "outputs/oe1/metadata.csv"))
    corpus_index_csv = abs_path(root, oe1_cfg.get("corpus_index_csv", "outputs/oe1/corpus_index.csv"))

    bib_dir = outputs_dir / "bibliometria"
    bib_dir.mkdir(parents=True, exist_ok=True)

    if not metadata_csv.exists():
        raise FileNotFoundError(f"No existe metadata: {metadata_csv}")
    if not corpus_index_csv.exists():
        raise FileNotFoundError(f"No existe corpus_index: {corpus_index_csv}")

    df = pd.read_csv(metadata_csv, encoding="utf-8")
    corpus_df = pd.read_csv(corpus_index_csv, encoding="utf-8")

    # Filtrar solo documentos con PDF descargado
    has_pdf_mask = corpus_df["has_pdf"].astype(str).str.lower().isin(("true", "1"))
    uuids_with_pdf: list[str] = corpus_df.loc[has_pdf_mask, "uuid"].astype(str).tolist()
    df = df.loc[df["uuid"].astype(str).isin(uuids_with_pdf)].copy()
    df["title_norm"] = df["title"].fillna("").astype(str).str.strip()
    df["authors_raw"] = df["authors"].fillna("").astype(str)
    countries_col = df["countries"] if "countries" in df.columns else pd.Series([""] * len(df), index=df.index)
    df["countries_raw"] = countries_col.fillna("").astype(str)
    df["year"] = df["date_issued"].apply(_extract_year)

    # Texto para etiquetado: título + autores + países (lowercase para matching)
    def _text_for_tagging(row: pd.Series) -> str:
        parts = []
        if row.get("title_norm"):
            parts.append(str(row["title_norm"]).lower())
        if row.get("authors_raw"):
            parts.append(str(row["authors_raw"]).lower())
        if row.get("countries_raw"):
            parts.append(str(row["countries_raw"]).lower())
        return " ".join(parts)

    df["text_for_tagging"] = df.apply(_text_for_tagging, axis=1)

    # Ontología
    ontology = POTATO_ONTOLOGY_V2
    onto_rows = []
    for domain_id, info in ontology["domains"].items():
        label = info.get("label", domain_id)
        for tag in info.get("tags", []):
            onto_rows.append({"domain_id": domain_id, "domain_label": label, "tag": tag})
    onto_df = pd.DataFrame(onto_rows)
    tag_to_domain = {r["tag"]: r["domain_id"] for _, r in onto_df.iterrows()}
    all_tags = list(tag_to_domain.keys())

    def find_tags_in_text(text: str) -> list[str]:
        text_str = str(text) if text is not None else ""
        found: list[str] = []
        for tag in all_tags:
            pattern = str(tag).replace("_", " ")
            if pattern in text_str:
                found.append(str(tag))
        return list(set(found))

    df["tags_found"] = df["text_for_tagging"].apply(find_tags_in_text)

    def tags_to_domains(tag_list: list[str]) -> set[str]:
        return {
            str(tag_to_domain.get(t, ""))
            for t in tag_list
            if (tag_to_domain.get(t, "") or "") != ""
        }

    df["domains_found"] = df["tags_found"].apply(tags_to_domains)

    # --- Publicaciones por año ---
    df_year = df[df["year"].notna()]
    pubs_per_year = (
        df_year.groupby("year", as_index=False)["title_norm"]
        .count()
        .rename(columns={"title_norm": "n_pubs"})  # type: ignore[arg-type]
    )
    pubs_per_year = pubs_per_year.sort_values("year")
    pubs_per_year.to_excel(bib_dir / "pubs_por_ano.xlsx", index=False)

    # Inicializar DataFrames para gráficos (evitar "possibly unbound")
    pubs_by_domain: pd.DataFrame = pd.DataFrame()
    pubs_by_tag: pd.DataFrame = pd.DataFrame()
    pubs_by_country: pd.DataFrame = pd.DataFrame()
    pubs_by_type: pd.DataFrame = pd.DataFrame()

    # --- Publicaciones por país ---
    country_rows = []
    for _, row in df.iterrows():
        for country in _split_countries(str(row["countries_raw"])):
            if country:
                country_rows.append({"country": country, "title_norm": row["title_norm"]})
    country_df = pd.DataFrame(country_rows)
    if not country_df.empty:
        pubs_by_country = (
            country_df.groupby("country", as_index=False)["title_norm"]
            .count()
            .rename(columns={"title_norm": "n_pubs"})  # type: ignore[arg-type]
            .sort_values("n_pubs", ascending=False)
        )
        pubs_by_country.to_excel(bib_dir / "pubs_por_pais.xlsx", index=False)

    # --- Publicaciones por tipo de documento ---
    type_col = df["type"] if "type" in df.columns else pd.Series([""] * len(df), index=df.index)
    df["type_norm"] = type_col.fillna("").astype(str).str.strip()
    df_type: pd.DataFrame = df[df["type_norm"] != ""]
    if not df_type.empty:
        pubs_by_type = (
            df_type.groupby("type_norm", as_index=False)["title_norm"]
            .count()
            .rename(columns={"title_norm": "n_pubs", "type_norm": "tipo"})  # type: ignore[arg-type]
            .sort_values("n_pubs", ascending=False)
        )
        pubs_by_type.to_excel(bib_dir / "pubs_por_tipo.xlsx", index=False)

    # --- Publicaciones por autor ---
    rows_author = []
    for _, row in df.iterrows():
        for author in _split_authors(str(row["authors_raw"])):
            if author:
                rows_author.append({"author": author, "title_norm": row["title_norm"]})
    authors_df = pd.DataFrame(rows_author)
    if not authors_df.empty:
        pubs_by_author = (
            authors_df.groupby("author", as_index=False)["title_norm"]
            .count()
            .rename(columns={"title_norm": "n_pubs"})  # type: ignore[arg-type]
            .sort_values("n_pubs", ascending=False)
        )
        pubs_by_author.to_excel(bib_dir / "pubs_por_autor.xlsx", index=False)

    # --- Publicaciones por dominio ontológico ---
    domain_rows = []
    for _, row in df.iterrows():
        for dom in row["domains_found"]:
            if dom:
                domain_rows.append({"domain_id": dom, "title_norm": row["title_norm"]})
    domain_df = pd.DataFrame(domain_rows)
    if not domain_df.empty:
        pubs_by_domain = (
            domain_df.groupby("domain_id", as_index=False)["title_norm"]
            .count()
            .rename(columns={"title_norm": "n_pubs"})  # type: ignore[arg-type]
        )
        pubs_by_domain = pubs_by_domain.merge(
            onto_df[["domain_id", "domain_label"]].drop_duplicates(),
            on="domain_id",
            how="left",
        )
        pubs_by_domain = pubs_by_domain.sort_values("n_pubs", ascending=True)
        pubs_by_domain.to_excel(bib_dir / "pubs_por_dominio_ontologia.xlsx", index=False)

    # --- Publicaciones por tag ontológico ---
    tag_rows = []
    for _, row in df.iterrows():
        for t in row["tags_found"]:
            tag_rows.append({"tag": t, "title_norm": row["title_norm"]})
    tags_df = pd.DataFrame(tag_rows)
    if not tags_df.empty:
        pubs_by_tag = (
            tags_df.groupby("tag", as_index=False)["title_norm"]
            .count()
            .rename(columns={"title_norm": "n_pubs"})  # type: ignore[arg-type]
            .sort_values("n_pubs", ascending=False)
        )
        pubs_by_tag.to_excel(bib_dir / "pubs_por_tag_ontologia.xlsx", index=False)

    # --- Gráficos ---
    import matplotlib  # type: ignore[import-untyped]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 120

    if not pubs_per_year.empty:
        plt.figure()
        plt.plot(pubs_per_year["year"], pubs_per_year["n_pubs"], marker="o")
        plt.xlabel("Año de publicación")
        plt.ylabel("Número de publicaciones")
        plt.title("Publicaciones de papa CIP-LAC por año (documentos con PDF)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(bib_dir / "pubs_por_ano.png", dpi=120, bbox_inches="tight")
        plt.close()

    if not domain_df.empty:
        pubs_by_domain_plot = pubs_by_domain.sort_values("n_pubs", ascending=True)
        plt.figure()
        plt.barh(pubs_by_domain_plot["domain_label"], pubs_by_domain_plot["n_pubs"])
        plt.xlabel("Número de publicaciones")
        plt.ylabel("Dominio ontológico")
        plt.title("Publicaciones por dominio de la ontología")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(bib_dir / "pubs_por_dominio_ontologia.png", dpi=120, bbox_inches="tight")
        plt.close()

    if not tags_df.empty:
        top_tags = pubs_by_tag.head(20)
        plt.figure()
        plt.barh(top_tags["tag"], top_tags["n_pubs"])
        plt.xlabel("Número de publicaciones")
        plt.ylabel("Tag ontológico")
        plt.title("Tags más frecuentes en el corpus (top 20)")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(bib_dir / "pubs_por_tag_ontologia.png", dpi=120, bbox_inches="tight")
        plt.close()

    if not country_df.empty:
        top_countries = pubs_by_country.head(15)
        plt.figure()
        plt.barh(top_countries["country"], top_countries["n_pubs"])
        plt.xlabel("Número de publicaciones")
        plt.ylabel("País")
        plt.title("Publicaciones por país (top 15)")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(bib_dir / "pubs_por_pais.png", dpi=120, bbox_inches="tight")
        plt.close()

    if not df_type.empty and not pubs_by_type.empty:
        plt.figure()
        plt.barh(pubs_by_type["tipo"], pubs_by_type["n_pubs"])
        plt.xlabel("Número de publicaciones")
        plt.ylabel("Tipo de documento")
        plt.title("Publicaciones por tipo de documento")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(bib_dir / "pubs_por_tipo.png", dpi=120, bbox_inches="tight")
        plt.close()

    # --- Corpus enriquecido ---
    df_export: pd.DataFrame = df.copy()
    df_export["tags_found_str"] = df_export["tags_found"].apply(
        lambda x: "; ".join(sorted(x)) if isinstance(x, list) else ""
    )
    df_export["domains_found_str"] = df_export["domains_found"].apply(
        lambda x: "; ".join(sorted(x)) if isinstance(x, set) else ""
    )
    cols_export = [
        "uuid", "title", "authors", "date_issued", "year", "type", "countries",
        "handle_or_uri", "doi", "tags_found_str", "domains_found_str",
    ]
    cols_export = [c for c in cols_export if c in df_export.columns]
    df_export[cols_export].to_excel(
        bib_dir / "corpus_enriquecido_ontologia.xlsx",
        index=False,
    )

    print(f"Bibliometría: {bib_dir}")
    print(f"  - pubs_por_ano.xlsx / .png")
    print(f"  - pubs_por_autor.xlsx")
    print(f"  - pubs_por_pais.xlsx / .png")
    print(f"  - pubs_por_tipo.xlsx / .png")
    print(f"  - pubs_por_dominio_ontologia.xlsx / .png")
    print(f"  - pubs_por_tag_ontologia.xlsx / .png")
    print(f"  - corpus_enriquecido_ontologia.xlsx")
    print(f"Total documentos (con PDF): {len(df)}")
