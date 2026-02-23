"""Ontología de papa para etiquetado del corpus (manejo de cultivo en LAC)."""
from __future__ import annotations

POTATO_ONTOLOGY_V2 = {
    "id": "potato_ontology_v2",
    "version": "2.0",
    "description": (
        "Ontología plana para temas de papa para etiquetar documentos y chunks "
        "en el RAG (enfocada en manejo de cultivo en LAC)."
    ),
    "domains": {
        "germplasm": {
            "label": "Germoplasma y material genético",
            "tags": [
                "varieties",
                "landraces",
                "wild_relatives",
                "breeding_lines",
                "seed_systems",
            ],
        },
        "phenology": {
            "label": "Fenología y desarrollo del cultivo",
            "tags": [
                "sprouting",
                "vegetative_growth",
                "tuber_initiation",
                "tuber_bulking",
                "maturity",
            ],
        },
        "crop_management": {
            "label": "Manejo del cultivo",
            "tags": [
                "planting",
                "fertilization",
                "irrigation",
                "soil_management",
                "weed_management",
                "crop_protection",
                "harvesting",
                "storage",
            ],
        },
        "pests_and_diseases": {
            "label": "Plagas y enfermedades",
            "tags": [
                "late_blight",
                "early_blight",
                "PVY",
                "PVS",
                "PLRV",
                "bacterial_wilt",
                "soft_rot",
                "potato_tuber_moth",
                "whiteflies",
                "aphids",
                "nematodes",
            ],
        },
        "abiotic_stress": {
            "label": "Estrés abiótico",
            "tags": [
                "drought",
                "frost",
                "heat",
                "salinity",
                "flooding",
                "hail",
            ],
        },
        "value_chain": {
            "label": "Cadena de valor y uso",
            "tags": [
                "fresh_consumption",
                "processing",
                "market_access",
                "value_chain",
                "postharvest_losses",
            ],
        },
        "socioeconomic": {
            "label": "Contexto socioeconómico",
            "tags": [
                "smallholder_systems",
                "food_security",
                "livelihoods",
                "gender",
                "youth",
            ],
        },
    },
}
