#!/usr/bin/env python3
"""Genera el diagrama C4 nivel contenedores (OE2) como PDF vectorial."""
from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

# Configuración
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["pdf.fonttype"] = 42  # TrueType en PDF para texto editable

fig, ax = plt.subplots(1, 1, figsize=(10, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.set_aspect("equal")
ax.axis("off")

# Colores
BOX_COLOR = "white"
EDGE_COLOR = "black"
ARROW_COLOR = "black"

def draw_box(ax, x, y, w, h, label, sublabel=""):
    """Dibuja un rectángulo con etiqueta."""
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                          facecolor=BOX_COLOR, edgecolor=EDGE_COLOR, linewidth=1.5)
    ax.add_patch(rect)
    if sublabel:
        ax.text(x + w/2, y + h/2 + 0.15, label, ha="center", va="center", fontweight="bold")
        ax.text(x + w/2, y + h/2 - 0.15, sublabel, ha="center", va="center", fontsize=9)
    else:
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontweight="bold")

def draw_arrow(ax, start, end, label=""):
    """Dibuja flecha con etiqueta opcional."""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="->", color=ARROW_COLOR, lw=1.2))
    if label:
        mid = ((start[0] + end[0])/2, (start[1] + end[1])/2)
        ax.text(mid[0], mid[1], label, fontsize=8, ha="center", va="bottom")

# Posiciones (x, y, width, height)
# Fila superior: Usuario
usuario = (4.25, 6.2, 1.5, 0.6)
# Fila media: Retriever, LLM Chain, Tracer
retriever = (0.5, 3.8, 2.2, 1.4)
llm_chain = (3.9, 3.8, 2.2, 1.4)
tracer = (7.3, 3.8, 2.2, 1.4)
# Fila inferior: ChromaDB, OpenAI
chromadb = (1.5, 1.2, 2.0, 1.0)
openai = (6.5, 1.2, 2.0, 1.0)

# Dibujar cajas
draw_box(ax, *usuario, "Usuario", "")
draw_box(ax, *retriever, "Retriever", "Recuperación semántica")
draw_box(ax, *llm_chain, "LLM Chain", "Contexto + Prompt + Generación")
draw_box(ax, *tracer, "Tracer", "Trazabilidad fuentes")
draw_box(ax, *chromadb, "ChromaDB", "Vector Store")
draw_box(ax, *openai, "OpenAI", "Embeddings + LLM")

# Centros para flechas
def center(box):
    return (box[0] + box[2]/2, box[1] + box[3]/2)

u_c = center(usuario)
r_c = center(retriever)
l_c = center(llm_chain)
t_c = center(tracer)
c_c = center(chromadb)
o_c = center(openai)

# Flechas
# Usuario -> Retriever (consulta)
draw_arrow(ax, (u_c[0], u_c[1]-0.3), (r_c[0]+0.5, r_c[1]+0.7), "consulta")
# Retriever -> ChromaDB (query)
draw_arrow(ax, (r_c[0], r_c[1]-0.7), (c_c[0], c_c[1]+0.5), "query")
# Retriever -> OpenAI (embedding)
draw_arrow(ax, (r_c[0]+0.6, r_c[1]-0.5), (o_c[0]-0.6, o_c[1]+0.5), "embedding")
# Retriever -> LLM Chain (documentos)
draw_arrow(ax, (r_c[0]+1.1, r_c[1]), (l_c[0]-1.1, l_c[1]), "documentos")
# LLM Chain -> OpenAI (completion)
draw_arrow(ax, (l_c[0], l_c[1]-0.7), (o_c[0], o_c[1]+0.5), "completion")
# LLM Chain -> Tracer (resultado)
draw_arrow(ax, (l_c[0]+1.1, l_c[1]), (t_c[0]-1.1, t_c[1]), "resultado")
# Tracer -> Usuario (respuesta, fuentes)
draw_arrow(ax, (t_c[0], t_c[1]+0.7), (u_c[0], u_c[1]-0.3), "respuesta, fuentes")

plt.tight_layout()
from pathlib import Path
root = Path(__file__).resolve().parent.parent
out_path = root / "docs" / "figuras" / "c4_oe2_contenedores.pdf"
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, format="pdf", bbox_inches="tight")
print(f"Diagrama guardado en: {out_path}")
plt.close()
