"""OE4: Evaluación con LLM como juez."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.oe2_arquitectura.llm_chain import answer_query
from src.oe2_arquitectura.retriever import build_retriever
from src.oe2_arquitectura.tracer import trace_sources
from src.oe4_evaluacion.queries import load_eval_queries


JUDGE_INSTRUCTIONS = """
Eres un evaluador experto (LLM-as-a-Judge) especializado en manejo del cultivo de papa.
Debes evaluar respuestas generadas por un asistente virtual, utilizando SOLO la pregunta
original y el contenido de la propia respuesta.
Evalúa cada respuesta en las siguientes dimensiones, con puntajes enteros de 1 a 5:
- relevancia: Qué tan bien responde a la pregunta planteada.
- exactitud: Qué tan plausible y técnicamente correcta es, considerando buenas prácticas agronómicas generales.
- claridad: Qué tan clara y comprensible es la explicación para un técnico o extensionista.
- utilidad: Qué tan accionables y prácticas son las recomendaciones para el manejo del cultivo de papa.
- global: Evaluación global integrando las dimensiones anteriores.
Devuelve ÚNICAMENTE un objeto JSON con la siguiente estructura:
{
  "relevancia": int entre 1 y 5,
  "exactitud": int entre 1 y 5,
  "claridad": int entre 1 y 5,
  "utilidad": int entre 1 y 5,
  "global": int entre 1 y 5,
  "comentario": "breve comentario justificando la evaluación"
}
No incluyas texto adicional fuera del JSON.
""".strip()


def _count_tokens(text: str) -> int:
    """Cuenta tokens aproximados."""
    import tiktoken
    try:
        enc = tiktoken.encoding_for_model("gpt-4.1-mini")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text, allowed_special=set()))


def judge_single_answer(
    question: str,
    answer: str,
    openai_client: Any,
    model: str = "gpt-4.1",
) -> dict[str, Any]:
    """Evalúa una respuesta con LLM-as-a-Judge. Retorna dict con puntajes."""
    user_content = (
        f"Instrucciones de evaluación:\n{JUDGE_INSTRUCTIONS}\n\n"
        f"Pregunta original:\n{question}\n\n"
        f"Respuesta generada por el asistente:\n{answer}\n\n"
        "Recuerda: responde SOLO con el objeto JSON."
    )
    messages = [
        {"role": "system", "content": "Eres un LLM-as-a-Judge riguroso y consistente."},
        {"role": "user", "content": user_content},
    ]
    completion = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
    )
    raw_text = (completion.choices[0].message.content or "").strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(raw_text[start : end + 1])
        else:
            data = {
                "relevancia": None,
                "exactitud": None,
                "claridad": None,
                "utilidad": None,
                "global": None,
                "comentario": f"No se pudo parsear JSON. Texto: {raw_text[:200]}",
            }

    for key in ["relevancia", "exactitud", "claridad", "utilidad", "global", "comentario"]:
        data.setdefault(key, None)
    return data


def run_evaluation(
    cfg: dict[str, Any],
    paths: Any,
    output: Path | str | None = None,
) -> None:
    """
    Ejecuta evaluación: carga consultas -> respuestas del asistente -> LLM juez.
    Genera CSV con puntuaciones.
    """
    import pandas as pd

    oe4_cfg = cfg.get("oe4", {})
    queries_file = oe4_cfg.get("queries_file", "configs/eval_queries.example.yaml")
    judge_model = oe4_cfg.get("judge_model", "gpt-4.1")
    output_csv = oe4_cfg.get("output_csv", "outputs/oe4/eval_resultados_juez.csv")

    if output:
        output_path = Path(output)
    else:
        output_path = paths.root / output_csv

    output_path.parent.mkdir(parents=True, exist_ok=True)

    queries = load_eval_queries(
        config_path=queries_file,
        root=paths.root,
    )
    if not queries:
        print("No hay consultas de evaluación.")
        return

    collection, openai_client, _ = build_retriever(
        cfg=cfg,
        root=paths.root,
        vectorstore_path=paths.vectorstore_dir,
    )

    # Generar respuestas del sistema
    system_rows = []
    for row in tqdm(queries, desc="Generando respuestas"):
        q_id = row.get("question_id", 0)
        question = row.get("question", "")
        categoria = row.get("categoria", "")
        estrato = row.get("estrato", "")
        if not question:
            continue

        resp = answer_query(question, collection, openai_client, cfg)
        sources = trace_sources(resp)
        used_ids = ";".join(sorted({s.get("doc_id", "") for s in sources if s.get("doc_id")}))

        system_rows.append({
            "question_id": q_id,
            "question": question,
            "categoria": categoria,
            "estrato": estrato,
            "system_answer": resp["answer"],
            "context_tokens": _count_tokens(resp["context_text"]),
            "used_doc_ids": used_ids,
        })

    df_system = pd.DataFrame(system_rows)

    # Evaluar con LLM juez
    judge_rows = []
    for _, row in tqdm(df_system.iterrows(), total=len(df_system), desc="Evaluando con LLM juez"):
        eval_dict = judge_single_answer(
            row["question"],
            row["system_answer"],
            openai_client,
            model=judge_model,
        )
        judge_rows.append({
            "question_id": row["question_id"],
            "question": row["question"],
            "categoria": row["categoria"],
            "estrato": row.get("estrato", ""),
            "system_answer": row["system_answer"],
            "relevancia": eval_dict.get("relevancia"),
            "exactitud": eval_dict.get("exactitud"),
            "claridad": eval_dict.get("claridad"),
            "utilidad": eval_dict.get("utilidad"),
            "global": eval_dict.get("global"),
            "comentario_juez": eval_dict.get("comentario"),
            "used_doc_ids": row.get("used_doc_ids", ""),
        })

    df_judge = pd.DataFrame(judge_rows)
    df_judge.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Resultados guardados en: {output_path}")

    # Resumen
    from src.oe4_evaluacion.metrics import compute_metrics, compute_metrics_by_estrato
    metrics = compute_metrics(judge_rows)
    print("\nPromedios globales por métrica:")
    for k, v in metrics.items():
        if v is not None:
            print(f"  - {k}: {v:.2f}")
    metrics_by_estrato = compute_metrics_by_estrato(judge_rows)
    if metrics_by_estrato:
        print("\nPromedios por estrato (P, G, E, M):")
        for estrato, m in sorted(metrics_by_estrato.items()):
            vals = [f"{k}={v:.2f}" for k, v in m.items() if v is not None]
            if vals:
                print(f"  {estrato}: {', '.join(vals)}")
