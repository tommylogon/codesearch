"""Evaluate embedding models against labeled retrieval fixtures."""

import json
import time
from pathlib import Path

import numpy as np

from . import config, embedder


def run(suites: dict, models: list[str], instruction: str) -> list[dict]:
    results = []
    for model in models:
        for name, suite in suites.items():
            docs = suite["documents"]
            queries = suite["queries"]
            ids = list(docs)
            texts = list(docs.values())
            if len(ids) < 2 or not queries:
                raise ValueError(f"{name} requires two documents and at least one query")
            labels = [set(query["relevant"]) for query in queries]
            if any(not relevant or not relevant <= docs.keys() or len(relevant) == len(ids)
                   for relevant in labels):
                raise ValueError(f"{name} queries require relevant and irrelevant documents")
            started = time.perf_counter()
            vectors = np.concatenate([
                embedder.embed_texts(texts[i:i + config.EMBED_BATCH], model=model)
                for i in range(0, len(ids), config.EMBED_BATCH)
            ])
            elapsed = time.perf_counter() - started
            if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
                raise ValueError(f"{model} returned invalid document vectors")
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            for mode, prefix in [("symmetric", ""), ("asymmetric", instruction)]:
                if mode == "asymmetric" and not prefix:
                    continue
                recall1, recall5, mrr10, times, positives, negatives = [], [], [], [], [], []
                for query, relevant in zip(queries, labels):
                    prompt = f"{prefix.rstrip()} {query['text']}" if prefix else query["text"]
                    started = time.perf_counter()
                    vector = embedder.embed_texts([prompt], model=model)[0]
                    times.append((time.perf_counter() - started) * 1000)
                    norm = np.linalg.norm(vector)
                    if not np.isfinite(norm) or norm == 0:
                        raise ValueError(f"{model} returned an invalid query vector")
                    scores = vectors @ (vector / norm)
                    ranking = [ids[i] for i in np.argsort(-scores, kind="stable")]
                    recall1.append(len(relevant.intersection(ranking[:1])) / len(relevant))
                    recall5.append(len(relevant.intersection(ranking[:5])) / len(relevant))
                    mrr10.append(next((1 / rank for rank, key in enumerate(ranking[:10], 1)
                                       if key in relevant), 0))
                    for key, score in zip(ids, scores):
                        (positives if key in relevant else negatives).append(score)
                results.append({
                    "model": model, "suite": name, "mode": mode,
                    "recall_at_1": float(np.mean(recall1)), "recall_at_5": float(np.mean(recall5)),
                    "mrr_at_10": float(np.mean(mrr10)), "positive_cosine_mean": float(np.mean(positives)),
                    "negative_cosine_p95": float(np.percentile(negatives, 95)),
                    "query_latency_ms": float(np.mean(times)), "documents_per_second": len(ids) / elapsed,
                    "vector_payload_bytes_per_10000": vectors.shape[1] * 4 * 10_000,
                })
    return results


def write_report(results: list[dict], output: Path) -> None:
    output.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    columns = list(results[0])
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for result in results:
        values = [f"{v:.4f}" if isinstance(v, float) else str(v).replace("|", "\\|").replace("\n", " ")
                  for v in result.values()]
        rows.append("| " + " | ".join(values) + " |")
    output.with_suffix(".md").write_text("\n".join(rows) + "\n", encoding="utf-8")
