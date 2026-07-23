#!/usr/bin/env python3
"""Compare exact cosine retrieval over codebase-memory vectors with TurboVec.

The benchmark reads an existing codebase-memory SQLite database in read-only
mode. It reuses the exact node and token vectors produced by the semantic
pipeline, so the comparison isolates vector indexing and retrieval.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from turbovec import IdMapIndex


VECTOR_DIM = 768
INT8_SCALE = 127.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare exact int8 vector search with TurboVec on a CBM database."
    )
    parser.add_argument("database", type=Path, help="Path to an indexed codebase-memory .db file")
    parser.add_argument("--project", help="Project name; defaults to the largest vector collection")
    parser.add_argument("--queries", type=int, default=100, help="Deterministic token queries")
    parser.add_argument("--k", type=int, default=10, help="Nearest neighbours per query")
    parser.add_argument("--bits", type=int, choices=(2, 4), default=4, help="TurboVec bit width")
    parser.add_argument("--seed", type=int, default=20260723, help="Deterministic query seed")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    parser.add_argument(
        "--keep-index", type=Path, help="Persist the generated TurboVec index at this path"
    )
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[position]


def open_readonly(path: Path) -> sqlite3.Connection:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"database not found: {resolved}")
    return sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)


def select_project(conn: sqlite3.Connection, requested: str | None) -> tuple[str, int]:
    rows = conn.execute(
        "SELECT project, count(*) FROM node_vectors GROUP BY project ORDER BY count(*) DESC"
    ).fetchall()
    if not rows:
        raise RuntimeError("database contains no node_vectors")
    if requested:
        for name, count in rows:
            if name == requested:
                return str(name), int(count)
        available = ", ".join(str(row[0]) for row in rows)
        raise ValueError(f"project {requested!r} not found; available: {available}")
    return str(rows[0][0]), int(rows[0][1])


def decode_int8(blob: bytes) -> np.ndarray:
    vector = np.frombuffer(blob, dtype=np.int8)
    if vector.size != VECTOR_DIM:
        raise ValueError(f"unexpected vector dimension: {vector.size}, expected {VECTOR_DIM}")
    result = vector.astype(np.float32) / INT8_SCALE
    norm = float(np.linalg.norm(result))
    if norm > 0.0:
        result /= norm
    return result


def load_nodes(
    conn: sqlite3.Connection, project: str
) -> tuple[np.ndarray, np.ndarray, int]:
    rows = conn.execute(
        """
        SELECT v.node_id, v.vector
        FROM node_vectors v
        INNER JOIN nodes n ON n.id = v.node_id
        WHERE v.project = ?
          AND n.label IN ('Function', 'Method', 'Class')
        ORDER BY v.node_id
        """,
        (project,),
    ).fetchall()
    if not rows:
        raise RuntimeError(f"project {project!r} has no searchable node vectors")
    ids = np.asarray([row[0] for row in rows], dtype=np.uint64)
    vectors = np.stack([decode_int8(row[1]) for row in rows])
    return ids, np.ascontiguousarray(vectors, dtype=np.float32), len(rows)


def load_queries(
    conn: sqlite3.Connection, project: str, count: int, seed: int
) -> list[tuple[str, np.ndarray]]:
    if count <= 0:
        raise ValueError("--queries must be positive")
    rows = conn.execute(
        """
        SELECT token, vector
        FROM token_vectors
        WHERE project = ?
        ORDER BY idf DESC, token ASC
        """,
        (project,),
    ).fetchall()
    candidates: list[tuple[str, np.ndarray]] = []
    for token, blob in rows:
        vector = decode_int8(blob)
        if np.any(vector):
            candidates.append((str(token), vector))
    if not candidates:
        raise RuntimeError(f"project {project!r} has no usable token vectors")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    return [candidates[int(index)] for index in chosen]


def exact_search(matrix: np.ndarray, ids: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    scores = matrix @ query
    take = min(k, scores.size)
    partition = np.argpartition(scores, -take)[-take:]
    ordered = partition[np.argsort(scores[partition])[::-1]]
    return ids[ordered]


def turbovec_search(index: IdMapIndex, query: np.ndarray, k: int) -> np.ndarray:
    batch = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
    _, result_ids = index.search(batch, k=k)
    return np.asarray(result_ids, dtype=np.uint64).reshape(-1)


def write_and_validate_index(
    index: IdMapIndex, path: Path, query: np.ndarray, k: int
) -> int:
    index.write(str(path))
    loaded = IdMapIndex.load(str(path))
    expected = turbovec_search(index, query, k)
    actual = turbovec_search(loaded, query, k)
    if not np.array_equal(expected, actual):
        raise RuntimeError("persisted TurboVec index changed the validation query result")
    return path.stat().st_size


def benchmark(
    database: Path,
    project: str | None,
    query_count: int,
    k: int,
    bits: int,
    seed: int,
    keep_index: Path | None,
) -> dict[str, Any]:
    if k <= 0:
        raise ValueError("--k must be positive")
    with open_readonly(database) as conn:
        selected_project, stored_count = select_project(conn, project)
        ids, vectors, searchable_count = load_nodes(conn, selected_project)
        queries = load_queries(conn, selected_project, query_count, seed)
    search_k = min(k, searchable_count)

    started = time.perf_counter()
    index = IdMapIndex(dim=VECTOR_DIM, bit_width=bits)
    index.add_with_ids(vectors, ids)
    build_seconds = time.perf_counter() - started

    exact_latencies_ms: list[float] = []
    turbovec_latencies_ms: list[float] = []
    recalls: list[float] = []
    query_rows: list[dict[str, Any]] = []

    # Warm both paths before measurement.
    exact_search(vectors, ids, queries[0][1], search_k)
    turbovec_search(index, queries[0][1], search_k)

    for token, query in queries:
        started = time.perf_counter()
        expected = exact_search(vectors, ids, query, search_k)
        exact_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        actual = turbovec_search(index, query, search_k)
        turbovec_ms = (time.perf_counter() - started) * 1000.0

        expected_set = {int(value) for value in expected}
        actual_set = {int(value) for value in actual[: len(expected)]}
        recall = len(expected_set & actual_set) / max(1, len(expected_set))

        exact_latencies_ms.append(exact_ms)
        turbovec_latencies_ms.append(turbovec_ms)
        recalls.append(recall)
        query_rows.append(
            {
                "token": token,
                "recall_at_k": round(recall, 6),
                "exact_ms": round(exact_ms, 6),
                "turbovec_ms": round(turbovec_ms, 6),
            }
        )

    if keep_index:
        index_path = keep_index.resolve()
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_bytes = write_and_validate_index(
            index, index_path, queries[0][1], search_k
        )
        index_location = str(index_path)
    else:
        with tempfile.TemporaryDirectory(prefix="cbm-turbovec-") as tmp:
            index_path = Path(tmp) / "benchmark.tvim"
            index_bytes = write_and_validate_index(
                index, index_path, queries[0][1], search_k
            )
        index_location = None

    current_vector_bytes = searchable_count * VECTOR_DIM
    float32_bytes = vectors.nbytes
    mean_exact = statistics.fmean(exact_latencies_ms)
    mean_turbovec = statistics.fmean(turbovec_latencies_ms)

    return {
        "schema_version": 1,
        "database": str(database.resolve()),
        "project": selected_project,
        "configuration": {
            "dimension": VECTOR_DIM,
            "bit_width": bits,
            "k": k,
            "query_count": len(queries),
            "seed": seed,
            "turbovec_version": importlib.metadata.version("turbovec"),
            "numpy_version": np.__version__,
        },
        "corpus": {
            "stored_vector_count": stored_count,
            "searchable_vector_count": searchable_count,
            "current_int8_vector_bytes": current_vector_bytes,
            "float32_working_set_bytes": float32_bytes,
            "turbovec_index_bytes": index_bytes,
            "turbovec_index_path": index_location,
            "turbovec_vs_current_storage_ratio": round(
                index_bytes / max(1, current_vector_bytes), 6
            ),
        },
        "build": {"turbovec_seconds": round(build_seconds, 6)},
        "persistence": {"roundtrip_validated": True},
        "quality": {
            "mean_recall_at_k": round(statistics.fmean(recalls), 6),
            "minimum_recall_at_k": round(min(recalls), 6),
        },
        "latency_ms": {
            "exact_mean": round(mean_exact, 6),
            "exact_p50": round(statistics.median(exact_latencies_ms), 6),
            "exact_p95": round(percentile(exact_latencies_ms, 0.95), 6),
            "turbovec_mean": round(mean_turbovec, 6),
            "turbovec_p50": round(statistics.median(turbovec_latencies_ms), 6),
            "turbovec_p95": round(percentile(turbovec_latencies_ms, 0.95), 6),
            "mean_speedup": round(mean_exact / max(mean_turbovec, 1e-9), 6),
        },
        "queries": query_rows,
    }


def main() -> int:
    args = parse_args()
    report = benchmark(
        database=args.database,
        project=args.project,
        query_count=args.queries,
        k=args.k,
        bits=args.bits,
        seed=args.seed,
        keep_index=args.keep_index,
    )
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
