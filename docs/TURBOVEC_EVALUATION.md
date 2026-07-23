# TurboVec evaluation

This experiment measures whether TurboVec can improve the query-time vector
search path without changing codebase-memory's AST extraction, graph model,
SQLite persistence, BM25 search, or semantic embedding generation.

See [TURBOVEC_RESULTS.md](TURBOVEC_RESULTS.md) for the measured 2026-07-23
results and current adoption verdict.

## Scope

The current query path stores one normalized 768-dimensional int8 vector per
searchable node in SQLite. A semantic query orders every eligible vector with
the `cbm_cosine_i8` SQLite function, then reranks a bounded candidate set.

The experiment reads those existing vectors and token-query vectors from an
indexed database. It compares:

- exact cosine top-k over the current int8-derived vectors;
- TurboVec `IdMapIndex` top-k over the same normalized vectors;
- recall@k against the exact result;
- query latency;
- index build time;
- persisted vector-index size.

It does not modify the database.

## Run

Create a disposable environment outside the repository:

```powershell
python -m venv C:\tmp\cbm-turbovec-venv
C:\tmp\cbm-turbovec-venv\Scripts\python.exe -m pip install -r benchmarks\turbovec-requirements.txt
```

Run against an existing codebase-memory database:

```powershell
C:\tmp\cbm-turbovec-venv\Scripts\python.exe benchmarks\turbovec_compare.py `
  C:\path\to\project.db `
  --queries 100 `
  --k 10 `
  --bits 4 `
  --output C:\tmp\cbm-turbovec-report.json
```

Use `--project` when a database contains multiple projects. Use `--keep-index`
to retain the generated `.tvim` file; otherwise it is measured and removed.

## Decision gate

TurboVec remains experimental unless project-owned results show:

- mean recall@10 at least 0.95;
- no query with recall@10 below 0.80;
- lower p95 query latency on a representative large repository;
- persisted index size no larger than the current int8 vector payload;
- successful builds on Windows, Linux, x86, and ARM;
- no mandatory runtime service or change to the default pure-C binary.

If the gate passes, the production design should introduce a narrow internal
vector-search interface. The existing SQLite implementation remains the
default adapter. TurboVec may enter as an optional adapter while its build and
portability costs are evaluated.
