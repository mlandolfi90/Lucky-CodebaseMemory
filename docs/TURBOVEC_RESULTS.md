# TurboVec evaluation results

Date: 2026-07-23

## Verdict

Do not replace the current semantic-search backend with TurboVec 0.8.0.

The 4-bit index reduced raw vector storage and slightly improved latency, but
missed both recall gates. The 2-bit index was faster and smaller, but its
retrieval quality was unusable for this corpus.

Keep the benchmark as a reproducible experiment. Re-evaluate after TurboVec
quality improvements, or when codebase-memory can use a larger candidate set
and exact reranking without erasing the latency benefit.

## Environment

- Windows 11 Pro 64-bit, build 26200
- Intel Core i7-8665U, 4 cores and 8 logical processors
- Python 3.12.10
- NumPy 2.5.1
- TurboVec 0.8.0
- 28,312 searchable vectors
- 768 dimensions
- 100 deterministic token-vector queries
- recall@10 against exact cosine top-10

The source database was the existing local Lucky-Debugger index. The benchmark
opened it read-only and did not modify it.

## Results

| Metric | TurboVec 4-bit | TurboVec 2-bit |
| --- | ---: | ---: |
| Exact mean latency | 3.682 ms | 4.064 ms |
| TurboVec mean latency | 3.293 ms | 2.206 ms |
| Exact p50 latency | 3.496 ms | 3.814 ms |
| TurboVec p50 latency | 2.943 ms | 2.002 ms |
| Exact p95 latency | 4.639 ms | 5.306 ms |
| TurboVec p95 latency | 4.547 ms | 3.014 ms |
| Mean speedup | 1.12x | 1.84x |
| Mean recall@10 | 0.757 | 0.044 |
| Minimum recall@10 | 0.100 | 0.000 |
| Current int8 payload | 21,743,616 B | 21,743,616 B |
| Persisted TurboVec index | 11,217,714 B | 5,781,810 B |
| Storage ratio | 0.516 | 0.266 |
| Build time | 1.200 s | 1.286 s |
| Persistence roundtrip | pass | pass |

## Gate assessment

| Gate | Requirement | 4-bit | 2-bit |
| --- | --- | --- | --- |
| Mean recall@10 | at least 0.95 | fail | fail |
| Minimum recall@10 | at least 0.80 | fail | fail |
| p95 latency | lower than exact | pass | pass |
| Raw vector storage | no larger than current | pass | pass |
| Platform builds | Windows, Linux, x86, ARM | not evaluated | not evaluated |
| Default binary | no mandatory dependency | pass | pass |

## Interpretation

The exact baseline is a contiguous NumPy float32 scan over vectors decoded from
the current int8 blobs. It isolates nearest-neighbour scoring and excludes
SQLite, MCP, parsing, embedding, and result-materialization overhead.

The storage comparison measures the current raw int8 payload, not SQLite page
overhead. TurboVec files include their persisted index metadata.

These results answer whether TurboVec should become the production default.
They do not rule out an optional hybrid adapter with over-fetching followed by
the existing exact int8 reranker.

## Reproduce

Follow [TURBOVEC_EVALUATION.md](TURBOVEC_EVALUATION.md). Use seed `20260723`,
100 queries, `k=10`, and run both supported bit widths.
