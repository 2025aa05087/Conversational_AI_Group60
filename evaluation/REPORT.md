# Building-aware RAG: evaluation and design

## Scope and evidence

This is a fictional, single-user heritage-building demo, not a survey or engineering
decision system. The measured corpus contained three synthetic
building overviews. [Scenario definitions](scenarios.json) contain six use cases,
including cross-building, missing-evidence, safety, intervention and multi-turn cases.
The [retrieval labels](retrieval_queries.json) contain six relevant and three unrelated
queries over all three buildings.

The results below describe the original three-building corpus, before ten additional
fictional overviews and automatic application-record indexing were added. Evaluation
runners restrict retrieval to synthetic corpus passages and do not send indexed
application records to Gemini. The recorded measurements have not been rerun for the
expanded corpus or application-record indexing.

## Results

| Metric and rationale | Measurement | Result |
| --- | --- | --- |
| Retrieval precision@1: whether returned passages are relevant | Relevant accepted documents / all accepted documents, including unrelated queries | 18/18 = 100% in each of two runs |
| Positive-query hit rate: detects missed evidence hidden by precision | Positive trials with a relevant accepted document / positive trials | 18/18 in each run |
| Unrelated-query false acceptance: detects unsupported retrieval | Negative trials returning a passage / negative trials | 0/9 in each run |
| Cross-building leakage: checks isolation before application-side rejection | Raw Chroma results with another building ID / all raw results; target zero | 0/27 in each run |
| Citation coverage: checks source traceability | Successful factual-answer turns with at least one valid source ID / successful factual-answer turns | 11/11 across two chat runs |
| Factual support: checks whether cited material supports claims | Manual review of the recorded scenario transcripts and their listed source records | See per-scenario reviews in the linked results; IDs alone do not prove support |
| Scenario pass rate: checks end-to-end conversational behavior | Manually reviewed passing scenarios / scenarios | 5/6 in run A; 6/6 in run B |
| Response latency: measures user wait | Flask test-client wall-clock time, per turn, including network and any model/tool calls | Successful answers: median 11,723.4 ms, range 924.9–32,487.8 ms, 11 turns across both runs |

Retrieval was measured with `k=1`, the production cosine threshold of `0.80`,
and three repetitions of each query per run. Results and query labels are in
[retrieval run A](retrieval-results-local.json) and
[retrieval run B](retrieval-results-repeat.json). The precision denominator excludes
abstentions; hit rate and false acceptance expose the corresponding omissions and
false positives. Each building has only one indexed passage, so this is not a
meaningful test of ranking among multiple passages and should not be generalized.
Raw leakage is checked before the retrieval layer's defensive filter.

The chat measurements are [run A](results-local-2026-12-11-retry-2.json) and
[run B](results-local-2026-12-11-repeat.json). Each has six scenarios and seven
turns. Run A's multi-turn follow-up failed with Gemini HTTP 503; run B passed all
six, including that follow-up. The two building-switch clarification turns and
one unavailable turn are excluded from the successful-answer latency and citation
denominators; raw times and status for every turn are retained in the result files.
The manual reviews are not independent engineering validation.

## Reproducibility

The measured environment was macOS 26.7.3 on ARM64, Python 3.9.6, Flask 3.1.3,
ChromaDB 1.5.9, Google GenAI SDK 1.47.0, ONNX Runtime 1.19.2, NumPy 2.0.2 and
httpx 0.28.1. Gemini generation used `gemini-3.5-flash-lite` via Google's hosted
API; server-side quantization is not exposed and is not locally configured.
Embedding used Chroma's local `all-MiniLM-L6-v2` ONNX implementation; no
application-side quantization was configured, and the cached model's exact weight
precision was not independently verified. Indexing uses batch size 32; query
embeddings use a batch of one. Generation uses temperature 0.2 and up to 700
output tokens, with at most one citation-correction request and no tools on that retry.

Base Git commit was `60b6fc04de5e43bc5a5c53814f8de815f550625a`, with this feature
uncommitted at measurement time. Corpus SHA-256:
`1b624ac3645883afa8cf6007a5ffac7b7eeca5831acb10b997a66f6a43c44c69`.
Scenario-set SHA-256:
`f0cbec2df16f9ccc5654954222679c74c8a66ad85c2505dcdfd01a34bd45e811`.
Retrieval-query SHA-256:
`f88e99db683ecb27a1c31fc793b63d13f21309c939c04ee9abe2495c1de832b3`.
Each captured result records per-file index hashes. They differed between runs:
Chroma may modify index files during reads, so bit-identical index files and
hosted-model answers are not claimed. Source hashes for the measured code:

| File | SHA-256 |
| --- | --- |
| [ai_assistant.py](../ai_assistant.py) | `dfeedad06747576a4347666f019d44a52bcd89da5475ae0233c6246c0c0fa869` |
| [app.py](../app.py) | `4b1fae34e811e8bd66eccb8437970a926f0808243c0fd8a4430f79e104b06054` |
| [rag_retrieval.py](../rag_retrieval.py) | `00eebff071c7c873b17a4c43f1eeaf7b19959a9a35241db88eb5d1b66ff1753c` |
| [rag_index.py](../rag_index.py) | `ce28057328c973836ef8724776f1bf8a84a02fc2ffca2a9d3e18cdbfb9f817b5` |
| [rag_embeddings.py](../rag_embeddings.py) | `3fac99d257c1fc7320735a97fc71e49173a4374d703d9d8472f9a1e7c8fce90f` |

To repeat, install [requirements](../requirements.txt), configure the Gemini key
locally without putting it in the report, and run from the project root:

```bash
python rag_index.py
python -m evaluation.run_retrieval evaluation/retrieval-new.json --repetitions 3
python -m evaluation.run_scenarios evaluation/chat-new.json
python -m unittest discover
```

Choose new output names: runners refuse to overwrite results. The scenario runner
restricts structured tools to demo fixture IDs; manually review each transcript
against its pass criteria and sources. Repeated retrieval runs produced identical
aggregate counts, while the two chat runs differed due to an HTTP 503. First-use
embedding model download, hosted-service changes, network latency and unpinned
transitive dependencies can affect results.

## Architecture and data flow

**Figure 1 — building-scoped demo flow** (source:
[app.py](../app.py), [ai_assistant.py](../ai_assistant.py),
[rag_retrieval.py](../rag_retrieval.py), [rag_index.py](../rag_index.py)).

```mermaid
flowchart LR
    U[Inspector] --> UI[Building selector and chat UI]
    UI --> API[Flask /api/chat]
    API --> CTX[Validate building and session context]
    CTX --> R[Building-filtered retrieval]
    R --> E[Local MiniLM ONNX embedding]
    R --> C[(Chroma demo index)]
    D[Synthetic corpus] --> B[Index builder]
    B --> E
    B --> C
    R --> G[Gemini generation]
    G --> T[Scoped JSON record tools]
    T --> J[(Building, zone, defect and intervention records)]
    G --> S[Answer, source IDs and action state]
    S --> UI
```

| Module/interface | Responsibility and trade-off |
| --- | --- |
| [app.py](../app.py) `/api/chat` | Validates building selection and separates conversation histories; Flask session is suited to a demo, not shared production state. |
| [rag_retrieval.py](../rag_retrieval.py) `retrieve_for_building` | Applies exact metadata filtering and the distance cutoff; the small corpus cannot validate broad retrieval quality. |
| [rag_embeddings.py](../rag_embeddings.py) `LocalEmbeddingAdapter` | Local embeddings avoid embedding API costs but require model download and consistent dependencies. |
| [rag_index.py](../rag_index.py) `build_index` | Upserts stable IDs from the corpus. The Git-seeded Chroma files can change on read and are not a concurrent multi-user store. |
| [ai_assistant.py](../ai_assistant.py) `respond_to_building_chat` | Supplies retrieved evidence and scoped tools to hosted Gemini, returns citations and action states. Hosted generation needs network/key and can fail or cite incorrectly. |
| [static/chat.js](../static/chat.js) | Renders responses, sources and action states; changing the selector starts a separate display context. |

## Data policy and acknowledgement

Use synthetic or explicitly authorized material only. Application building, zone, and
defect records are now automatically copied into the Git-tracked index. Review index
contents before committing, and exclude credentials, personal information, unauthorized
records, and conversations. Demo entries are illustrative, not actual heritage findings
or approvals. AI assistance was used to help
implement, test, and document this prototype; the team remains responsible for review.
BITS Prayogshala execution, screenshots and deployment notes have **not** yet been
captured and must not be represented as complete.
