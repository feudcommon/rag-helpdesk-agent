# Retrieval evaluation

`eval_set.json` holds 47 questions about the sample documents:

- **37 answerable** questions (paraphrases, numbers, exact error codes). Each names the file that
  contains the answer (`expected_file`) and a phrase that must appear in the supporting chunk
  (`must_contain`). Matching on text, not chunk ids, keeps the set valid if chunking changes.
- **10 unanswerable** questions the documents cannot answer (off-topic or not covered). The
  system should refuse these.

## Run it

Start from `backend/`, with the sample documents indexed (`python -m scripts.load_samples`):

```powershell
uv run python -m scripts.run_retrieval_eval
uv run python -m scripts.run_retrieval_eval --save ../evaluation/results.json
```

## What it reports

1. **hit@k and MRR for each strategy**: semantic only, keyword only, hybrid, hybrid + reranker.
   This shows what each pipeline stage adds.
2. **Score separation**: reranker scores for correct chunks vs. the best chunk of unanswerable
   questions, plus a threshold sweep and a recommended `RERANK_THRESHOLD`.
3. **Misses**: answerable questions whose correct chunk is not in the top 3.

Put the recommended value in `backend/.env` as `RERANK_THRESHOLD=...` and restart the server.

## Limits

Forty-odd questions on three short documents is enough to compare strategies and tune a threshold,
not to claim production accuracy. Questions were written by the project author, so they are
friendlier than real user phrasing. Add questions from real usage as it accumulates.
