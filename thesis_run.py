"""
thesis_run.py - answer the thesis questions with Krupalek's RAG system.

For each of the 300 distinct questions of the annotated subset, the script
retrieves 25 passages from the 13 laws, lets the LLM write an answer and saves
the answer with the retrieved passages to thesis_outputs/rag_answers.jsonl.
Only the question text is used. A restart skips questions already answered.

Retrieval is Krupalek's hybrid search (setup S2, the best in his evaluation):
a search by meaning with the embedding model BGE-M3 ("dense") and a search by
matching words (BM25), combined into one ranking.

  python thesis_run.py --limit 3     # test with three questions
  python thesis_run.py               # all questions
  python thesis_run.py --bm25-only   # without the embedding model (BM25 only)
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# On a Mac, FAISS and PyTorch each bring their own OpenMP library; together they
# crash (segmentation fault) at the first search. One thread avoids the clash.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent))
import config      # config.py (this folder): paths and model settings, used as config.<NAME>

# output file: rag-krupalek/thesis_outputs/rag_answers.jsonl
ANSWERS_PATH = config.THESIS_OUT_DIR / "rag_answers.jsonl"


def load_rows():
    """Read the annotated rows from judge step 01 (config.QUESTIONS_PATH) and attach
    each question's official id from the course dataset dataset_clean.csv."""
    norm = lambda s: s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    # QUESTIONS_PATH = judge-evaluation/outputs/01_cleaned.csv (your pipeline, step 01)
    rows = pd.read_csv(config.QUESTIONS_PATH)
    # DATASET_IDS_PATH = wu-llms-ss26/dataset_clean.csv (course dataset with the question ids)
    ids = pd.read_csv(config.DATASET_IDS_PATH)
    rows["_p"], ids["_p"] = norm(rows["prompt"]), norm(ids["prompt"])
    rows = rows.merge(ids[["id", "_p"]], on="_p", how="left").rename(columns={"id": "question_id"})
    assert rows["question_id"].notna().all(), "some questions have no id in dataset_clean.csv"
    return rows.drop(columns="_p")


def load_questions():
    """Several systems answered the same question, so keep one row per question:
    534 rows -> 300 questions. 'sources' is only used by check_setup.py."""
    return (load_rows().groupby("question_id", sort=True)
            .agg(prompt=("prompt", "first"), sources=("sources", lambda s: " || ".join(set(s))))
            .reset_index())


def build_retriever(bm25_only=False):
    """Build Krupalek's search index (HybridRetriever) over the 13 laws."""
    from parsers import load_thesis_corpus          # Krupalek's code (parsers.py, retriever.py)
    from retriever import BM25Index, HybridRetriever
    with contextlib.redirect_stdout(io.StringIO()):          # the parser prints a lot
        store = load_thesis_corpus()
    print(f"Corpus: {store.size} passages")
    if bm25_only:
        # build() always loads the embedding model, so only the BM25 index is built here
        retriever = HybridRetriever(store, device="cpu")
        retriever.bm25_index = BM25Index()
        retriever.bm25_index.build(store.all_chunks())
        retriever._reranker_loaded = False
    else:
        from main import DEVICE                      # Krupalek's code (GPU detection)
        retriever = HybridRetriever(store, device=DEVICE)
        # EMBEDDING_MODEL = BAAI/bge-m3 (Krupalek's setting in config.py)
        retriever.build(embedding_model=config.EMBEDDING_MODEL)   # BGE-M3 + FAISS + BM25, cached
    return store, retriever


def retrieve(retriever, question, bm25_only=False):
    """Run Krupalek's search for one question (the 25 best passages, as in his
    evaluate.py) and build the law text the model reads."""
    from retriever import ReferenceExtractor        # Krupalek's code
    with contextlib.redirect_stdout(io.StringIO()):
        # THESIS_TOP_K = 25 (config.py); retrieve() is Krupalek's search in retriever.py
        results = retriever.retrieve(query=question, top_k=config.THESIS_TOP_K,
                                     use_reranking=False, force_sparse_only=bm25_only)
        refs = ReferenceExtractor.extract(question)
        context, source_map = retriever.get_context_for_llm(
            results, explicit_paras=set(refs["paragraphs"] + refs["artikel"]))
    return results, context, source_map


def passages(results):
    """Turn the retrieved passages into a list (law, §, text, score) that is saved
    next to the answer."""
    return [{"rank": i, "citation": r.chunk.citation, "law": r.chunk.source_type.value,
             "paragraph": r.chunk.ref.paragraph, "absatz": r.chunk.ref.absatz,
             "ziffer": r.chunk.ref.ziffer, "litera": r.chunk.ref.litera,
             "text": r.chunk.text_with_context or r.chunk.text,
             "score": round(float(r.combined_score), 4)}
            for i, r in enumerate(results, 1)]


def main():
    """Skip questions already answered; for every other question: search, ask the
    model (up to 3 tries), save the answer."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--bm25-only", action="store_true", help="without the embedding model")
    args = ap.parse_args()

    # model settings from config.py (WU_OLLAMA), set by the RAG_LLM_... environment variables
    model = config.WU_OLLAMA
    questions = load_questions()
    if args.limit:
        questions = questions.head(args.limit)

    # skip questions this model has already answered
    done = set()
    if ANSWERS_PATH.exists():
        for line in ANSWERS_PATH.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["valid"] and r["model"] == model.model_string:
                done.add(r["question_id"])
    todo = questions[~questions.question_id.isin(done)]
    print(f"Model {model.model_string}: {len(questions) - len(todo)} answered, {len(todo)} to do")

    _, retriever = build_retriever(args.bm25_only)
    from llm import AnswerGenerator, get_client     # Krupalek's code
    os.environ.setdefault(model.api_key_env, model.default_api_key)
    generator = AnswerGenerator(client=get_client(model), model_config=model)

    config.THESIS_OUT_DIR.mkdir(exist_ok=True)
    with open(ANSWERS_PATH, "a", encoding="utf-8") as out:
        for n, q in enumerate(todo.itertuples(), 1):
            results, context, source_map = retrieve(retriever, q.prompt, args.bm25_only)
            for attempt in (1, 2, 3):                        # retry on server errors
                start = time.time()
                response = generator.generate(q.prompt, context, source_map)
                # reasoning models may put their thinking in <think> tags
                answer = re.sub(r"<think>.*?</think>", "", response.get("answer") or "",
                                flags=re.DOTALL).strip()
                error = response.get("error") or (None if answer else "empty answer")
                if error is None or n == 1:                  # first question: stop at once
                    break
                time.sleep(20 * attempt)
            if error and n == 1:
                raise SystemExit(f"First call failed: {error[:200]}\nOn the WU network / VPN?")
            out.write(json.dumps({
                "question_id": q.question_id, "prompt": q.prompt, "answer": answer,
                "valid": error is None, "error": error,
                "model": model.model_string, "temperature": model.temperature,
                "seed": model.seed, "bm25_only": args.bm25_only, "top_k": config.THESIS_TOP_K,
                "seconds": round(time.time() - start, 1),
                "prompt_tokens": response.get("prompt_tokens"),
                "retrieved_passages": passages(results),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n}/{len(todo)}] {q.question_id}: {'ok' if error is None else 'FAILED ' + error[:100]}")


if __name__ == "__main__":
    main()
