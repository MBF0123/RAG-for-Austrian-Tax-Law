"""
thesis_export.py - turn the RAG answers into judge prompts and a submission file.

Reads thesis_outputs/rag_answers.jsonl and writes to thesis_outputs/export/:
  03_prompts_rag.jsonl  judge prompts in the format of judge-evaluation step 03,
                        built with that step's own SYSTEM_PROMPT and build_user_prompt
  rag_submission.csv    id, answer (the format of the student submissions)

The judge gets the same inputs as for the student answers: question, reference
answer, text of the cited paragraphs (step 02b) and the answer to evaluate.
Then, in the judge-evaluation folder:
  python scripts/05_run_judges.py --prompts ../rag-krupalek/thesis_outputs/export/03_prompts_rag.jsonl --out ../rag-krupalek/thesis_outputs/judgments
"""

import importlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config      # config.py (this folder): paths and model settings
from thesis_run import ANSWERS_PATH, load_rows   # answers file and question loader from thesis_run.py

# Judge prompt code from judge-evaluation/scripts/03_build_prompt.py
sys.path.insert(0, str(config.JUDGE_DIR / "scripts"))
cwd = os.getcwd()
os.chdir(config.JUDGE_DIR)                          # step 03 reads its rubric from outputs/
step03 = importlib.import_module("03_build_prompt")
os.chdir(cwd)

# Latest valid answer per question for the configured model
model = config.WU_OLLAMA.model_string
answers = {}
for line in ANSWERS_PATH.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r["valid"] and r["model"] == model:
        answers[r["question_id"]] = r["answer"]
print(f"{model}: answers for {len(answers)} questions")

out_dir = config.THESIS_OUT_DIR / "export"
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(sorted(answers.items()), columns=["id", "answer"]).to_csv(
    out_dir / "rag_submission.csv", index=False)

# One judge prompt per question and reference answer: six questions have two
# reference answers in the subset, so they get two prompts, like the human rows.
# The ErbStG question has no legal text (excluded in step 02b) and is skipped.
# law text per cited source, from your pipeline step 02b (judge-evaluation/outputs/)
legal = (pd.read_csv(config.JUDGE_DIR / "outputs" / "02b_legal_texts.csv")
         .drop_duplicates("sources").set_index("sources"))
rows = load_rows()
rows = rows[rows.question_id.isin(answers) & rows.sources.isin(legal.index)]
variants = rows.drop_duplicates(["question_id", "reference_answer", "sources"])

n = 0
with open(out_dir / "03_prompts_rag.jsonl", "w", encoding="utf-8") as f:
    for qid, group in variants.groupby("question_id", sort=True):
        for v, row in enumerate(group.itertuples(), 1):
            item_id = f"{config.THESIS_SYSTEM_NAME}_{qid}" + (f"_v{v}" if len(group) > 1 else "")
            lt = legal.loc[row.sources]
            # build_user_prompt and clean_legal_text come from your step 03
            user = step03.build_user_prompt({
                "prompt": row.prompt, "reference_answer": row.reference_answer,
                "sources": row.sources, "legal_text": step03.clean_legal_text(lt.legal_text),
                "answer": answers[qid]})
            f.write(json.dumps({
                "item_id": item_id, "row_key": item_id, "student_id": 0, "task_id": 0,
                "legal_text_complete": bool(lt.legal_text_complete),
                "legal_text_excerpted": bool(lt.legal_text_excerpted),
                "system": step03.SYSTEM_PROMPT, "user": user,
            }, ensure_ascii=False) + "\n")
            n += 1
print(f"Saved {n} judge prompts and rag_submission.csv to {out_dir}")
