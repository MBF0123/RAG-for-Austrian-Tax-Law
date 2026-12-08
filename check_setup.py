"""
check_setup.py - checks that need no LLM.

1. The statute text equals the one the judges get (judge step 02b).
2. Every paragraph of the 13 laws is in the corpus.
3. Retrieval: how often is a paragraph that the dataset cites among the 25
   retrieved passages? A rough check: a question can often also be answered
   from another paragraph, and EStR/LStR Randzahlen and the repealed ErbStG
   are not in the corpus (those questions are left out).
4. The judge prompt code used by thesis_export.py rebuilds a student prompt
   of step 03 exactly.

  python check_setup.py --bm25-only     # without the embedding model
  python check_setup.py                 # full hybrid retrieval
"""

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config
from pdf_loader import split_text
from thesis_run import build_retriever, load_questions, load_rows, retrieve

ap = argparse.ArgumentParser()
ap.add_argument("--bm25-only", action="store_true")
args = ap.parse_args()

# 1 + 2: statute texts
judge = json.loads((config.JUDGE_DIR / "outputs" / "02b_paragraphs.json").read_text(encoding="utf-8"))
store, retriever = build_retriever(args.bm25_only)
same, missing = 0, 0
for law, name in config.LAW_FILES.items():
    text = (config.LAW_TEXT_CACHE / (Path(name).stem + ".txt")).read_text(encoding="utf-8")
    same += split_text(text) == judge[law]
    parsed = {c.ref.paragraph for c in store.all_chunks() if c.source_type.value == law}
    missing += len(set(judge[law]) - parsed)
print(f"1. Statute text identical to judge step 02b: {same} of {len(config.LAW_FILES)} laws")
print(f"2. Paragraphs missing in the corpus: {missing}")

# 3: retrieval check against the paragraphs the dataset cites
LAW = re.compile(r"\b(GrEStG|EStG|UStG|KStG|BAO|UGB|ASVG|ABGB|KommStG|NoVAG|RKSV|RKS-V|"
                 r"SachbezugsVO|Sachbezugswerte-V|InvPrG|EStR|LStR|ErbStG)\b")
ALIAS = {"RKS-V": "RKSV", "Sachbezugswerte-V": "SachbezugsVO"}


def cited(sources):
    """(law, §) pairs in a sources cell; each § gets the next law named after it,
    else the last one before it (same rule as judge step 02b)."""
    laws = [(m.start(), ALIAS.get(m.group(1), m.group(1))) for m in LAW.finditer(sources)]
    nums = list(re.finditer(r"§\s*(\d+[a-z]?)", sources))
    found = set()
    for i, m in enumerate(nums):
        end = nums[i + 1].start() if i + 1 < len(nums) else len(sources)
        after = [l for p, l in laws if m.end() <= p < end]
        before = [l for p, l in laws if p < m.start()]
        law = after[0] if after else (before[-1] if before else None)
        if law in config.LAW_FILES:
            found.add((law, m.group(1)))
    return found


rows = []
for q in load_questions().itertuples():
    gold = cited(q.sources)
    if not gold:
        continue
    results, _, _ = retrieve(retriever, q.prompt, args.bm25_only)
    got = [(r.chunk.source_type.value, r.chunk.ref.paragraph) for r in results]
    rows.append({"question_id": q.question_id, **{f"hit@{k}": bool(gold & set(got[:k]))
                                                  for k in (5, 10, 25)}})
res = pd.DataFrame(rows)
mode = "bm25" if args.bm25_only else "hybrid"
config.THESIS_OUT_DIR.mkdir(exist_ok=True)
res.to_csv(config.THESIS_OUT_DIR / f"retrieval_check_{mode}.csv", index=False)
print(f"3. Retrieval ({mode}), {len(res)} questions: a cited paragraph is among the top "
      + ", ".join(f"{k}: {res[f'hit@{k}'].mean():.1%}" for k in (5, 10, 25)))

# 4: judge prompt code
sys.path.insert(0, str(config.JUDGE_DIR / "scripts"))
os.chdir(config.JUDGE_DIR)
step03 = importlib.import_module("03_build_prompt")
with open("outputs/03_prompts.jsonl", encoding="utf-8") as f:
    first = json.loads(f.readline())
legal = pd.read_csv("outputs/02b_legal_texts.csv").drop_duplicates("sources").set_index("sources")
row = load_rows().query("row_key == @first['row_key'] and student_id == @first['student_id']").iloc[0]
rebuilt = step03.build_user_prompt({**row.to_dict(),
                                    "legal_text": step03.clean_legal_text(legal.loc[row.sources].legal_text)})
print(f"4. Judge prompt rebuilt identically: {rebuilt == first['user'] and step03.SYSTEM_PROMPT == first['system']}")
