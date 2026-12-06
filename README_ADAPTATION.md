# Adaptation for the thesis "LLM-as-a-Judge for Legal RAG Evaluation"

This repository is Philipp Krupalek's RAG system for Austrian tax law
(https://github.com/philippkrupalek/RAG-for-Austrian-Tax-Law, commit `c589a76`),
adapted to serve as the RAG baseline of a Bachelor thesis at WU Vienna
(Marco Barros Falcon, supervisor Svitlana Vakulenko). Philipp's own description
of his system is in `README.md`, which is unchanged.

The original system answers VAT questions from the Umsatzsteuergesetz (UStG).
The thesis dataset cites 13 Austrian laws, so the system was changed in four
places. Everything else (chunking, hybrid retrieval, weights, answer format)
is unchanged. Changed places in the original files are marked with the comment
`THESIS CHANGE`.

## Changes

### 1. Data: 13 laws instead of the UStG

The corpus is now EStG, UStG, KStG, GrEStG, BAO, UGB, ASVG, ABGB, KommStG,
NoVAG, RKSV, Sachbezugswerteverordnung and InvPrG (RIS, Fassung vom
31.05.2026), plus the original annex to the UStG (Binnenmarktregelung).
These are the same PDF files that the thesis's judge pipeline uses.

- `pdf_loader.py` (new): the original parser reads RTF exports, in which each
  Absatz or Ziffer is one line. The loader converts the text of a RIS PDF into
  that line format, so the original parser can be reused.
- `models.py`: one source type per law; a citation names its law
  ("§ 25 Abs. 1 EStG").
- `parsers.py`: support for structures that do not occur in the UStG (a Ziffer
  directly under a § without Absatz, Ziffer numbers such as "4a." or "123.",
  a § whose first line contains only its number), and a loop over the 13 PDFs.
- `retriever.py`: the same § number exists in several laws, so a § cited in a
  question is matched only in the law the question names.

### 2. VAT-specific rules removed

- `retriever.py`: keyword rules that favoured certain UStG paragraphs
  (for example § 3a for place-of-supply keywords), a filter that hid
  §§ 1, 23, 27 and 28 UStG from the generator, and a list of VAT terms in the
  BM25 tokenizer.
- `llm.py`: VAT-only instructions in the prompt. The prompt now names the laws
  of the corpus and asks for the law in every citation.

### 3. Generator model can be exchanged

The model that writes the answers is no longer fixed, so that different models
can be used.

- `config.py`, `llm.py`: the generator is set through environment variables
  (`RAG_LLM_MODEL`, `RAG_LLM_BASE_URL`, `RAG_LLM_API_KEY`, `RAG_LLM_NUM_CTX`,
  `RAG_LLM_SEED`) and can be an Ollama server or any OpenAI-compatible API.
  The original used DeepSeek-V3 and Llama-3.1-8B. Temperature 0 and
  3,000 output tokens are kept. The repository contains no API keys.

### 4. Scripts for the thesis (new)

- `thesis_run.py`: answers the 300 distinct questions of the annotated
  evaluation subset with the original setup S2 (dense + BM25, 25 passages) and
  saves, per question, the answer and the retrieved passages with their
  law / § / Abs. / Z / lit. reference.
- `thesis_export.py`: converts the answers into judge prompts in the format of
  the judge pipeline (built with its step 03 code), so that `05_run_judges.py`
  scores them in the same way as the student answers.
- `check_setup.py`: checks that need no LLM (statute texts, retrieval, prompt format).

Only the question text is used for retrieval and generation. Reference answers
and cited sources of the dataset are used only for evaluation.

## Usage

The scripts expect the thesis's `judge-evaluation` folder (law PDFs, questions)
next to this folder.

```bash
pip install -r requirements.txt
python check_setup.py               # checks without LLM
python thesis_run.py --limit 3      # test with three questions
python thesis_run.py                # all questions (resumable)
python thesis_export.py
# then, in the judge-evaluation folder:
python scripts/05_run_judges.py --prompts ../rag-krupalek/thesis_outputs/export/03_prompts_rag.jsonl --out ../rag-krupalek/thesis_outputs/judgments
```

## Status (5 December 2026)

- All 3,779 paragraphs of the 13 laws are parsed (18,626 passages). The
  paragraph texts are identical to those the judge pipeline uses.
- Retrieval check with BM25 only: for 75.4 % of the 280 questions whose cited
  paragraph is in the corpus, a cited paragraph is among the 25 retrieved
  passages. The check with dense retrieval (BGE-M3) is pending.
- Answer generation, export and judging were tested with a mock server.
  Answers for the thesis questions have not been generated yet.
