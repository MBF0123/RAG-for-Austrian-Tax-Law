"""
ADAPTED FOR THE BACHELOR THESIS "LLM-as-a-Judge for Legal RAG Evaluation" (Marco Barros Falcon, WU).
Original: Philipp Krupalek, RAG-for-Austrian-Tax-Law (Krupalek 2026),
https://github.com/philippkrupalek/RAG-for-Austrian-Tax-Law, commit c589a76.
Changed in this file: Paths of the 13 statute PDFs and of the thesis questions; the WU_OLLAMA model config; API keys removed.
Every changed place is marked with "THESIS CHANGE"; the full list is in README_ADAPTATION.md.
--- original header follows ---
config.py - configuration

Models:
-) DeepSeek-V3: 685B MoE (37B active),  better reasoning
-) Llama-3.1-8B: smaller model
-) GPT-4o-mini: LLM-as-Judge (Evaluation only)
Setups (Ablation):
-) S1: Baseline (no RAG)
-) S2: Hybrid Retrieval (Dense + BM25)
-) S3: + Cross-Encoder Reranking
-) S4: Full RAG (+ Query Rewrite + 2-Pass Backfill)
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum



# model configurations

@dataclass
class ModelConfig:
    """Configuration for an LLM"""
    name: str                # Display name
    api_key_env: str           # Environment variable for API key
    base_url: str              # API base URL
    model_string: str          # Model identifier for API calls
    temperature: float = 0.1
    max_tokens: int = 3000
    default_api_key: str = ""  # Fallback if env var not set
    # THESIS CHANGE: two optional settings for a local Ollama server
    num_ctx: Optional[int] = None   # context window; if set, llm.py uses Ollama's own API
    seed: Optional[int] = None      # fixed random seed for reproducible answers
    
    @property
    def api_key(self) -> str:
        key = os.getenv(self.api_key_env) or self.default_api_key
        if not key:
            raise ValueError(f"{self.api_key_env} not set!")
        return key


# RAG models
DEEPSEEK_V3 = ModelConfig(
    name="DeepSeek-V3",
    api_key_env="DEEPSEEK_API_KEY",
    base_url="https://api.deepseek.com",
    model_string="deepseek-chat",
    temperature=0.0,
    max_tokens=3000,
    default_api_key="",
)

LLAMA_8B = ModelConfig(
    name="Llama-3.1-8B",
    api_key_env="GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1",
    model_string="llama-3.1-8b-instant",
    temperature=0.0,
    max_tokens=3000,
    default_api_key="",
)

# THESIS CHANGE: generator for the thesis run - an open model on the WU Ollama
# server (only reachable from the WU network). Everything can be changed
# without editing code, e.g.   export RAG_LLM_MODEL="llama3.3:70b"
#   RAG_LLM_MODEL     model name as listed by the server
#   RAG_LLM_BASE_URL  OpenAI-compatible address (Ollama: http://host:11434/v1)
#   RAG_LLM_API_KEY   only needed for a paid API; Ollama ignores it
#   RAG_LLM_NUM_CTX   context window in tokens. Ollama's OpenAI-compatible
#                     endpoint cannot set it and would silently cut long
#                     prompts, so with a value > 0 llm.py calls Ollama's own
#                     /api/chat. Set to 0 for a non-Ollama (paid) API.
#   RAG_LLM_SEED      random seed
# Temperature 0.0 and max_tokens 3000 are Krupalek's settings for his models.
_num_ctx = int(os.getenv("RAG_LLM_NUM_CTX", "16384"))
WU_OLLAMA = ModelConfig(
    name=os.getenv("RAG_LLM_MODEL", "qwen2.5:72b"),
    api_key_env="RAG_LLM_API_KEY",
    base_url=os.getenv("RAG_LLM_BASE_URL", "http://ollama-4all.ai.wu.ac.at:11434/v1"),
    model_string=os.getenv("RAG_LLM_MODEL", "qwen2.5:72b"),
    temperature=0.0,
    max_tokens=3000,
    default_api_key="ollama",       # placeholder, not a secret
    num_ctx=_num_ctx if _num_ctx > 0 else None,
    seed=int(os.getenv("RAG_LLM_SEED", "42")),
)

# Judge Model (Evaluation only)
GPT4O_MINI = ModelConfig(
    name="GPT-4o-mini",
    api_key_env="OPENAI_API_KEY",
    base_url="https://api.openai.com/v1",
    model_string="gpt-4o-mini",
    temperature=0.0,
    max_tokens=1000,
    default_api_key="",
)


# experiment setup

class SetupID(str, Enum):
    S1_BASELINE = "S1"
    S2_HYBRID = "S2"
    S3_RERANK = "S3"
    S4_FULL = "S4"


@dataclass
class ExperimentSetup:
    """Defines which RAG components are active"""
    setup_id: SetupID
    description: str
    use_retrieval: bool = False
    use_bm25: bool = False          # S2:  BM25 hybrid
    use_reranking: bool = False     # S3:  + Cross-Encoder
    use_query_rewrite: bool = False # S4:  + LLM Rewrite
    use_2pass: bool = False         # S4:   + Backfill


SETUPS = {
    SetupID.S1_BASELINE: ExperimentSetup(
        setup_id=SetupID.S1_BASELINE,
        description="Baseline (no RAG)",
    ),
    SetupID.S2_HYBRID: ExperimentSetup(
        setup_id=SetupID.S2_HYBRID,
        description="Hybrid Retrieval (Dense + BM25)",
        use_retrieval=True,
        use_bm25=True,
    ),
    SetupID.S3_RERANK: ExperimentSetup(
        setup_id=SetupID.S3_RERANK,
        description="+ Cross-Encoder Reranking",
        use_retrieval=True,
        use_bm25=True,
        use_reranking=True,
    ),
    SetupID.S4_FULL: ExperimentSetup(
        setup_id=SetupID.S4_FULL,
        description="Full RAG (+ QR + Backfill)",
        use_retrieval=True,
        use_bm25=True,
        use_reranking=True,
        use_query_rewrite=True,
        use_2pass=True,
    ),
}

# Both models run all 4 setups
DEEPSEEK_SETUPS = [
    SetupID.S1_BASELINE, SetupID.S2_HYBRID,
    SetupID.S3_RERANK, SetupID.S4_FULL,
]

LLAMA_SETUPS = [
    SetupID.S1_BASELINE, SetupID.S2_HYBRID,
    SetupID.S3_RERANK, SetupID.S4_FULL,
]

# paths

from pathlib import Path

SCRIPT_DIR = Path(__file__).parent

# Source files
USTG_RTF_PATH = SCRIPT_DIR / "UStG1994_rtf.rtf"
ANHANG_RTF_PATH = SCRIPT_DIR / "anhang_ustg.rtf"
USTR_XML_PATH = SCRIPT_DIR / "UStR2000_html.xml"

# THESIS CHANGE: the thesis corpus. The same RIS PDFs (Fassung vom 31.05.2026)
# that the judge pipeline uses (judge-evaluation/scripts/02b_extract_paragraphs.py),
# so the RAG system and the LLM judges read the same statute versions.
# Keys are the SourceType values in models.py.
THESIS_DIR = SCRIPT_DIR.parent                      # .../Bachelorarbeit
JUDGE_DIR = Path(os.getenv("JUDGE_DIR", str(THESIS_DIR / "judge-evaluation")))
LAW_DIR = JUDGE_DIR / "data" / "Gesetze"
LAW_FILES = {
    "EStG":         "EStG 1988, Fassung vom 31.05.2026.pdf",
    "UStG":         "UStG 1994, Fassung vom 31.05.2026.pdf",
    "KStG":         "KStG 1988, Fassung vom 31.05.2026.pdf",
    "GrEStG":       "GrEStG 1987, Fassung vom 31.05.2026.pdf",
    "BAO":          "BAO, Fassung vom 31.05.2026.pdf",
    "UGB":          "UGB, Fassung vom 31.05.2026.pdf",
    "ASVG":         "ASVG, Fassung vom 31.05.2026.pdf",
    "ABGB":         "ABGB, Fassung vom 31.05.2026.pdf",
    "KommStG":      "KommStG 1993, Fassung vom 31.05.2026.pdf",
    "NoVAG":        "NoVAG 1991, Fassung vom 31.05.2026.pdf",
    "RKSV":         "RKSV, Fassung vom 31.05.2026.pdf",
    "SachbezugsVO": "Sachbezugswerteverordnung, Fassung vom 31.05.2026.pdf",
    "InvPrG":       "InvPrG, Fassung vom 31.05.2026.pdf",
}
LAW_PDF_PATHS = {law: LAW_DIR / name for law, name in LAW_FILES.items()}
LAW_TEXT_CACHE = SCRIPT_DIR / "law_text_cache"      # extracted PDF text (speeds up restarts)

# THESIS CHANGE: the questions of the thesis and where the results go
QUESTIONS_PATH = JUDGE_DIR / "outputs" / "01_cleaned.csv"            # annotated subset (judge step 01)
DATASET_IDS_PATH = THESIS_DIR / "wu-llms-ss26" / "dataset_clean.csv"  # official question ids
THESIS_OUT_DIR = SCRIPT_DIR / "thesis_outputs"
THESIS_TOP_K = 25          # passages per question (Krupalek's evaluate.py uses top_k=25)
THESIS_SYSTEM_NAME = "rag_krupalek"   # name on the leaderboard / in the judge files

# Golden dataset
GOLDEN_DATASET_PATH = SCRIPT_DIR / "golden_dataset.json"

# Output
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Embedding model
EMBEDDING_MODEL = "BAAI/bge-m3"