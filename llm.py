"""
ADAPTED FOR THE BACHELOR THESIS "LLM-as-a-Judge for Legal RAG Evaluation" (Marco Barros Falcon, WU).
Original: Philipp Krupalek, RAG-for-Austrian-Tax-Law (Krupalek 2026),
https://github.com/philippkrupalek/RAG-for-Austrian-Tax-Law, commit c589a76.
Changed in this file: chat_completion() for a local Ollama model; VAT-specific parts of the prompt removed.
Every changed place is marked with "THESIS CHANGE"; the full list is in README_ADAPTATION.md.
--- original header follows ---
llm.py - LLM Integration for UStG RAG

Multi-Model Support:
- DeepSeek-V3 (deepseek-chat) - high-performance
- Llama-3.1-8B (llama-3.1-8b-instant via Groq) - weaker model
- Gemini 1.5 Flash - for Evaluation (LLM-as-Judge)
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set
from openai import OpenAI

from models import RetrievalResult
from config import ModelConfig, DEEPSEEK_V3


# client factory

def get_client(model_config: ModelConfig) -> OpenAI:
    """Create OpenAI-compatible client for any model"""
    return OpenAI(
        api_key=model_config.api_key,
        base_url=model_config.base_url,
    )


def get_llm_client() -> OpenAI:
    """Create DeepSeek client"""
    return get_client(DEEPSEEK_V3)


def chat_completion(client: OpenAI, model_config: ModelConfig, messages: List[Dict]) -> Dict:
    """THESIS CHANGE: one chat call, for an API model or a local Ollama model.

    - model_config.num_ctx is None: the original call through the
      OpenAI-compatible API (DeepSeek, Groq, any paid API).
    - model_config.num_ctx is set: Ollama's own /api/chat. Only this endpoint
      accepts num_ctx (context window); the OpenAI-compatible endpoint of
      Ollama ignores it and cuts long prompts without an error.
    Returns the answer text plus token counts (to check nothing was cut)."""
    if model_config.num_ctx:
        import requests
        host = model_config.base_url.rstrip("/")
        if host.endswith("/v1"):
            host = host[:-3]
        options = {"temperature": model_config.temperature,
                   "num_ctx": model_config.num_ctx,
                   "num_predict": model_config.max_tokens}
        if model_config.seed is not None:
            options["seed"] = model_config.seed
        r = requests.post(f"{host}/api/chat", timeout=900, json={
            "model": model_config.model_string, "messages": messages,
            "stream": False, "options": options})
        r.raise_for_status()
        data = r.json()
        return {"content": data.get("message", {}).get("content") or "",
                "prompt_tokens": data.get("prompt_eval_count"),
                "completion_tokens": data.get("eval_count"),
                "finish_reason": data.get("done_reason")}

    kwargs = {}
    if model_config.seed is not None:
        kwargs["seed"] = model_config.seed
    response = client.chat.completions.create(
        model=model_config.model_string,
        messages=messages,
        temperature=model_config.temperature,
        max_tokens=model_config.max_tokens,
        **kwargs,
    )
    usage = getattr(response, "usage", None)
    return {"content": response.choices[0].message.content or "",
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "finish_reason": response.choices[0].finish_reason}


# citation extractor (for 2-pass retrieval)

def extract_cited_paragraphs(answer: str) -> Set[str]:
    """
    Extract all § references cited in an LLM answer. Returns set of paragraph numbers: {"12", "19", "11"}
    """
    result: Set[str] = set()

    # "§§ 12 und 19" or "§§ 6, 10, 12" (comma/und separated list)
    plural_pattern = re.compile(
        r'§{1,2}\s*(\d+[a-z]?)(?:\s*(?:,|und|sowie|bzw\.?)\s*(\d+[a-z]?))*',
        re.IGNORECASE
    )
    for m in plural_pattern.finditer(answer):
        # Extract all numbers from the full match text
        for num in re.findall(r'\d+[a-z]?', m.group(0)):
            result.add(num)

    # Single "§ 12" references (catches anything the plural pattern missed)
    for m in re.finditer(r'§\s*(\d+[a-z]?)', answer, re.IGNORECASE):
        result.add(m.group(1))

    return result


def extract_cited_paragraphs_full(answer: str) -> List[str]:
    """
    Extract § references at Abs granularity for finer citation metrics. Returns list of strings like ["12.2", "3a.6", "19"] where the number
    after the dot is the Absatz number. Falls back to paragraph only if
    no Abs is present. Example: "§ 12 Abs. 2 Z 2 lit. a" -> "12.2"
    """
    refs = extract_cited_references(answer)
    result = []
    for r in refs:
        if r.absatz:
            result.append(f"{r.paragraph}.{r.absatz}")
        else:
            result.append(r.paragraph)
    return result


@dataclass
class CitedReference:
    """A structured reference extracted from LLM answer text"""
    paragraph: str
    absatz: Optional[str] = None
    ziffer: Optional[str] = None
    litera: Optional[str] = None
    
    @property
    def specificity(self) -> int:
        score = 1
        if self.absatz: score += 1
        if self.ziffer: score += 1
        if self.litera: score += 1
        return score


def extract_cited_references(answer: str) -> List[CitedReference]:
    """ Extract hierarchical references from LLM answer. 
    Matches: § 19 Abs. 2 Z 1 lit. b AND Art. 7 Abs. 1
    """
    # § references
    para_pattern = re.compile(
        r'(?:§|Paragraph)\s*(\d+[a-z]?)'
        r'(?:\s+Abs(?:atz)?\.?\s*(\d+[a-z]?))?'
        r'(?:\s+Z(?:iffer)?\.?\s*(\d+))?'
        r'(?:\s+lit(?:era)?\.?\s*([a-z]))?',
        re.IGNORECASE
    )
    
    # Art. references (Anhang)
    art_pattern = re.compile(
        r'Art(?:ikel)?\.?\s*(\d+[a-z]?)'
        r'(?:\s+Abs(?:atz)?\.?\s*(\d+[a-z]?))?'
        r'(?:\s+Z(?:iffer)?\.?\s*(\d+))?'
        r'(?:\s+lit(?:era)?\.?\s*([a-z]))?',
        re.IGNORECASE
    )
    
    refs = []
    seen = set()
    
    # Extract § references
    for m in para_pattern.finditer(answer):
        key = ('para', m.group(1), m.group(2), m.group(3), m.group(4))
        if key not in seen:
            refs.append(CitedReference(
                paragraph=m.group(1),
                absatz=m.group(2),
                ziffer=m.group(3),
                litera=m.group(4),
            ))
            seen.add(key)
    
    # Extract Art. references
    for m in art_pattern.finditer(answer):
    # skip "Art" that's part of other words
        start = m.start()
        if start > 0 and answer[start-1].isalpha():
            continue
        key = ('art', m.group(1), m.group(2), m.group(3), m.group(4))
        if key not in seen:
            # Store with "Art" prefix so paragraph matches Anhang chunk IDs
            art_para = f"Art{m.group(1)}"
            refs.append(CitedReference(
                paragraph=art_para,
                absatz=m.group(2),
                ziffer=m.group(3),
                litera=m.group(4),
            ))
            seen.add(key)
    
    refs.sort(key=lambda r: r.specificity, reverse=True)
    return refs


def find_missing_paragraphs(
    cited: Set[str], 
    context_paragraphs: Set[str],
) -> Set[str]:
    """Find §§ that the LLM cited but that were not in the retrieval context."""
    return cited - context_paragraphs


# Query Rewriter

class QueryRewriter:
    """Rewrites user queries into precise legal formulations."""
    
    REWRITE_PROMPT = """Du bist ein sehr erfahrener Experte für österreichisches Umsatzsteuerrecht. Extrahiere aus der folgenden Frage eine präzise Suchanfrage für ein Retrieval-System.
    REGELN: Formuliere die Rechtsfrage in einem Satz mit juristischen Fachbegriffen des UStG 1994
    Behalte explizit genannte §§ und Artikel bei
    Füge KEINE §§ hinzu, die nicht in der Frage stehen
    Maximal 25 Wörter
    Keine näheren Erklärungen, nur die Suchanfrage

    FRAGE: {query}

    SUCHANFRAGE:"""
    
    def __init__(self, client: Optional[OpenAI] = None, model_config: Optional[ModelConfig] = None):
        self.client = client
        self.model_config = model_config or DEEPSEEK_V3
        self._enabled = client is not None
    
    def rewrite(self, query: str) -> Tuple[str, Optional[str]]:
        if not self._enabled:
            return query, None
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_config.model_string,
                messages=[
                    {"role": "user", "content": self.REWRITE_PROMPT.format(query=query)}
                ],
                temperature=0,
                max_tokens=100,
            )
            
            rewritten = response.choices[0].message.content.strip()
            if not rewritten or len(rewritten) < 5:
                return query, None
            return query, rewritten
            
        except Exception as e:
            print(f"   ⚠️ Query rewrite failed: {e}")
            return query, None


# Answer Generator

class AnswerGenerator:
    """ Generates answers from retrieved context, also works with any OpenAI compatible API.
    """
    
    # THESIS CHANGE: the prompt is Krupalek's, with the VAT-only parts removed
    # and two additions for a corpus of several laws:
    #   - first sentence: "Umsatzsteuer-Fragen ... (UStG 1994, UStR 2000,
    #     UStG_Anhang)" -> tax law questions on the laws of the thesis corpus
    #   - removed: the list of UStG norms not to cite (§ 1, § 2, § 23, § 27)
    #   - removed: the block "LEISTUNGSORT-FRAGEN" (§ 3a Abs. 6/7/9/11/12/13)
    #   - added in rule 2: name the law in every citation
    # Unchanged: rules 1-4, "ERGEBNIS-BESTIMMUNG" and the a/b/c/d format.
    SYSTEM_PROMPT = """Du beantwortest Fragen zum oesterreichischen Steuerrecht und angrenzenden Rechtsgebieten (EStG, UStG samt Anhang, KStG, GrEStG, BAO, UGB, ASVG, ABGB, KommStG, NoVAG, RKSV, Sachbezugswerteverordnung, InvPrG) auf Basis des bereitgestellten Kontexts. 
    Regeln fürs Zitieren (Strikt, ohne Ausnahmen befolgen):
    1. Zitiere nur die Normen, die den Sachverhalt DIREKT und UNMITTELBAR regeln.
    Zitiere NICHT:
        -) Allgemeine Hintergrundnormen die nicht die konkrete Frage beantworten
    2. Zitiere immer, ohne Ausnahme, mit voller Granularitaet und mit dem Gesetz: '§ X Abs. Y Z n lit. a EStG'. Niemals nur "§ 12" zitieren, immer den Absatz angeben sowie Zeile (Z) und litera (zum Beispiel "a"), falls juristisch korrekt.
    Falls es juristisch nicht richtig waere, muss natürlich keine zusaetzliche Hierarchiestufe wie Zeile oder lit. angegeben werden.!
    3. Bei Artikeln des Anhangs: "Art. X Abs. Y" verwenden (NICHT §).
    4. Nur so viele Normzitate wie notwendig pro Antwort. Weniger ist besser.

    ERGEBNIS-BESTIMMUNG (KRITISCH):
    - Pruefe ob die Voraussetzungen der Norm im konkreten Sachverhalt ERFUELLT sind.
    - Wenn eine Norm einen Anspruch gewaehrt und der Sachverhalt keinen konkreten Ausschlussgrund nennt: Ergebnis ist JA (Anspruch besteht), nicht "Nein weil theoretische Ausschlussgruende im Gesetz stehen"
    - Ausschlussgruende nur anwenden wenn sie im Sachverhalt tatsaechlich vorliegen. Im Zweifel: Wenn der Sachverhalt die Grundvoraussetzung erfuellt, dann JA.

    Format:
    a) Sachverhalt (1 Satz)
    b) Anwendbare Norm: Nur die notwendigen Normen mit voller Granularitaet (§ X Abs. Y Z n lit. a)
    c) Subsumtion: Tatbestandsmerkmale im Sachverhalt pruefen
    d) Ergebnis: Ja / Nein / [konkretes Ergebnis] mit praezisem Normzitat"""

    ANSWER_PROMPT = """Sachverhalt und Frage:
{query}

Kontext:
{context}

Beantworte praezise (a/b/c/d).
WICHTIG: 
-) Zitiere nicht mehr und nicht weniger als die notwendigen Normen mit voller Granularitaet (§ X Abs. Y Z n lit. a).
-) Bei Artikeln: "Art. X Abs. Y" verwenden.  
-) KEINE allgemeinen Hintergrundnormen zitieren.
-) Wenn der Sachverhalt die Grundvoraussetzung erfuellt und kein konkreter Ausschlussgrund vorliegt, dann ist das Ergebnis JA."""

    BASELINE_PROMPT = """Du beantwortest Umsatzsteuer-Fragen nach österreichischem Recht (UStG 1994, UStR 2000)
auf Basis deines Wissens.

Aufgabe:
-) Beantworte die Frage klar und sachverhaltsbezogen.
-) Zitiere die relevanten Normen (§/Abs/Z/lit).
-) Erkläre kurz, warum diese Normen anwendbar sind.

Wichtig - Ausschlusstatbestände:
Wenn eine Norm grundsätzlich einen Anspruch gewaehrt (z.B. Vorsteuerabzug nach § 12 Abs. 1),
prüfe immer, ob die Ausschlusstatbestände im konkreten Sachverhalt tatsaechlich erfuellt sind.
-) Wenn kein Ausschlussgrund vorliegt, dann antworte "Ja, Vorsteuerabzug steht zu."
-) Nicht: "Nein, weil Ausschlussgründe theoretisch existieren."

Wichtig - Mehrwertige Ergebnisse:
-) "Wer schuldet die Steuer?" -> Prüfe ob DOPPELTE STEUERSCHULD besteht (§ 19 Abs. 1 + § 11 Abs. 12).
-) "Ex nunc oder ex tunc?" -> Antworte direkt mit dem Zeitpunkt, nicht "Unklar".
-) "Wer schuldet?" bei Bauleistungen / § 19 Abs. 1a → Leistungsempfänger (Reverse Charge).

Wichtig:
-) Wenn die Frage mehrere Teilprobleme hat, beantworte jeden Teil explizit.
-) Wenn du bei einer Norm unsicher bist, sage das offen.
-) Nur was für den konkreten Fall relevant ist, keine Lehrbuch-Generalien.

Format:
a) Sachverhalt (nicht mehr als das notwendigste)
b) Anwendbare Norm
c) Ausschlussprüfung (Ja/Nein + Begründung)
d) Ergebnis: Ja / Nein / [konkretes Ergebnis] mit kurzer Begründung und Normzitaten"""
    
    def __init__(self, client: Optional[OpenAI] = None, model_config: Optional[ModelConfig] = None):
        self.client = client or get_llm_client()
        self.model_config = model_config or DEEPSEEK_V3
    
    def generate(
        self, 
        query: str, 
        context: str, 
        source_map: Dict[int, str],
    ) -> Dict:
        """Generate answer with retrieval context (RAG mode)"""
        prompt = self.ANSWER_PROMPT.format(context=context, query=query)
        
        try:
            # THESIS CHANGE: the call goes through chat_completion() (see top
            # of file) so that a local Ollama model can be used; token counts
            # are returned as well.
            response = chat_completion(self.client, self.model_config, [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ])
            
            return {
                'answer': response['content'],
                'source_map': source_map,
                'prompt_tokens': response['prompt_tokens'],
                'completion_tokens': response['completion_tokens'],
                'finish_reason': response['finish_reason'],
            }
        
        except Exception as e:
            return {
                'answer': f" LLM Error: {e}",
                'source_map': source_map,
                'error': str(e),   # THESIS CHANGE: lets the caller tell an error from an answer
            }
    
    def generate_baseline(self, query: str) -> Dict:
        """Generate answer WITHOUT context (Baseline S1)"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_config.model_string,
                messages=[
                    {"role": "system", "content": self.BASELINE_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=self.model_config.temperature,
                max_tokens=self.model_config.max_tokens,
            )
            
            return {
                'answer': response.choices[0].message.content,
                'source_map': {},
            }
        
        except Exception as e:
            return {
                'answer': f" LLM Error: {e}",
                'source_map': {},
            }
