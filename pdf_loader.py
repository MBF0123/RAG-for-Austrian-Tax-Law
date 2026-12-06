"""
pdf_loader.py - read a RIS statute PDF and hand it to Krupalek's parser.

NEW FILE (not part of Krupalek's repository).

Why it is needed
  Krupalek's UStGParser reads RTF exports from RIS, where every Absatz, Ziffer
  and litera is ONE line. The thesis uses the RIS PDFs that the judge pipeline
  already uses (judge-evaluation/data/Gesetze, Fassung vom 31.05.2026). pypdf
  breaks PDF text into printed lines of about 100 characters, so a single
  Absatz is spread over several lines.

What it does
  It turns the PDF text back into the line format the RTF export has, so that
  Krupalek's parser (parsers.py, UStGParser._process_line) can be used as is:

    1. PDF -> text with pypdf            (same call as judge step 02b)
    2. remove RIS page headers/footers   (same regex as judge step 03)
    3. cut the text into one block per § (same rule as judge step 02b: from
       one "§ N." to the next; if a number occurs twice - table of contents
       and real text - keep the longest block)
    4. cut off annexes after the last § and the RIS notes between two §§
    5. join the wrapped lines: a new line starts only at "§ N.", "(1)",
       an indented " 1." (Ziffer) or an indented " a)" (litera).
       In pypdf's output real Ziffern/litterae are indented by a space and
       wrapped text lines are not; that is how "1. Jänner 2025" at the start
       of a wrapped line is told apart from "Ziffer 1".

  Result: a list of lines, e.g.
      "Sonstige Leistung"                       <- heading of the §
      "§ 3a. (1) Sonstige Leistungen sind ..."
      "(1a) Einer sonstigen Leistung ..."
      "1. Die Verwendung eines ..."
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1-3: same text extraction and § split as the judge pipeline
# ---------------------------------------------------------------------------

def pdf_to_text(pdf_path) -> str:
    """Identical to judge-evaluation/scripts/02b_extract_paragraphs.py."""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() for page in reader.pages)


def clean_legal_text(text: str) -> str:
    """Identical to clean_legal_text() in judge-evaluation/scripts/03_build_prompt.py."""
    text = re.sub(r"[ \t]*Bundesrecht konsolidiert[ \t]*\n", "", text)
    text = re.sub(r"[ \t]*www\.ris\.bka\.gv\.at[ \t]+Seite \d+ von \d+[ \t]*(\n|$)", "", text)
    return text.strip()


PARA_START = re.compile(r"^§ (\d+[a-z]?)\.", re.MULTILINE)   # "§ 25." at line start


def split_text(text: str, pattern=PARA_START) -> Dict[str, str]:
    """Identical to split_text() in judge step 02b. Only used to check that
    this loader and the judge pipeline see the same § texts."""
    starts = list(pattern.finditer(text))
    parts = {}
    for i, match in enumerate(starts):
        number = match.group(1)
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        part = text[match.start():end].strip()
        if len(part) > len(parts.get(number, "")):
            parts[number] = part
    return parts


# ---------------------------------------------------------------------------
# 4: things between and after the §§ that are not legal text
# ---------------------------------------------------------------------------

BEACHTE = "Beachte für folgende Bestimmung"          # RIS note about the next §
STRUCTURE_HEADING = re.compile(                      # "2. TEIL", "1. Abschnitt", ...
    r"^\s*(\d+\.|[IVX]+\.)?\s*(TEIL|Teil|ABSCHNITT|Abschnitt|UNTERABSCHNITT|Unterabschnitt|"
    r"HAUPTSTÜCK|Hauptstück|ABTEILUNG|Abteilung|Artikel [IVX\d]+)\b.{0,80}$")
APPENDIX_START = re.compile(r"^(Anlage( \d+[a-z]?)?|Anhang|Artikel [IVX\d]+\.?)[ \t]*$", re.MULTILINE)


def is_title(line: str) -> bool:
    """The same test Krupalek's parser uses to recognise a § heading
    (parsers.py, "Title detection"). A heading is only passed on if his parser
    will recognise it; otherwise it would be glued to the previous §."""
    s = line.strip()
    return (5 < len(s) < 120 and s[0].isupper() and not s.endswith(".")
            and not s.startswith("(") and "§" not in s
            and not re.match(r"^\d+\.?\s", s))


def cut_appendix(text: str) -> Tuple[str, int]:
    """Cut everything after the last § that does not belong to it: annexes
    ("Anlage 1") and the texts of old amending acts ("Artikel I").
    Returns (text, number of characters removed)."""
    starts = list(PARA_START.finditer(text))
    if not starts:
        return text, 0
    m = APPENDIX_START.search(text, starts[-1].end())
    if not m:
        return text, 0
    return text[:m.start()], len(text) - m.start()


def strip_tail(block: str) -> Tuple[str, str]:
    """Split a § block into (body, heading of the NEXT §).
    Between two §§ RIS prints optional "Beachte ..." notes and then the heading
    of the next §. Because a block runs until the next "§ N.", these lines sit
    at the end of the previous block."""
    lines = block.rstrip().split("\n")
    heading = ""
    for i in range(len(lines) - 1, max(len(lines) - 8, 0) - 1, -1):
        if lines[i].strip().startswith(BEACHTE):
            tail = [l for l in lines[i + 1:] if l.strip()]
            lines = lines[:i]
            if tail and is_title(tail[-1]):
                heading = tail[-1].strip()
            break
    else:
        while lines and not lines[-1].strip():
            lines.pop()
        # the last line is a heading only if the line before it ends a sentence
        if (len(lines) >= 2 and is_title(lines[-1])
                and lines[-2].rstrip().endswith((".", ";", ":", ")"))):
            heading = lines.pop().strip()
    while lines and (not lines[-1].strip() or STRUCTURE_HEADING.match(lines[-1])):
        lines.pop()
    return "\n".join(lines), heading


def split_law(raw_text: str) -> List[Tuple[str, str, str]]:
    """[(§ number, heading, body)] in the order of the statute."""
    text, _ = cut_appendix(clean_legal_text(raw_text))
    starts = list(PARA_START.finditer(text))
    best = {}                      # number -> (position, heading, body, block length)
    previous_heading = ""
    for i, match in enumerate(starts):
        number = match.group(1)
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        block = text[match.start():end].strip()
        body, next_heading = strip_tail(block)
        if len(block) > best.get(number, (0, "", "", 0))[3]:
            best[number] = (match.start(), previous_heading, body, len(block))
        previous_heading = next_heading
    return [(n, v[1], v[2]) for n, v in sorted(best.items(), key=lambda kv: kv[1][0])]


# ---------------------------------------------------------------------------
# 5: join wrapped lines
# ---------------------------------------------------------------------------

NEW_ABSATZ = re.compile(r"^\s?\(\d+[a-z]?\)\s")                      # "(1) ", "(1a) "
NEW_ZIFFER = re.compile(r"^\s+\d{1,3}[a-z]?\.\s+(?!\d{4}[\.\s])")    # " 1. ", " 4a. " (indented)
NEW_LITERA = re.compile(r"^\s+[a-z]{1,2}\)\s")                       # " a) ", " aa) " (indented)


def body_to_lines(body: str) -> List[str]:
    """One § block -> one line per §-start / Absatz / Ziffer / litera."""
    out: List[str] = []
    for raw in body.split("\n"):
        if not raw.strip() or STRUCTURE_HEADING.match(raw):
            continue
        starts_unit = (not out or NEW_ABSATZ.match(raw) or NEW_ZIFFER.match(raw)
                       or NEW_LITERA.match(raw))
        if starts_unit:
            out.append(raw.strip())
        else:
            out[-1] += " " + raw.strip()
    # pypdf writes "§  4 Abs.  2" with double spaces
    return [re.sub(r"[ \t]{2,}", " ", line) for line in out]


def pdf_text_to_lines(raw_text: str) -> List[str]:
    """Full text of one law -> lines in the format of the RIS RTF export."""
    lines: List[str] = []
    for number, heading, body in split_law(raw_text):
        if heading:
            lines.append(heading)
        lines.extend(body_to_lines(body))
    return lines


def load_pdf_lines(pdf_path, cache_dir=None) -> List[str]:
    """PDF -> lines. If cache_dir is given, the extracted text is saved there
    as <name>.txt and reused next time (pypdf needs ~1 minute for all laws)."""
    pdf_path = Path(pdf_path)
    text = None
    if cache_dir:
        cache = Path(cache_dir) / (pdf_path.stem + ".txt")
        if cache.exists() and cache.stat().st_mtime >= pdf_path.stat().st_mtime:
            text = cache.read_text(encoding="utf-8")
    if text is None:
        text = pdf_to_text(pdf_path)
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            cache.write_text(text, encoding="utf-8")
    return pdf_text_to_lines(text)
