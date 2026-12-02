"""
make_statements.py
------------------
Turns the "Who Defines Water Hyacinth" sheet into data for the storyboard.

  1. Download the sheet's "Statements" tab as CSV and save it here as
     text_statements.csv (one row = one statement, coded by hand).
  2. Run:   python3 make_statements.py
  3. It writes statements.js, which index.html (text petal) and words.html
     (the network) both load.

THE TEXT MINING STEP (section 2 below)
The sheet's "Term used" column is my own reading. On top of that, this
script searches every quote for a fixed list of words (TERMS). That search
is the same for every speaker, so it is fair and repeatable: anyone can run
it again on the same sheet and get the same lines in the network.
A term only counts if the word is IN THE QUOTE ITSELF, so if a fisher never
says "invasive", no fisher is linked to "invasive", even if a journalist
calls the plant invasive in the same article.

It also looks for ACTORS that are named in a quote but never speak in the
sheet (e.g. "the government"). They become "ghost" nodes in the network.
"""
import csv, json, re
from collections import Counter, defaultdict

# ---------------------------------------------------------------------
# 1. READ THE SHEET
# ---------------------------------------------------------------------
rows = list(csv.DictReader(open("text_statements.csv", encoding="utf-8")))
rows = [r for r in rows if r["Quote"].strip()]          # skip empty numbered rows
# Only statements that describe the plant as harmful, beneficial or both go on
# the storyboard. Rows coded otherwise (or not coded) stay in the sheet but are left out.
FRAMINGS = ("Harmful", "Both", "Beneficial")
left_out = [r for r in rows if r["Framing"] not in FRAMINGS]
rows = [r for r in rows if r["Framing"] in FRAMINGS]
for r in left_out:
    print(f"left out #{r['#']} ({r['Framing'] or 'not coded'}): {r['Quote'][:60]}")

# ---------------------------------------------------------------------
# 2. THE WORDS WE SEARCH FOR (a regular expression for each)
#    \b = start of a word, so "remov" finds remove, removed, removing.
#    group: what kind of word it is (only used for its colour/position).
# ---------------------------------------------------------------------
TERMS = [
    {"term": "invasive",  "re": r"\binvasiv",      "group": "label"},
    {"term": "problem",   "re": r"\bproblem",      "group": "label"},
    {"term": "threat",    "re": r"\bthreat",       "group": "label"},
    {"term": "weed",      "re": r"\bweed",         "group": "label"},
    {"term": "terror",    "re": r"\bterror",       "group": "label"},
    {"term": "material",  "re": r"\bmaterial",     "group": "use"},
    {"term": "benefit",   "re": r"\bbenefit",      "group": "use"},
    {"term": "versatile", "re": r"\bversatile",    "group": "use"},
    {"term": "harvest",   "re": r"\bharvest",      "group": "work"},
    {"term": "remove",    "re": r"\bremov",        "group": "work"},
    {"term": "pollution", "re": r"\bpollut",       "group": "cause"},
    {"term": "livelihood","re": r"\blivelihood",   "group": "work"},
]

# Actors that may be NAMED in a quote without speaking themselves
ACTORS = [
    {"actor": "Government", "re": r"\bgovernment"},
]

def short_source(link):
    """'Basu et al., Informatics 8:38. https://…' -> ('Basu et al., Informatics 8:38', 'https://…')"""
    m = re.search(r"https?://\S+", link or "")
    url = m.group(0) if m else ""
    title = (link or "").replace(url, "").strip(" .")
    return title, url

statements = []
for r in rows:
    quote = r["Quote"].strip()
    found = [t["term"] for t in TERMS if re.search(t["re"], quote, re.I)]
    named = [a["actor"] for a in ACTORS if re.search(a["re"], quote, re.I)]
    title, url = short_source(r["Title / link"])
    statements.append({
        "id": int(r["#"]),
        "quote": quote,
        "speaker": r["Speaker"],
        "source": r["Source type"],
        "framing": r["Framing"],
        "termCoded": r["Term used"],          # my reading (from the sheet)
        "action": r["Action implied"],
        "place": r["Place"],
        "year": r["Year"],
        "title": title,
        "url": url,
        "found": r["How I found it"],
        "terms": found,                        # found by the search above
        "names": named,                        # actors named but not speaking
    })

# ---------------------------------------------------------------------
# 3. COUNTS: which speaker uses which word (printed, and saved for the page)
# ---------------------------------------------------------------------
speakers = Counter(s["speaker"] for s in statements)
use = defaultdict(Counter)
for s in statements:
    for t in s["terms"]:
        use[t][s["speaker"]] += 1

print(len(statements), "statements")
for sp, n in speakers.most_common():
    print(f"  {sp:22s} {n}")
print("\nwho uses which word:")
for t in TERMS:
    if use[t["term"]]:
        print(f"  {t['term']:11s}", dict(use[t["term"]]))
speaking = set(speakers)
for a in ACTORS:
    who = [s["id"] for s in statements if a["actor"] in s["names"]]
    if who and a["actor"] not in speaking:
        print(f"\n{a['actor']}: never speaks, named in statement(s) {who}")

out = {
    "statements": statements,
    "terms": [t for t in TERMS if use[t["term"]]],      # only words that appear
    "actors": [a["actor"] for a in ACTORS
               if a["actor"] not in speaking and any(a["actor"] in s["names"] for s in statements)],
}
with open("statements.js", "w", encoding="utf-8") as f:
    f.write("// Generated by make_statements.py from text_statements.csv. Do not edit by hand.\n")
    f.write("window.STATEMENTS = " + json.dumps(out, ensure_ascii=False, indent=1) + ";\n")
print("\nsaved statements.js")
