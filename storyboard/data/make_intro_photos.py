"""
make_intro_photos.py
--------------------
Picks the photos for the opening of the storyboard (the title, then photos
appearing behind it) from the GBIF download "GBIF hyacinth images"
(a Darwin Core Archive: occurrence.txt + multimedia.txt).

  Run from this folder:   python3 make_intro_photos.py
  It writes intro_photos.js, which index.html loads.

  HOW THE CLOSE-UPS ARE CHOSEN (two steps)
    STEP 1  python3 make_intro_photos.py --candidates
            lists every flowering iNaturalist photo -> intro_candidates.json
    STEP 2  score_closeups.js (run in a browser that can load iNaturalist
            photos) measures, for each small thumbnail, the share of pixels that
            are lavender/violet (the flower's colour) -> intro_closeup_scores.json
    Then this script takes the photos with the highest share: close-ups of the
    flower score high, photos of mats, grass and ponds score low.

HOW MANY
  As many images as there are squares that hold data in the flower today
  (ILORA cells + historical records + quotes), so that, later, each image can
  become one square. 4 of them are the botanical drawings saved in
  images/intro (added by index.html), the rest come from here.

WHAT IT PICKS
  - close-up photos of the flower from iNaturalist (people's phone photos):
    only observations tagged as flowering, ranked by how much of the photo is
    lavender (see STEP 2 below), and
  - herbarium sheets (pressed, dried specimens kept in museums), oldest first,
  - some photos of the plant not flowering (mats, grass, ponds), and a few
    photos of people living with it, picked by hand (PEOPLE).
  Only openly licensed images are used (CC0, CC BY, CC BY-NC), and every
  photo keeps its author, licence, year and country so the page can credit it.
  The photos are not downloaded: the page loads them from their own websites
  (so the presentation needs internet).
"""
import csv, json, random, sys, os

csv.field_size_limit(10**9)
SRC = "GBIF hyacinth images/"

# How many squares hold data in the flower right now (read from the data files)
def js_value(path, name):
    """Reads the value of `window.NAME = ...` from one of our generated .js files."""
    text = open(path, encoding="utf-8").read()
    start = text.index("=", text.index("window." + name)) + 1
    while text[start].isspace():
        start += 1
    return json.JSONDecoder().raw_decode(text, start)[0]
N_DATA = (len(js_value("map2_cells.js", "MAP2_DATA")["cells"])       # ILORA cells
          + len(js_value("history_records.js", "HISTORY_RECORDS"))   # historical records
          + len(js_value("statements.js", "STATEMENTS")["statements"]))  # quotes
N_DRAWINGS = 4          # the drawings in images/intro (added by index.html)
N_SHEETS = 60           # herbarium sheets, the oldest first
N_MATS = 40             # photos of the plant NOT flowering: mats, grass, ponds (picked at random)
# Photos of people living with the plant, picked by hand after looking through
# ~430 non-flowering photos from India, Bangladesh, East Africa, SE Asia (by GBIF record id)
PEOPLE = [
    "3881352618",       # a man on a boat pulling hyacinth out of the water
    "4438793749",       # herons on a mat, people in the background
    "4867565047",       # houses on stilts over a river with hyacinth
    "6179509837",       # hands holding a flower spike
    "5231488694",       # sunset over a mat that covers the water
]
N_PHOTOS = N_DATA - N_DRAWINGS - N_SHEETS - N_MATS - len(PEOPLE)   # flower close-ups: the rest
N_SPARE = 40            # extra photos, used only if some fail to load (so the grid has no holes)
random.seed(7)          # the same "random" pick every time the script runs
# Photos taken out by hand after looking at them (by GBIF record id)
EXCLUDE = {
    "6552877569",       # a plant in a blue basket on concrete, not the plant in water
}

# 1. Read each record's details (who, when, where, licence) -----------------
occ = {}
with open(SRC + "occurrence.txt", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
    head = next(r)
    ix = {k: i for i, k in enumerate(head)}
    for row in r:
        if len(row) < len(head):
            continue
        g = lambda k: row[ix[k]] if k in ix else ""
        occ[g("gbifID")] = {
            "basis": g("basisOfRecord"), "license": g("license"), "country": g("countryCode"),
            "year": g("year"), "by": g("recordedBy"), "holder": g("rightsHolder"),
            "inst": g("institutionCode"), "repro": g("reproductiveCondition"),
        }

# 2. Which licences we accept (from multimedia.txt, or from the record if empty)
def licence(media_lic, occ_lic):
    s = (media_lic or occ_lic or "").lower().replace("_", "-")
    if "zero" in s or "cc0" in s:
        return "CC0"
    if "by-nc-sa" in s or "by-nc-nd" in s or "by-sa" in s or "by-nd" in s:
        return None                      # keep it simple: only CC0, CC BY, CC BY-NC
    if "by-nc" in s:
        return "CC BY-NC"
    if "/by/" in s or s.startswith("cc-by-4") or s == "cc by 4.0":
        return "CC BY"
    return None

# Museums whose images load reliably on the web
SHEET_HOSTS = ("images.mobot.org", "sweetgum.nybg.org", "collections.nmnh.si.edu",
               "medialib.naturalis.nl", "mediaphoto.mnhn.fr", "iiif.rbge.org.uk")

photos, sheets, others = [], [], []
with open(SRC + "multimedia.txt", encoding="utf-8") as f:
    for m in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        o = occ.get(m["gbifID"])
        url = m["identifier"]
        if not o or not url.startswith("http"):
            continue
        lic = licence(m["license"], o["license"])
        if not lic:
            continue
        item = {
            "id": m["gbifID"], "url": url, "license": lic,
            "by": (m["creator"] or m["rightsHolder"] or o["by"] or o["holder"] or o["inst"]).strip()[:80],
            "year": o["year"], "country": o["country"],
        }
        url = item["url"] = url.replace("http://", "https://")      # the page may be served over https
        host = url.split("/")[2]
        if host == "inaturalist-open-data.s3.amazonaws.com" and o["basis"] == "HUMAN_OBSERVATION":
            item["url"] = url.replace("/original.", "/small.").replace("/large.", "/small.").replace("/medium.", "/small.")   # small (240 px): enough for a grid tile
            item["kind"] = "photo"
            if "flowers" in o["repro"].split("|"):
                photos.append(item)       # tagged as flowering: candidates for the close-ups
            else:
                others.append(item)       # not flowering: mats, ponds, people, boats...
        elif host in SHEET_HOSTS and o["basis"] == "PRESERVED_SPECIMEN":
            item["kind"] = "sheet"
            sheets.append(item)

# STEP 1: list the candidates for scoring, then stop
first = {}
for p in photos:                      # one photo per observation (the first one)
    first.setdefault(p["id"], p)
photos = list(first.values())
others_first = {}
for p in others:                      # one photo per observation here too
    others_first.setdefault(p["id"], p)
others = [p for i, p in others_first.items() if i not in first]
if "--others" in sys.argv:            # a random sample of non-flowering photos, to look through by eye
    random.shuffle(others)
    json.dump([[p["id"], p["url"].split("/photos/")[1]] for p in others[:600]], open("intro_others.json", "w"))
    print(len(others), "non-flowering photos; 600 listed in intro_others.json")
    sys.exit()
if "--candidates" in sys.argv:
    json.dump([[p["id"], p["url"].split("/photos/")[1]] for p in photos], open("intro_candidates.json", "w"))
    print(len(photos), "flowering photos listed in intro_candidates.json")
    sys.exit()

# 3. Pick: the photos with the most flower colour (close-ups); sheets, the oldest first
seen_obs, pick_photos = set(), []
if os.path.exists("intro_closeup_scores.json"):
    score = dict(json.load(open("intro_closeup_scores.json")))      # {gbifID: share of lavender pixels}
    photos = [p for p in photos if p["id"] in score]
    photos.sort(key=lambda p: score[p["id"]])                      # lowest first: picked from the end
    for p in photos:
        p["country"] = "all"                                        # rank by score only, not by country
else:
    random.shuffle(photos)
by_country = {}
for p in photos:
    if p["id"] in seen_obs:           # one photo per observation
        continue
    seen_obs.add(p["id"])
    by_country.setdefault(p["country"], []).append(p)
want = N_PHOTOS + N_SPARE + len(EXCLUDE)   # extra: spares, and some to take out by hand
while len(pick_photos) < want and any(by_country.values()):
    for c in list(by_country):        # take one per country in turn, so no country dominates
        if by_country[c] and len(pick_photos) < want:
            pick_photos.append(by_country[c].pop())

seen_obs = set()
sheets.sort(key=lambda s: int(s["year"]) if s["year"].isdigit() else 9999)
pick_sheets = []
for s in sheets:
    if s["id"] not in seen_obs:
        seen_obs.add(s["id"])
        pick_sheets.append(s)
    if len(pick_sheets) >= N_SHEETS:
        break

# Take out the photos removed by hand (after picking, so the rest of the pick stays the same)
pick_photos = [p for p in pick_photos if p["id"] not in EXCLUDE]
spares = pick_photos[N_PHOTOS:N_PHOTOS + N_SPARE]
pick_photos = pick_photos[:N_PHOTOS]
for p in pick_photos + spares:
    p["flower"] = True                # flower close-ups (index.html pops these open beside the brief)
pick_sheets = [p for p in pick_sheets if p["id"] not in EXCLUDE]

# Non-flowering photos: the hand-picked people photos, then random mats/grass/ponds
people = [p for p in others if p["id"] in PEOPLE]
rest = [p for p in others if p["id"] not in PEOPLE and p["id"] not in EXCLUDE]
random.shuffle(rest)
pick_mats = rest[:N_MATS]
print("people photos found:", len(people), "of", len(PEOPLE))
picked = pick_photos + pick_sheets + pick_mats + people
random.shuffle(picked)                # mixed order for the opening
print(len(photos), "usable iNaturalist photos,", len(sheets), "usable herbarium sheets")
print(N_DATA, "data squares ->", N_PHOTOS, "close-ups +", N_MATS, "mats +", len(PEOPLE), "people +", N_SHEETS, "sheets +", N_DRAWINGS, "drawings")
print("picked", len(pick_photos), "photos and", len(pick_sheets), "sheets;",
      "oldest sheet:", pick_sheets[0]["year"] if pick_sheets else "-")

with open("intro_photos.js", "w", encoding="utf-8") as f:
    f.write("// Generated by make_intro_photos.py from the GBIF Darwin Core Archive. Do not edit by hand.\n")
    f.write("window.INTRO_TILES = %d;   // squares in the grid = squares that hold data in the flower\n" % N_DATA)
    f.write("window.INTRO_PHOTOS = " + json.dumps(picked + spares, ensure_ascii=False, indent=0) + ";   // the spares come last\n")
print("saved intro_photos.js")
