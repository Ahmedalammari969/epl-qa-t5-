!pip install -q requests beautifulsoup4 pandas tqdm lxml tenacity fake_useragent

import os, re, json, time, requests, pandas as pd, random
from tqdm import tqdm
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential
from fake_useragent import UserAgent

date = input("enter the year ")
# ---------------- إعدادات -----------------
BASE_URL   = "https://understat.com"
LEAGUE_URL = f"https://understat.com/league/La_liga/{date}"
SAVE_DIR   = f"/content/drive/MyDrive/understat_output_La_liga_{date}"
CACHE_MD   = os.path.join(SAVE_DIR, "cache_md")
TEMP_CSV   = os.path.join(SAVE_DIR, f"temp_details{date}.csv")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CACHE_MD, exist_ok=True)

ua = UserAgent()
def rnd_headers():
    return {
        "User-Agent": ua.random,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate",
        "Connection": "keep-alive",
        "Referer": "https://understat.com/",
        "DNT": "1"
    }

session = requests.Session()

@retry(stop=stop_after_attempt(7),
       wait=wait_exponential(multiplier=3, min=5, max=30),
       reraise=True)
def get_soup(url):
    time.sleep(random.uniform(3, 6))
    r = session.get(url, headers=rnd_headers(), timeout=20)
    if r.status_code == 503:
        raise requests.HTTPError("503 from server")
    r.raise_for_status()
    return BeautifulSoup(r.text, "lxml")

def parse_json(soup, kw):
    for sc in soup.find_all("script"):
        if sc.string and kw in sc.string:
            m = re.search(rf"{kw}\s*=\s*JSON\\.parse\('(.+?)'\)", sc.string)
            if m:
                return json.loads(m.group(1).encode("utf-8").decode("unicode_escape"))
    return {}

def safe_items(obj):

    if isinstance(obj, dict):
        return obj.items()
    if isinstance(obj, list):
        return enumerate(obj)
    return iter([])

# ---------- 1) جدول المباريات ----------
print("⏳ Step1: scraping league matches...")
soup = get_soup(LEAGUE_URL)
data = parse_json(soup, "datesData")
matches = []

for it in data:
    if not isinstance(it, dict):
        continue
    ht, at = it.get("h") or {}, it.get("a") or {}
    goals  = it.get("goals") or {}
    xg     = it.get("xG") or {}
    matches.append({
        "match_id"  : it.get("id"),
        "date"      : it.get("datetime"),
        "home"      : ht.get("title"),
        "away"      : at.get("title"),
        "home_goals": goals.get("h"),
        "away_goals": goals.get("a"),
        "home_xG"   : xg.get("h"),
        "away_xG"   : xg.get("a")
    })

mdf = pd.DataFrame(matches)
mdf.to_csv(os.path.join(SAVE_DIR, f"understat_matches{date}.csv"), index=False)
print(f"✅ Saved {len(mdf)} matches")

# ---------- 2) تفاصيل المباراة  ----------
print("⏳ Step2: scraping match details (resumable)...")

# نقرأ ماكتبه سابقاً إن وُجد
details_rows = []
if os.path.isfile(TEMP_CSV):
    details_rows = pd.read_csv(TEMP_CSV).to_dict("records")
done_ids = {r["match_id"] for r in details_rows}

for _, m in tqdm(mdf.iterrows(), total=len(mdf)):
    mid = m["match_id"]
    if mid in done_ids:
        continue

    cache_file = os.path.join(CACHE_MD, f"m{mid}.json")
    if os.path.exists(cache_file):
        match_ev = json.load(open(cache_file, encoding="utf-8"))
    else:
        try:
            msoup = get_soup(f"{BASE_URL}/match/{mid}")
        except requests.HTTPError as e:
            print(f"⚠️  تخطي المباراة {mid} بعد 7 محاولات: {e}")
            continue
        shots = parse_json(msoup, "shotsData") or {}
        rost = parse_json(msoup, "rostersData") or {}
        match_ev = {"shots": shots, "rosters": rost}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(match_ev, f, ensure_ascii=False)

    # معالجة shots
    for side, arr in safe_items(match_ev.get("shots", {})):
        if isinstance(arr, list):
            for sh in arr:
                details_rows.append({
                    "match_id": mid,
                    "date": m["date"],
                    "home": m["home"],
                    "away": m["away"],
                    "player": sh.get("player"),
                    "team": sh.get("h_a"),
                    "minute": sh.get("minute"),
                    "xG": sh.get("xG"),
                    "result": sh.get("result"),
                    "situation": sh.get("situation"),
                    "shotType": sh.get("shotType"),
                    "type": "shot"
                })

    # معالجة rosters
    for side, roster in safe_items(match_ev.get("rosters", {})):
        if isinstance(roster, list):
            for pl in roster:
                details_rows.append({
                    "match_id": mid,
                    "date": m["date"],
                    "home": m["home"],
                    "away": m["away"],
                    "player": pl.get("player"),
                    "team": side,
                    "minute": None,
                    "xG": pl.get("xG"),
                    "result": None,
                    "situation": None,
                    "shotType": None,
                    "type": "roster",
                    "time": pl.get("time"),
                    "position": pl.get("position"),
                    "yellow": pl.get("yellow_card"),
                    "red": pl.get("red_card"),
                    "goals": pl.get("goals"),
                    "own_goals": pl.get("own_goals"),
                    "xA": pl.get("xA")
                })

pd.DataFrame(details_rows).to_csv(TEMP_CSV, index=False, encoding="utf-8-sig")


final_path = os.path.join(SAVE_DIR, f"understat_match_details_lag{date}.csv")
pd.DataFrame(details_rows).to_csv(final_path, index=False, encoding="utf-8-sig")
print(f"✅ Saved {len(details_rows)} detail rows → {final_path}")

# ---------- 3) إحصائيات اللاعبين ----------
print("⏳ Step3: scraping players stats...")
p_data = parse_json(soup, "playersData") or {}
prows = []

for pid, st in safe_items(p_data):
    if isinstance(st, dict):
        prows.append({
            "player_id": pid,
            "player_name": st.get("player_name"),
            "team": st.get("team"),
            "position": st.get("position"),
            "games": st.get("games"),
            "time": st.get("time"),
            "goals": st.get("goals"),
            "xG": st.get("xG"),
            "xA": st.get("xA"),
            "assists": st.get("assists"),
            "shots": st.get("shots"),
            "key_passes": st.get("key_passes"),
            "yellow": st.get("yellow_cards"),
            "red": st.get("red_cards"),
            "npg": st.get("npg"),
            "npxG": st.get("npxG"),
            "xGChain": st.get("xGChain"),
            "xGBuildup": st.get("xGBuildup")
        })

pdf = pd.DataFrame(prows)
players_path = os.path.join(SAVE_DIR, f"understat_players{date}.csv")
pdf.to_csv(players_path, index=False, encoding="utf-8")

print(f"✅ Saved {len(pdf)} players → {players_path}")
