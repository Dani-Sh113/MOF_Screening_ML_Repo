"""Pull every MOFX-DB structure inside the paper's pore window, with its isotherms.

Window: PLD 3.3-4.6 A, LCD 3.0-4.5 A, the same pore window used in the paper.
Databases: hMOF, CoREMOF 2019, CoREMOF 2014, Tobacco.

Resumable: each page is written to disk as it arrives and skipped if already present.

Output: mofxdb_pages/<db>_page<N>.json (raw API pages, not included in this repository)
        mofxdb_window_index.csv
"""
import json, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "mofxdb_pages"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://mof.tech.northwestern.edu/mofs.json"
WINDOW = "pld_min=3.3&pld_max=4.6&lcd_min=3.0&lcd_max=4.5"
DBS = ["hMOF", "CoREMOF 2019", "CoREMOF 2014", "Tobacco"]

rows = []
for db in DBS:
    page, pages = 1, 1
    while page <= pages:
        f = OUT / f"{db.replace(' ', '_')}_page{page}.json"
        if f.exists():
            d = json.loads(f.read_text())
        else:
            url = f"{BASE}?database={urllib.parse.quote(db)}&{WINDOW}&page={page}"
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=180) as r:
                        d = json.load(r)
                    break
                except Exception as e:
                    print(f"  retry {attempt+1} for {db} page {page}: {e}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                print(f"  giving up on {db} page {page}", flush=True)
                break
            f.write_text(json.dumps(d))
            time.sleep(1)
        pages = d.get("pages", 1)
        for m in d.get("results", []):
            iso = m.get("isotherms", [])
            gases = sorted({f"{a.get('name')}@{i.get('temperature')}K"
                            for i in iso for a in i.get("adsorbates", [])})
            rows.append({"database": db, "name": m.get("name"), "id": m.get("id"),
                         "pld": m.get("pld"), "lcd": m.get("lcd"),
                         "void_fraction": m.get("void_fraction"),
                         "sa_m2g": m.get("surface_area_m2g"),
                         "sa_m2cm3": m.get("surface_area_m2cm3"),
                         "elements": "|".join(sorted(e.get("name", str(e)) if isinstance(e, dict) else str(e)
                                                    for e in (m.get("elements") or []))),
                         "n_isotherms": len(iso),
                         "gas_at_T": "|".join(gases),
                         "has_CO2_298": int(any("CarbonDioxide@298" in g for g in gases)),
                         "has_H2_298": int(any("Hydrogen@298" in g for g in gases))})
        print(f"{db}: page {page}/{pages}, running total {len(rows)}", flush=True)
        page += 1

df = pd.DataFrame(rows)
df.to_csv(Path(__file__).resolve().parent / "mofxdb_window_index.csv",
          index=False)
print("\n==== structures inside the window ====")
print(df.groupby("database").agg(n=("name", "size"),
                                 with_CO2_298=("has_CO2_298", "sum"),
                                 with_H2_298=("has_H2_298", "sum")).to_string())
