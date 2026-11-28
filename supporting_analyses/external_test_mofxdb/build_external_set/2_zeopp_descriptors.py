"""Compute the 13 descriptors used in the paper for the unseen MOFX-DB structures.

The definitions and Zeo++ flags are the ones used for the MOSAEC-DB set. MOFX-DB's own
textural properties are not used, because they were computed with a different probe.

  LCD, PLD        network -ha -res out.res file.cif        Di and Df
  ASA_A^2         network -ha -sa  1.45 1.45 500 file.cif  field ASA_A^2
  Pv, porosity    network -ha -vol 0.0  0.0  2000 file.cif fields AV_cm^3/g, AV_Volume_fraction
  C% H% N% O% Metal% Halogen%   pymatgen composition, percent of total atom count
  TDU             1 + C - H/2 - X/2 + N/2   on raw unit-cell atom counts

Resumable: a structure already present in the output csv is skipped.

Run:  python 2_zeopp_descriptors.py   (needs the Zeo++ `network` binary on PATH and the
      MOFX-DB CIF files in ./cifs, which are not included in this repository)
"""
import csv, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
from pymatgen.core.structure import Structure

HERE = Path(__file__).resolve().parent
CIF_DIR = HERE / "cifs"
OUT_CSV = HERE / "mofxdb_descriptors.csv"
EXCLUDE = {"hMOF-36697", "hMOF-36707", "hMOF-6002984"}   # already in our 351-structure hMOF set

NETWORK = shutil.which("network")
if not NETWORK:
    sys.exit("Zeo++ `network` not found on PATH.")

METALS = {'Li','Be','Na','Mg','Al','K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn',
 'Ga','Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn','Cs','Ba','La','Ce',
 'Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu','Hf','Ta','W','Re','Os','Ir',
 'Pt','Au','Hg','Tl','Pb','Bi','Po','Fr','Ra','Ac','Th','Pa','U','Np','Pu','Am','Cm','Bk','Cf',
 'Es','Fm','Md','No','Lr','Rf','Db','Sg','Bh','Hs','Mt','Ds','Rg','Cn','Nh','Fl','Mc','Lv','Ts'}
HALOGENS = {'F','Cl','Br','I','At'}

FIELDS = ["mof_id","C%","H%","N%","O%","Metal%","Halogen%","TDU",
          "ASA_A^2","Pv","porosity","LCD","PLD","LCD/PLD_ratio"]


def zeo(args, cif, workdir):
    subprocess.run([NETWORK, "-ha"] + args + [str(cif)], cwd=workdir,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)


def grab(text, key):
    m = re.search(re.escape(key) + r":?\s+([-\d.eE+]+)", text)
    return float(m.group(1)) if m else None


def geometry(cif):
    """Three Zeo++ passes with the same flags as the MOSAEC-DB set."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        local = td / cif.name
        shutil.copy(cif, local)

        zeo(["-res", "o.res"], local, td)
        res = (td / "o.res")
        lcd = pld = None
        if res.exists():
            p = res.read_text().split()
            # format: <name> Di Df Dif
            if len(p) >= 4:
                lcd, pld = float(p[1]), float(p[2])

        zeo(["-sa", "1.45", "1.45", "500"], local, td)
        sa = next(td.glob("*.sa"), None)
        asa = grab(sa.read_text(), "ASA_A^2") if sa else None

        zeo(["-vol", "0.0", "0.0", "2000"], local, td)
        vol = next(td.glob("*.vol"), None)
        pv = por = None
        if vol:
            t = vol.read_text()
            pv, por = grab(t, "AV_cm^3/g"), grab(t, "AV_Volume_fraction")
    return lcd, pld, asa, pv, por


def chemistry(cif):
    s = Structure.from_file(str(cif))
    el = s.composition.get_el_amt_dict()
    n = s.composition.num_atoms
    C, H, N, O = (el.get(x, 0) for x in ("C", "H", "N", "O"))
    metal = sum(v for k, v in el.items() if k in METALS)
    hal = sum(v for k, v in el.items() if k in HALOGENS)
    return {"C%": 100*C/n, "H%": 100*H/n, "N%": 100*N/n, "O%": 100*O/n,
            "Metal%": 100*metal/n, "Halogen%": 100*hal/n,
            "TDU": 1 + C - H/2 - hal/2 + N/2}


done = set()
if OUT_CSV.exists():
    done = set(pd.read_csv(OUT_CSV)["mof_id"].astype(str))
    print(f"resuming, {len(done)} already computed")

cifs = [p for p in sorted(CIF_DIR.glob("*.cif"))
        if p.stem not in EXCLUDE and p.stem not in done]
print(f"{len(cifs)} structures to process")

new = not OUT_CSV.exists()
with OUT_CSV.open("a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for i, cif in enumerate(cifs, 1):
        try:
            lcd, pld, asa, pv, por = geometry(cif)
            row = {"mof_id": cif.stem, "ASA_A^2": asa, "Pv": pv, "porosity": por,
                   "LCD": lcd, "PLD": pld,
                   "LCD/PLD_ratio": (lcd/pld) if (lcd and pld) else None}
            row.update(chemistry(cif))
            w.writerow(row)
            fh.flush()
        except Exception as e:
            print(f"  FAILED {cif.stem}: {e}", flush=True)
        if i % 25 == 0:
            print(f"  {i}/{len(cifs)}", flush=True)

d = pd.read_csv(OUT_CSV)
print(f"\ndone: {len(d)} structures")
print(d[["ASA_A^2","Pv","porosity","LCD","PLD","TDU"]].describe().round(3).to_string())
