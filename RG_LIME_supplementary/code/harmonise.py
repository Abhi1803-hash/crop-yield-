"""Harmonise the Mendeley 1997-2020 collection (crop_yield.csv) with the DES state-wise estimates
(allcrops.csv = "Crop Profile: State-wise Area, Production & Yield of All Crops 2021-22 to 2025-26").
Run: python harmonise.py  -> ext_train.csv, ext_test.csv"""
"""Harmonise the Mendeley 1997-2020 data and the DES/UPAg 2021-22..2025-26 state-wise estimates."""
import pandas as pd, numpy as np
CROP_MAP = {"Rice": "Rice", "Wheat": "Wheat", "Maize": "Maize", "Barley": "Barley", "Jowar": "Jowar", "Bajra": "Bajra",
            "Ragi": "Ragi", "Small Millets": "Small millets", "Tur": "Arhar/Tur", "Gram": "Gram", "Urad": "Urad",
            "Moong": "Moong(Green Gram)", "Lentil": "Masoor", "Groundnut": "Groundnut", "Castorseed": "Castor seed",
            "Sesamum": "Sesamum", "Nigerseed": "Niger seed", "Soybean": "Soyabean", "Sunflower": "Sunflower",
            "Rapeseed & Mustard": "Rapeseed &Mustard", "Linseed": "Linseed", "Safflower": "Safflower",
            "Sugarcane": "Sugarcane", "Cotton": "Cotton(lint)", "Jute": "Jute", "Mesta": "Mesta", "Tobacco": "Tobacco",
            "Sannhemp": "Sannhamp", "Guarseed": "Guar seed"}


def harmonise_season(crop, s):
    s = s.strip()
    if s in ("Autumn", "Whole Year"):
        return "Kharif"
    if s == "Winter":
        return "Kharif" if crop == "Rice" else "Rabi"   # winter (sali/aman) rice is kharif-sown
    return s


def load_old(path="crop_yield.csv"):
    d = pd.read_csv(path)
    for c in ["Crop", "Season", "State"]:
        d[c] = d[c].astype(str).str.strip()
    d = d[(d.Crop != "Coconut") & (d.Yield > 0) & (d.Crop_Year <= 2019)]
    d["Season"] = [harmonise_season(c, s) for c, s in zip(d.Crop, d.Season)]
    g = d.groupby(["Crop", "State", "Season", "Crop_Year"], as_index=False).agg(Area=("Area", "sum"), Production=("Production", "sum"))
    g["Yield"] = g.Production / g.Area
    return g[(g.Yield > 0) & np.isfinite(g.Yield)]


def load_new(path="allcrops.csv"):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[d.Crop.isin(CROP_MAP) & ~d.State.isin(["All India", "Others"]) & (d.Season != "Total")]
    rows = []
    for _, r in d.iterrows():
        for y in ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]:
            a, yl = pd.to_numeric(r[f"Area-{y}"], errors="coerce"), pd.to_numeric(r[f"Yield-{y}"], errors="coerce")
            if pd.notna(a) and pd.notna(yl) and a > 0 and yl > 0:
                rows.append(dict(Crop=CROP_MAP[r.Crop], State=r.State.replace(" And ", " and "), Season=r.Season.strip(),
                                 Crop_Year=int(y[:4]), Area=a * 1e5, Yield_kgha=yl))
    return pd.DataFrame(rows)


UNIT_DIV = {"Cotton(lint)": 170.0, "Jute": 180.0, "Mesta": 180.0}   # old data: bales/ha for these crops


def build_external():
    """Training: harmonised 1997-2019 records. Test: 2021-22..2025-26 records from states seen in training,
    yields converted to the units of the training data."""
    old, new = load_old(), load_new()
    new["Yield"] = [y / UNIT_DIV.get(c, 1000.0) for c, y in zip(new.Crop, new.Yield_kgha)]
    new = new[new.State.isin(set(old.State))]
    cols = ["Crop", "Season", "State", "Crop_Year", "Area", "Yield"]
    return old[cols].reset_index(drop=True), new[cols].reset_index(drop=True)


if __name__ == "__main__":
    tr, te = build_external()
    tr.to_csv("ext_train.csv", index=False); te.to_csv("ext_test.csv", index=False)
    print("train", tr.shape, tr.Crop_Year.min(), tr.Crop_Year.max(), "test", te.shape)
    print(te.groupby("Crop_Year").size().to_dict())
    print(te[te.Crop.isin(["Rice","Wheat","Maize","Sugarcane","Groundnut","Cotton(lint)","Gram"])].groupby(["Crop"]).size().to_dict())
    print("states test", te.State.nunique(), "crops test", te.Crop.nunique())
