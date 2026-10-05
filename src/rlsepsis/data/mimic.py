"""
MIMIC-IV extractor (v3.1 full; also runs on the v2.2 demo for code checks).

Large tables (chartevents ~430 M rows, labevents ~160 M rows) are streamed
in chunks and filtered on the fly to the candidate stays (suspected
infection) and their decision window, so memory stays small.

Returns the intermediate tables described in common.py.
"""

import numpy as np
import pandas as pd

from .common import NE_EQUIVALENT, charlson_index, clean_values, dose_weight

CHUNK_ROWS = 5_000_000

# ------------------------------------------------------------
# Item IDs
# ------------------------------------------------------------

CHART_ITEMS = {
    220045: "hr",
    220179: "sbp", 220050: "sbp",
    220180: "dbp", 220051: "dbp",
    220181: "map", 220052: "map", 225312: "map",
    220210: "rr", 224690: "rr",
    223762: "temp", 223761: "temp_f",
    220277: "spo2",
    223835: "fio2",
}
GCS_ITEMS = {220739: "eye", 223900: "verbal", 223901: "motor"}
WEIGHT_ITEMS = [226512, 224639]
VENT_CHART_ITEMS = [223849]            # ventilator mode documented
VENT_PROCEDURE_ITEMS = [225792]        # invasive ventilation interval

LAB_ITEMS = {
    50971: "potassium", 50822: "potassium",
    50983: "sodium", 50824: "sodium",
    50902: "chloride", 50806: "chloride",
    50931: "glucose", 50809: "glucose",
    51006: "bun",
    50912: "creatinine",
    50960: "magnesium",
    50893: "calcium",
    50808: "ionized_calcium",
    50882: "hco3", 50803: "hco3",
    50878: "ast",
    50861: "alt",
    50885: "bilirubin",
    50862: "albumin",
    51222: "hemoglobin", 50811: "hemoglobin",
    51301: "wbc", 51300: "wbc",
    51265: "platelets",
    51275: "ptt",
    51274: "pt",
    51237: "inr",
    50820: "ph",
    50821: "pao2",
    50818: "paco2",
    50802: "base_excess",
    50813: "lactate",
    50816: "fio2",
}

URINE_ITEMS = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567,
               226557, 226558, 227489]
GU_IRRIGANT_IN = 227488                # subtracted

VASO_ITEMS = {
    221906: "norepinephrine",
    221289: "epinephrine",
    221749: "phenylephrine",
    222315: "vasopressin",
    221662: "dopamine",
}

FLUID_CATEGORIES = ["02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)"]

ANTIBIOTIC_REGEX = (
    r"adoxa|amikacin|amoxicillin|ampicillin|augmentin|avelox|azactam|azithromycin|aztreonam|"
    r"bactrim|biaxin|cefazolin|cefoxitin|ceftazidime|cefaclor|cefadroxil|cefdinir|cefditoren|"
    r"cefepime|cefotetan|cefotaxime|cefpodoxime|cefprozil|ceftaroline|ceftriaxone|cefuroxime|"
    r"cephalexin|chloramphenicol|cipro|claforan|clarithromycin|cleocin|clindamycin|cubicin|"
    r"daptomycin|dicloxacillin|doripenem|doxycycline|ertapenem|erythromycin|flagyl|fortaz|"
    r"gentamicin|imipenem|kanamycin|keflex|levaquin|levofloxacin|linezolid|macrobid|"
    r"meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|neomycin|nitrofurantoin|"
    r"ofloxacin|oxacillin|penicillin|piperacillin|tazobactam|polymyxin|colistin|rifampin|"
    r"rocephin|septra|streptomycin|sulfamethoxazole|trimethoprim|tetracycline|tigecycline|"
    r"tobramycin|unasyn|vancomycin|zosyn|zyvox|cefiderocol|ceftolozane|avibactam"
)
EXCLUDE_ROUTES = ["OU", "OS", "OD", "AU", "AS", "AD", "TP", "IN", "NU", "ED"]


def read_filtered(path, usecols, keep, dtype=None, parse_dates=None, chunksize=CHUNK_ROWS):
    """Stream a (gzipped) CSV in chunks, keeping rows where keep(chunk) is True."""
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtype, parse_dates=parse_dates,
                             chunksize=chunksize):
        chunk = chunk[keep(chunk)]
        if len(chunk):
            parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)


def suspected_infection(abx, cultures, abx_after_culture_h, culture_after_abx_h):
    """
    Sepsis-3 suspected infection (Seymour et al. 2016):
      antibiotic within 72 h after a culture  -> t_susp = culture time
      culture within 24 h after an antibiotic -> t_susp = antibiotic time
    abx, cultures: DataFrames with columns key, time (datetime). Returns key -> earliest t_susp.
    """
    pairs = abx.merge(cultures, on="key", suffixes=("_abx", "_cx"))
    dt = (pairs["time_abx"] - pairs["time_cx"]).dt.total_seconds() / 3600.0
    after = (dt >= 0) & (dt <= abx_after_culture_h)
    before = (dt < 0) & (-dt <= culture_after_abx_h)
    pairs["t_susp"] = pairs["time_cx"].where(after, pairs["time_abx"].where(before))
    return pairs.dropna(subset=["t_susp"]).groupby("key")["t_susp"].min()


def extract(root, cfg):
    root = str(root)
    hosp, icu = f"{root}/hosp/", f"{root}/icu/"
    c = cfg["cohort"]
    before, after = c["hours_before_onset"], c["hours_after_onset"]

    # --------------------------------------------------------
    # ICU stays + demographics + outcome
    # --------------------------------------------------------
    st = pd.read_csv(icu + "icustays.csv.gz", parse_dates=["intime", "outtime"])
    pt = pd.read_csv(hosp + "patients.csv.gz", parse_dates=["dod"])
    st = st.merge(pt[["subject_id", "gender", "anchor_age", "anchor_year", "dod"]], on="subject_id")
    adm = pd.read_csv(hosp + "admissions.csv.gz", usecols=["hadm_id", "race"])
    st["race"] = st["hadm_id"].map(adm.set_index("hadm_id")["race"]).fillna("UNKNOWN")
    st["hospital_id"] = 0                                   # single centre

    st["age"] = st["anchor_age"] + (st["intime"].dt.year - st["anchor_year"])
    st["gender"] = (st["gender"] == "M").astype(float)
    st["los_h"] = (st["outtime"] - st["intime"]).dt.total_seconds() / 3600.0
    days_to_death = (st["dod"] - st["intime"].dt.normalize()).dt.days
    st["died"] = (days_to_death.notna() & (days_to_death <= c["mortality_days"])).astype(int)

    # --------------------------------------------------------
    # Suspected infection (antibiotics + cultures) -> candidate stays
    # --------------------------------------------------------
    rx = pd.read_csv(hosp + "prescriptions.csv.gz",
                     usecols=["hadm_id", "starttime", "drug", "route"], parse_dates=["starttime"])
    rx = rx[rx["drug"].str.contains(ANTIBIOTIC_REGEX, case=False, na=False)
            & ~rx["route"].isin(EXCLUDE_ROUTES)
            & ~rx["drug"].str.contains("cream|ointment|ophth|desensitization|gel|lock",
                                       case=False, na=False)]
    abx = rx.rename(columns={"hadm_id": "key", "starttime": "time"})[["key", "time"]].dropna()

    mb = pd.read_csv(hosp + "microbiologyevents.csv.gz",
                     usecols=["hadm_id", "chartdate", "charttime"],
                     parse_dates=["chartdate", "charttime"])
    mb["time"] = mb["charttime"].fillna(mb["chartdate"])
    cultures = mb.rename(columns={"hadm_id": "key"})[["key", "time"]].dropna().drop_duplicates()

    t_susp = suspected_infection(abx, cultures, c["abx_after_culture_h"], c["culture_after_abx_h"])
    st["t_susp"] = (st["hadm_id"].map(t_susp) - st["intime"]).dt.total_seconds() / 3600.0

    cand = st[(st["age"] >= c["min_age"]) & st["t_susp"].notna()
              & (st["t_susp"] >= -before) & (st["t_susp"] <= st["los_h"])].copy()
    print(f"    ICU stays {len(st):,} | candidate stays (suspected infection) {len(cand):,}",
          flush=True)

    ref = cand.set_index("stay_id")["intime"]
    t0 = cand.set_index("stay_id")["t_susp"]
    ids = set(cand["stay_id"])

    def in_window(stay_ids, t):
        o = stay_ids.map(t0)
        return (t >= o - before) & (t < o + after)

    # --------------------------------------------------------
    # Charlson from hospital-admission diagnoses
    # --------------------------------------------------------
    dx = pd.read_csv(hosp + "diagnoses_icd.csv.gz", dtype={"icd_code": str})
    dx = dx.merge(cand[["hadm_id", "stay_id"]], on="hadm_id")
    charlson, flags = charlson_index(dx[["stay_id", "icd_code", "icd_version"]], return_flags=True)
    cand["charlson"] = cand["stay_id"].map(charlson).fillna(0)
    cand["chf"] = cand["stay_id"].map(flags["chf"]).fillna(False).astype(int)
    cand["renal"] = cand["stay_id"].map(flags["renal"]).fillna(False).astype(int)

    # --------------------------------------------------------
    # Chart events (streamed): vitals, GCS, FiO2, weight, ventilation
    # --------------------------------------------------------
    wanted = set(CHART_ITEMS) | set(GCS_ITEMS) | set(WEIGHT_ITEMS) | set(VENT_CHART_ITEMS)
    print("    reading chartevents (streamed) ...", flush=True)
    ce = read_filtered(
        icu + "chartevents.csv.gz",
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        dtype={"stay_id": "float64", "itemid": "int32", "valuenum": "float32"},
        parse_dates=["charttime"],
        keep=lambda d: d["itemid"].isin(wanted) & d["stay_id"].isin(ids),
    )
    ce["stay_id"] = ce["stay_id"].astype("int64")
    ce["t"] = (ce["charttime"] - ce["stay_id"].map(ref)).dt.total_seconds() / 3600.0

    weight = (ce[ce["itemid"].isin(WEIGHT_ITEMS)].sort_values("t")
              .groupby("stay_id")["valuenum"].first())
    cand["weight"] = cand["stay_id"].map(weight)
    dose_wt = pd.Series(dose_weight(cand["weight"], cand["gender"]).values, index=cand["stay_id"])

    ce = ce[in_window(ce["stay_id"], ce["t"])]

    vit = ce[ce["itemid"].isin(list(CHART_ITEMS))].copy()
    vit["var"] = vit["itemid"].map(CHART_ITEMS)
    f = vit["var"] == "temp_f"
    vit.loc[f, "valuenum"] = (vit.loc[f, "valuenum"] - 32) * 5 / 9
    vit.loc[f, "var"] = "temp"
    vit.loc[(vit["var"] == "fio2") & (vit["valuenum"] > 1), "valuenum"] /= 100.0

    gcs = ce[ce["itemid"].isin(list(GCS_ITEMS))]
    gcs = gcs.groupby(["stay_id", "t"])["valuenum"].agg(["sum", "count"]).reset_index()
    gcs = gcs[gcs["count"] == 3].rename(columns={"sum": "valuenum"})
    gcs["var"] = "gcs"

    events = [vit[["stay_id", "t", "var", "valuenum"]], gcs[["stay_id", "t", "var", "valuenum"]]]

    vent_chart = ce[ce["itemid"].isin(VENT_CHART_ITEMS)][["stay_id", "t"]]
    vent = [pd.DataFrame({"stay_id": vent_chart["stay_id"],
                          "start": vent_chart["t"], "end": vent_chart["t"] + 4.0})]
    del ce

    # --------------------------------------------------------
    # Labs (streamed; joined to ICU stays by subject and time)
    # --------------------------------------------------------
    subjects = set(cand["subject_id"])
    print("    reading labevents (streamed) ...", flush=True)
    le = read_filtered(
        hosp + "labevents.csv.gz",
        usecols=["subject_id", "charttime", "itemid", "valuenum"],
        dtype={"subject_id": "int64", "itemid": "int32", "valuenum": "float32"},
        parse_dates=["charttime"],
        keep=lambda d: d["itemid"].isin(set(LAB_ITEMS)) & d["subject_id"].isin(subjects)
        & d["valuenum"].notna(),
    )
    le = le.merge(cand[["subject_id", "stay_id", "intime"]], on="subject_id")
    le["t"] = (le["charttime"] - le["intime"]).dt.total_seconds() / 3600.0
    le = le[in_window(le["stay_id"], le["t"])]
    le["var"] = le["itemid"].map(LAB_ITEMS)
    le.loc[(le["var"] == "fio2") & (le["valuenum"] > 1), "valuenum"] /= 100.0
    events.append(le[["stay_id", "t", "var", "valuenum"]])
    del le

    # --------------------------------------------------------
    # Urine output
    # --------------------------------------------------------
    oe = read_filtered(
        icu + "outputevents.csv.gz",
        usecols=["stay_id", "charttime", "itemid", "value"], parse_dates=["charttime"],
        keep=lambda d: d["itemid"].isin(URINE_ITEMS + [GU_IRRIGANT_IN]) & d["stay_id"].isin(ids),
    )
    oe.loc[oe["itemid"] == GU_IRRIGANT_IN, "value"] *= -1
    oe["t"] = (oe["charttime"] - oe["stay_id"].map(ref)).dt.total_seconds() / 3600.0
    oe["var"] = "urine"
    events.append(oe.rename(columns={"value": "valuenum"})[["stay_id", "t", "var", "valuenum"]])

    events = pd.concat(events, ignore_index=True).rename(columns={"valuenum": "value"})
    events = clean_values(events.dropna(subset=["value"]))

    # --------------------------------------------------------
    # Inputs: IV fluids and vasopressors
    # --------------------------------------------------------
    ie = read_filtered(
        icu + "inputevents.csv.gz",
        usecols=["stay_id", "starttime", "endtime", "itemid", "amount", "amountuom", "rate",
                 "rateuom", "patientweight", "ordercategoryname"],
        parse_dates=["starttime", "endtime"],
        keep=lambda d: d["stay_id"].isin(ids)
        & (d["itemid"].isin(list(VASO_ITEMS)) | d["ordercategoryname"].isin(FLUID_CATEGORIES)),
    )
    ie["start"] = (ie["starttime"] - ie["stay_id"].map(ref)).dt.total_seconds() / 3600.0
    ie["end"] = (ie["endtime"] - ie["stay_id"].map(ref)).dt.total_seconds() / 3600.0

    fl = ie[ie["ordercategoryname"].isin(FLUID_CATEGORIES)
            & (ie["amountuom"].str.lower() == "ml")]
    fluids = fl.rename(columns={"amount": "amount_ml"})[["stay_id", "start", "end", "amount_ml"]]
    fluids = fluids[fluids["amount_ml"] > 0]

    va = ie[ie["itemid"].isin(list(VASO_ITEMS))].copy()
    va["drug"] = va["itemid"].map(VASO_ITEMS)
    rate = va["rate"].astype(float)
    uom = va["rateuom"].fillna("")
    wt = va["patientweight"].where(va["patientweight"].between(25, 300),
                                   va["stay_id"].map(dose_wt))
    rate = np.where(uom == "units/hour", rate / 60.0, rate)              # vasopressin -> units/min
    rate = np.where(uom == "mcg/min", rate / wt, rate)                   # -> mcg/kg/min
    va["rate"] = rate * va["drug"].map(NE_EQUIVALENT)
    print(f"    vasopressor rows {len(va):,} | converted to NE-equivalent "
          f"{va['rate'].notna().mean():.1%} (units: {uom.value_counts().to_dict()})", flush=True)
    vaso = va[["stay_id", "start", "end", "rate"]].dropna()
    vaso = vaso[vaso["rate"] > 0]

    # --------------------------------------------------------
    # Mechanical ventilation intervals
    # --------------------------------------------------------
    pe = pd.read_csv(icu + "procedureevents.csv.gz", parse_dates=["starttime", "endtime"],
                     usecols=["stay_id", "itemid", "starttime", "endtime"])
    pe = pe[pe["itemid"].isin(VENT_PROCEDURE_ITEMS) & pe["stay_id"].isin(ids)]
    vent.append(pd.DataFrame({
        "stay_id": pe["stay_id"],
        "start": (pe["starttime"] - pe["stay_id"].map(ref)).dt.total_seconds() / 3600.0,
        "end": (pe["endtime"] - pe["stay_id"].map(ref)).dt.total_seconds() / 3600.0,
    }))
    vent = pd.concat(vent, ignore_index=True)

    stays = cand.rename(columns={"subject_id": "patient_id"})[
        ["stay_id", "patient_id", "los_h", "age", "gender", "weight", "charlson", "died", "t_susp",
         "hospital_id", "race", "chf", "renal"]
    ]
    return {"stays": stays, "events": events, "fluids": fluids, "vaso": vaso, "vent": vent}
