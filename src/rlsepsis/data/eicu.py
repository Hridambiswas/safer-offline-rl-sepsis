"""
eICU-CRD extractor (v2.0 full; also runs on the v2.0.1 demo for code checks).

eICU differences from MIMIC-IV, handled here and documented in the README:
- times are minute offsets from unit admission -> converted to hours
- outcome is hospital mortality (eICU has no post-discharge death date)
- vasopressor ml/hr rates are converted with the infusion's own
  concentration (drugamount / volumeoffluid)
- suspected infection: antibiotic + culture pairs; because cultures are
  sparsely charted in eICU, stays with a documented sepsis diagnosis use
  the earliest of (diagnosis, first antibiotic) when no pair exists

Large tables (vitalPeriodic, nurseCharting, lab) are streamed in chunks and
filtered to candidate stays and their decision window.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .common import NE_EQUIVALENT, charlson_index, clean_values, dose_weight
from .mimic import ANTIBIOTIC_REGEX, read_filtered

VITAL_PERIODIC = {
    "heartrate": "hr", "respiration": "rr", "sao2": "spo2", "temperature": "temp",
    "systemicsystolic": "sbp", "systemicdiastolic": "dbp", "systemicmean": "map",
}
VITAL_APERIODIC = {
    "noninvasivesystolic": "sbp", "noninvasivediastolic": "dbp", "noninvasivemean": "map",
}

LAB_NAMES = {
    "potassium": "potassium", "sodium": "sodium", "chloride": "chloride",
    "glucose": "glucose", "bedside glucose": "glucose", "BUN": "bun",
    "creatinine": "creatinine", "magnesium": "magnesium", "calcium": "calcium",
    "ionized calcium": "ionized_calcium", "bicarbonate": "hco3", "HCO3": "hco3",
    "AST (SGOT)": "ast", "ALT (SGPT)": "alt", "total bilirubin": "bilirubin",
    "albumin": "albumin", "Hgb": "hemoglobin", "WBC x 1000": "wbc",
    "platelets x 1000": "platelets", "PTT": "ptt", "PT": "pt", "PT - INR": "inr",
    "pH": "ph", "paO2": "pao2", "paCO2": "paco2", "Base Excess": "base_excess",
    "lactate": "lactate", "FiO2": "fio2",
}
VENT_LAB_NAMES = ["Vent Rate", "PEEP", "TV", "Mode", "Pressure Support", "Pressure Control"]

URINE_REGEX = r"\|Output \(ml\)\|(?:Urine|URINE CATHETER|Urine Output)"

FLUID_INCLUDE = (
    r"\bNS\b|IVF|sodium chloride|NaCl|saline|lactated|ringer|\bLR\b|crystalloid|colloid|"
    r"bolus|\bD5|dextrose|albumin|plasma-?lyte|IVPB|^I\.V\.$|Intake, IV|hespan|D10W|0\.45"
)
FLUID_EXCLUDE = (
    r"P\.?O\.?|oral|enteral|tube|feed|TPN|nutrition|pRBC|platelet|FFP|cryo|flush|propofol|"
    r"heparin|insulin|norepi|vasopressin|phenyl|amiodarone|diltiazem|meal|total intake|"
    r"continuous infusion meds|other meds|magnesium|potassium|KCl|blood"
)

# Standard US infusion concentrations, used only when an ml/hr row lacks the bag's own
# drug amount / volume (mcg per mL; units per mL for vasopressin)
STANDARD_CONC_PER_ML = {
    "norepinephrine": 16.0,      # 4 mg / 250 mL
    "epinephrine": 16.0,         # 4 mg / 250 mL
    "phenylephrine": 40.0,       # 10 mg / 250 mL
    "vasopressin": 0.2,          # 20 units / 100 mL
    "dopamine": 1600.0,          # 400 mg / 250 mL
}

VASO_DRUGS = {
    "norepinephrine": r"norepi|levophed",
    "epinephrine": r"(?<!nor)epinephrine|adrenalin",
    "phenylephrine": r"phenylephr|neo-?synephrine",
    "vasopressin": r"vasopressin",
    "dopamine": r"dopamine",
}


def _table(root, name):
    """Path of an eICU table, matching the file name case-insensitively
    (the demo has infusiondrug.csv.gz, the full release infusionDrug.csv.gz)."""
    for f in Path(root).iterdir():
        if f.name.lower() == name.lower():
            return f
    raise FileNotFoundError(f"{name} not found in {root}")


def _h(minutes):
    return pd.to_numeric(minutes, errors="coerce") / 60.0


def extract(root, cfg):
    c = cfg["cohort"]
    before, after = c["hours_before_onset"], c["hours_after_onset"]

    # --------------------------------------------------------
    # Stays, demographics, outcome
    # --------------------------------------------------------
    p = pd.read_csv(_table(root, "patient.csv.gz"))
    p["age"] = pd.to_numeric(p["age"].replace({"> 89": "90"}), errors="coerce")
    p["gender"] = (p["gender"] == "Male").astype(float)
    p["los_h"] = _h(p["unitdischargeoffset"])
    p["died"] = (p["hospitaldischargestatus"] == "Expired").astype(int)
    p["weight"] = pd.to_numeric(p["admissionweight"], errors="coerce")
    p["hospital_id"] = p["hospitalid"]
    p["race"] = p["ethnicity"].fillna("Unknown")
    p = p[p["hospitaldischargestatus"].notna()]
    stays = p.rename(columns={"patientunitstayid": "stay_id", "uniquepid": "patient_id"})

    # --------------------------------------------------------
    # Suspected infection -> candidate stays
    # --------------------------------------------------------
    med = pd.read_csv(_table(root, "medication.csv.gz"),
                      usecols=["patientunitstayid", "drugstartoffset", "drugname",
                               "routeadmin", "drugordercancelled"])
    med = med[(med["drugordercancelled"] != "Yes")
              & med["drugname"].str.contains(ANTIBIOTIC_REGEX, case=False, regex=True, na=False)
              & ~med["routeadmin"].str.contains(r"opht|topic|otic|eye|ear", case=False,
                                                regex=True, na=False)]
    abx = pd.DataFrame({"key": med["patientunitstayid"], "time": _h(med["drugstartoffset"])})

    mi = pd.read_csv(_table(root, "microLab.csv.gz"))
    cx = pd.DataFrame({"key": mi["patientunitstayid"], "time": _h(mi["culturetakenoffset"])})

    pairs = abx.merge(cx, on="key", suffixes=("_abx", "_cx"))
    dt = pairs["time_abx"] - pairs["time_cx"]
    pairs["t_susp"] = np.where(
        (dt >= 0) & (dt <= c["abx_after_culture_h"]), pairs["time_cx"],
        np.where((dt < 0) & (-dt <= c["culture_after_abx_h"]), pairs["time_abx"], np.nan))
    t_pair = pairs.dropna(subset=["t_susp"]).groupby("key")["t_susp"].min()

    dx = pd.read_csv(_table(root, "diagnosis.csv.gz"))
    sepsis_dx = dx[dx["diagnosisstring"].str.contains("sepsis|septic", case=False, na=False)]
    t_dx = _h(sepsis_dx.set_index("patientunitstayid")["diagnosisoffset"]).groupby(level=0).min()
    t_abx = abx.groupby("key")["time"].min()
    t_fallback = pd.concat([t_dx, t_abx.reindex(t_dx.index)], axis=1).min(axis=1)

    stays["t_susp"] = stays["stay_id"].map(t_pair)
    stays["t_susp"] = stays["t_susp"].fillna(stays["stay_id"].map(t_fallback))

    cand = stays[(stays["age"] >= c["min_age"]) & stays["t_susp"].notna()
                 & (stays["t_susp"] >= -before) & (stays["t_susp"] <= stays["los_h"])].copy()
    print(f"    unit stays {len(stays):,} | candidate stays (suspected infection) {len(cand):,}",
          flush=True)
    ids = set(cand["stay_id"])
    t0 = cand.set_index("stay_id")["t_susp"]
    dose_wt = pd.Series(dose_weight(cand["weight"], cand["gender"]).values, index=cand["stay_id"])

    def in_window(stay_ids, t):
        o = stay_ids.map(t0)
        return (t >= o - before) & (t < o + after)

    def keep_ids(col):
        return lambda d: d[col].isin(ids)

    # --------------------------------------------------------
    # Charlson from diagnosis ICD codes ("401.9, I10")
    # --------------------------------------------------------
    codes = (dx.loc[dx["patientunitstayid"].isin(ids), ["patientunitstayid", "icd9code"]]
             .dropna()
             .assign(icd_code=lambda d: d["icd9code"].str.split(","))
             .explode("icd_code"))
    codes["icd_code"] = codes["icd_code"].str.strip()
    codes = codes[codes["icd_code"] != ""]
    first = codes["icd_code"].str[0]
    codes["icd_version"] = np.where(first.str.isalpha() & ~first.isin(["V", "E"]), 10, 9)
    codes = codes.rename(columns={"patientunitstayid": "stay_id"})
    charlson, flags = charlson_index(codes[["stay_id", "icd_code", "icd_version"]],
                                     return_flags=True)
    cand["charlson"] = cand["stay_id"].map(charlson).fillna(0)
    cand["chf"] = cand["stay_id"].map(flags["chf"]).fillna(False).astype(int)
    cand["renal"] = cand["stay_id"].map(flags["renal"]).fillna(False).astype(int)

    # --------------------------------------------------------
    # Vitals (streamed)
    # --------------------------------------------------------
    events = []
    for table, cols in [("vitalPeriodic.csv.gz", VITAL_PERIODIC),
                        ("vitalAperiodic.csv.gz", VITAL_APERIODIC)]:
        print(f"    reading {table} (streamed) ...", flush=True)
        v = read_filtered(_table(root, table),
                          usecols=["patientunitstayid", "observationoffset"] + list(cols),
                          keep=keep_ids("patientunitstayid"))
        v["t"] = _h(v["observationoffset"])
        v = v[in_window(v["patientunitstayid"], v["t"])]
        v = v.melt(id_vars=["patientunitstayid", "t"], value_vars=list(cols), var_name="col")
        v["var"] = v["col"].map(cols)
        events.append(v.dropna(subset=["value"]))

    print("    reading nurseCharting (streamed) ...", flush=True)
    gcs = read_filtered(_table(root, "nurseCharting.csv.gz"),
                        usecols=["patientunitstayid", "nursingchartoffset",
                                 "nursingchartcelltypevalname", "nursingchartvalue"],
                        keep=lambda d: d["patientunitstayid"].isin(ids)
                        & (d["nursingchartcelltypevalname"] == "GCS Total"))
    gcs = pd.DataFrame({
        "patientunitstayid": gcs["patientunitstayid"], "var": "gcs",
        "value": pd.to_numeric(gcs["nursingchartvalue"], errors="coerce"),
        "t": _h(gcs["nursingchartoffset"]),
    })
    events.append(gcs[in_window(gcs["patientunitstayid"], gcs["t"])])

    # --------------------------------------------------------
    # Labs (+ ventilator settings as ventilation evidence)
    # --------------------------------------------------------
    print("    reading lab (streamed) ...", flush=True)
    lab = read_filtered(_table(root, "lab.csv.gz"),
                        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
                        keep=lambda d: d["patientunitstayid"].isin(ids)
                        & d["labname"].isin(list(LAB_NAMES) + VENT_LAB_NAMES))
    lab["t"] = _h(lab["labresultoffset"])
    lab = lab[in_window(lab["patientunitstayid"], lab["t"])]
    lb = lab[lab["labname"].isin(LAB_NAMES)].copy()
    lb["var"] = lb["labname"].map(LAB_NAMES)
    lb["value"] = pd.to_numeric(lb["labresult"], errors="coerce")
    lb.loc[(lb["var"] == "fio2") & (lb["value"] > 1), "value"] /= 100.0
    events.append(lb)

    vent_lab = lab[lab["labname"].isin(VENT_LAB_NAMES)]
    vent = [pd.DataFrame({"stay_id": vent_lab["patientunitstayid"],
                          "start": vent_lab["t"], "end": vent_lab["t"] + 4.0})]

    # --------------------------------------------------------
    # Intake / output: urine and IV fluids
    # --------------------------------------------------------
    print("    reading intakeOutput (streamed) ...", flush=True)
    io = read_filtered(_table(root, "intakeOutput.csv.gz"),
                       usecols=["patientunitstayid", "intakeoutputoffset", "cellpath",
                                "celllabel", "cellvaluenumeric"],
                       keep=keep_ids("patientunitstayid"))
    io["t"] = _h(io["intakeoutputoffset"])
    io = io[in_window(io["patientunitstayid"], io["t"])]

    ur = io[io["cellpath"].str.contains(URINE_REGEX, regex=True, na=False)]
    events.append(pd.DataFrame({
        "patientunitstayid": ur["patientunitstayid"], "var": "urine",
        "value": ur["cellvaluenumeric"], "t": ur["t"],
    }))

    intake = io[io["cellpath"].str.contains(r"\|Intake \(ml\)", regex=True, na=False)]
    lab_ok = (intake["celllabel"].str.contains(FLUID_INCLUDE, case=False, regex=True, na=False)
              & ~intake["celllabel"].str.contains(FLUID_EXCLUDE, case=False, regex=True, na=False))
    fl = intake[lab_ok & (intake["cellvaluenumeric"] > 0)]
    # charted volume is given at the charting time; spread over the preceding hour
    fluids = pd.DataFrame({"stay_id": fl["patientunitstayid"], "start": fl["t"] - 1.0,
                           "end": fl["t"], "amount_ml": fl["cellvaluenumeric"]})
    del io

    # --------------------------------------------------------
    # Vasopressors -> norepinephrine-equivalent mcg/kg/min
    # --------------------------------------------------------
    inf = read_filtered(_table(root, "infusionDrug.csv.gz"),
                        usecols=["patientunitstayid", "infusionoffset", "drugname", "drugrate",
                                 "drugamount", "volumeoffluid", "patientweight"],
                        keep=keep_ids("patientunitstayid"))
    inf["drug"] = None
    for drug, rx in VASO_DRUGS.items():
        hit = inf["drugname"].str.contains(rx, case=False, regex=True, na=False)
        inf.loc[hit & inf["drug"].isna(), "drug"] = drug
    inf = inf[inf["drug"].notna()].copy()

    unit = inf["drugname"].str.extract(r"\(([^)]*)\)\s*$")[0].fillna("").str.lower()
    rate = pd.to_numeric(inf["drugrate"], errors="coerce")
    wt = pd.to_numeric(inf["patientweight"], errors="coerce")
    wt = wt.where(wt.between(25, 300), inf["patientunitstayid"].map(dose_wt))

    # concentration per mL from the bag: mg -> mcg (units for vasopressin)
    amount = pd.to_numeric(inf["drugamount"], errors="coerce")
    volume = pd.to_numeric(inf["volumeoffluid"], errors="coerce")
    per_ml = amount / volume * np.where(inf["drug"] == "vasopressin", 1.0, 1000.0)
    per_ml = per_ml.where(per_ml > 0, inf["drug"].map(STANDARD_CONC_PER_ML))

    per_min = pd.Series(np.nan, index=inf.index)
    per_min[unit == "mcg/kg/min"] = rate[unit == "mcg/kg/min"]
    per_min[unit == "mcg/min"] = (rate / wt)[unit == "mcg/min"]
    per_min[unit == "units/min"] = rate[unit == "units/min"]
    per_min[unit == "units/hr"] = (rate / 60.0)[unit == "units/hr"]
    mlhr = unit == "ml/hr"
    conv = rate * per_ml / 60.0                                   # mcg/min or units/min
    conv = np.where(inf["drug"] == "vasopressin", conv, conv / wt)
    per_min[mlhr] = pd.Series(conv, index=inf.index)[mlhr]

    inf["rate"] = per_min * inf["drug"].map(NE_EQUIVALENT)

    # A running infusion whose rate cannot be converted (no unit, or ml/hr without the bag
    # concentration) still means "on vasopressor": impute its dose from the same stay's
    # converted doses of that drug, else the cohort median for the drug.
    running = rate > 0
    missing = inf["rate"].isna() & running
    stay_med = inf.groupby(["patientunitstayid", "drug"])["rate"].transform("median")
    drug_med = inf.groupby("drug")["rate"].transform("median")
    inf.loc[missing, "rate"] = stay_med[missing].fillna(drug_med[missing])
    print(f"    vasopressor rows {len(inf):,} | running {running.mean():.1%} | converted directly "
          f"{(running & ~missing).sum() / max(running.sum(), 1):.1%} | dose imputed "
          f"{missing.sum() / max(running.sum(), 1):.1%} (units: {unit.value_counts().head(6).to_dict()})",
          flush=True)
    inf["start"] = _h(inf["infusionoffset"])
    inf = inf.sort_values(["patientunitstayid", "drug", "start"])
    nxt = inf.groupby(["patientunitstayid", "drug"])["start"].shift(-1)
    inf["end"] = np.minimum(nxt.fillna(inf["start"] + 1.0), inf["start"] + 4.0)
    vaso = inf.rename(columns={"patientunitstayid": "stay_id"})[["stay_id", "start", "end", "rate"]]
    vaso = vaso.dropna()
    vaso = vaso[vaso["rate"] > 0]

    # --------------------------------------------------------
    # Ventilation from airway documentation
    # --------------------------------------------------------
    # explicit dtype + low_memory=False: pandas 3.0 raises IndexError while building its
    # mixed-dtype warning when usecols is combined with the default chunked parser
    rc = pd.read_csv(_table(root, "respiratoryCare.csv.gz"),
                     usecols=["patientunitstayid", "respcarestatusoffset", "airwaytype"],
                     dtype={"airwaytype": str}, low_memory=False)
    rc = rc[rc["patientunitstayid"].isin(ids)]
    airway = rc[rc["airwaytype"].str.contains(r"ETT|Trach|Endotrach|Oral|Nasal|Double-Lumen|Cricothy",
                                              case=False, regex=True, na=False)]
    vent.append(pd.DataFrame({"stay_id": airway["patientunitstayid"],
                              "start": _h(airway["respcarestatusoffset"]),
                              "end": _h(airway["respcarestatusoffset"]) + 12.0}))
    vent = pd.concat(vent, ignore_index=True)

    # --------------------------------------------------------
    # Assemble
    # --------------------------------------------------------
    events = pd.concat(events, ignore_index=True).rename(columns={"patientunitstayid": "stay_id"})
    events = clean_values(events[["stay_id", "t", "var", "value"]].dropna(subset=["value", "t"]))

    cand = cand[["stay_id", "patient_id", "los_h", "age", "gender", "weight", "charlson",
                 "died", "t_susp", "hospital_id", "race", "chf", "renal"]]
    return {"stays": cand, "events": events, "fluids": fluids, "vaso": vaso, "vent": vent}
