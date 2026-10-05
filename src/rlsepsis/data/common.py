"""
Shared definitions for building the sepsis MDP from any ICU database.

Every source extractor (mimic.py, eicu.py) returns the same intermediate
tables, all times in HOURS relative to ICU admission:

    stays   : stay_id, patient_id, los_h, age, gender, weight, charlson,
              died, t_susp            (suspected-infection time, NaN if none)
    events  : stay_id, t, var, value  (vitals, labs, GCS, FiO2, urine)
    fluids  : stay_id, start, end, amount_ml
    vaso    : stay_id, start, end, rate   (norepinephrine-equivalent mcg/kg/min)
    vent    : stay_id, start, end

`windows.py` turns these into 4-hour MDP steps.
"""

import numpy as np

# ------------------------------------------------------------
# The 47 state features (blueprint Sect. 4.1)
# ------------------------------------------------------------

STATIC = ["age", "gender", "weight", "charlson"]

VITALS = ["hr", "sbp", "dbp", "map", "rr", "temp", "spo2", "gcs", "shock_index"]

LABS = [
    "potassium", "sodium", "chloride", "glucose", "bun", "creatinine", "magnesium",
    "calcium", "ionized_calcium", "hco3", "ast", "alt", "bilirubin", "albumin",
    "hemoglobin", "wbc", "platelets", "ptt", "pt", "inr", "ph", "pao2", "paco2",
    "base_excess", "lactate", "fio2", "pf_ratio",
]

CONTEXT = [
    "mechvent", "urine_4h", "urine_cum", "fluid_in_cum", "fluid_balance_cum", "sofa", "sirs",
]

FEATURES = STATIC + VITALS + LABS + CONTEXT
assert len(FEATURES) == 47

# Variables measured directly (have a measurement mask / time-since-measured);
# the rest are derived or always known.
MEASURED = [v for v in VITALS + LABS if v not in ("shock_index", "pf_ratio")]

# Heavy-tailed variables -> log(1 + x) before z-scoring
LOG_TRANSFORM = [
    "glucose", "bun", "creatinine", "ast", "alt", "bilirubin", "wbc", "platelets",
    "ptt", "pt", "inr", "lactate", "pf_ratio", "urine_4h", "urine_cum", "fluid_in_cum",
]

# Physiologically plausible ranges; values outside are removed (set missing)
PLAUSIBLE = {
    # vital signs must be > 0 as in MIT-LCP mimic-code (a charted 0 is a disconnected sensor)
    "hr": (1, 300), "sbp": (1, 300), "dbp": (1, 250), "map": (1, 250), "rr": (1, 80),
    "temp": (25, 45), "spo2": (1, 100), "gcs": (3, 15),
    "potassium": (0.5, 15), "sodium": (90, 200), "chloride": (50, 180), "glucose": (5, 2000),
    "bun": (0.5, 300), "creatinine": (0.05, 30), "magnesium": (0.2, 10), "calcium": (2, 20),
    "ionized_calcium": (0.2, 5), "hco3": (2, 60), "ast": (1, 20000), "alt": (1, 20000),
    "bilirubin": (0.05, 80), "albumin": (0.5, 7), "hemoglobin": (1, 25), "wbc": (0.05, 500),
    "platelets": (1, 2500), "ptt": (10, 200), "pt": (5, 150), "inr": (0.5, 20),
    "ph": (6.5, 8.0), "pao2": (10, 800), "paco2": (5, 200), "base_excess": (-40, 40),
    "lactate": (0.1, 30), "fio2": (0.21, 1.0), "weight": (25, 300), "urine": (-1000, 5000),
}

# Action plausibility caps (larger values are charting errors)
MAX_VASO_NE = 5.0          # norepinephrine-equivalent mcg/kg/min
MAX_FLUID_ML = 5000.0      # single charted fluid entry


def clean_values(events):
    """Drop implausible values (events must have columns var, value)."""
    lo = events["var"].map(lambda v: PLAUSIBLE.get(v, (-np.inf, np.inf))[0])
    hi = events["var"].map(lambda v: PLAUSIBLE.get(v, (-np.inf, np.inf))[1])
    ok = events["value"].between(lo, hi) & events["value"].notna()
    return events[ok]


# ------------------------------------------------------------
# Norepinephrine-equivalent doses (Goradia et al. 2021)
# ------------------------------------------------------------

NE_EQUIVALENT = {
    "norepinephrine": 1.0,        # mcg/kg/min
    "epinephrine": 1.0,           # mcg/kg/min
    "phenylephrine": 0.1,         # mcg/kg/min
    "dopamine": 0.01,             # mcg/kg/min
    "vasopressin": 2.5,           # units/min
}


# ------------------------------------------------------------
# SOFA score (Vincent et al. 1996) from window-level values
# ------------------------------------------------------------

def sofa_score(pf, mechvent, platelets, bilirubin, map_, vaso_ne, gcs, creatinine, urine_24h):
    """Vectorised SOFA; missing components score 0 (standard practice)."""

    def bins(x, edges, scores, higher_is_worse):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        for edge, score in zip(edges, scores):
            hit = (x >= edge) if higher_is_worse else (x < edge)
            out = np.where(hit & ~np.isnan(x), np.maximum(out, score), out)
        return out

    resp = bins(pf, [400, 300], [1, 2], False)
    vent = np.asarray(mechvent, dtype=float) > 0
    pf_arr = np.asarray(pf, dtype=float)
    resp = np.where(vent & (pf_arr < 200), 3, resp)
    resp = np.where(vent & (pf_arr < 100), 4, resp)

    coag = bins(platelets, [150, 100, 50, 20], [1, 2, 3, 4], False)
    liver = bins(bilirubin, [1.2, 2.0, 6.0, 12.0], [1, 2, 3, 4], True)

    vaso = np.nan_to_num(np.asarray(vaso_ne, dtype=float))
    cardio = np.where(np.asarray(map_, dtype=float) < 70, 1, 0)
    cardio = np.where(vaso > 0, 3, cardio)
    cardio = np.where(vaso > 0.1, 4, cardio)

    gcs_arr = np.asarray(gcs, dtype=float)
    cns = np.zeros_like(gcs_arr)
    for edge, score in [(15, 1), (13, 2), (10, 3), (6, 4)]:
        cns = np.where(~np.isnan(gcs_arr) & (gcs_arr < edge), score, cns)

    renal = bins(creatinine, [1.2, 2.0, 3.5, 5.0], [1, 2, 3, 4], True)
    uo = np.asarray(urine_24h, dtype=float)
    renal = np.where(~np.isnan(uo) & (uo < 500), np.maximum(renal, 3), renal)
    renal = np.where(~np.isnan(uo) & (uo < 200), 4, renal)

    return resp + coag + liver + cardio + cns + renal


def sirs_score(temp, hr, rr, paco2, wbc):
    temp, hr, rr, paco2, wbc = (np.asarray(x, dtype=float) for x in (temp, hr, rr, paco2, wbc))
    with np.errstate(invalid="ignore"):
        return (
            ((temp > 38) | (temp < 36)).astype(float)
            + (hr > 90).astype(float)
            + ((rr > 20) | (paco2 < 32)).astype(float)
            + ((wbc > 12) | (wbc < 4)).astype(float)
        )


# ------------------------------------------------------------
# Charlson comorbidity index (Quan et al. 2005 ICD-9 / ICD-10 coding)
# ------------------------------------------------------------

CHARLSON = {
    # category: (weight, ICD-10 prefixes, ICD-9 prefixes)
    "mi": (1, ["I21", "I22", "I252"], ["410", "412"]),
    "chf": (1, ["I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428",
                "I429", "I43", "I50", "P290"], ["39891", "40201", "40211", "40291", "40401",
                                                "40403", "40411", "40413", "40491", "40493",
                                                "4254", "4255", "4257", "4258", "4259", "428"]),
    "pvd": (1, ["I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558",
                "K559", "Z958", "Z959"], ["0930", "4373", "440", "441", "4431", "4432", "4438",
                                          "4439", "4471", "5571", "5579", "V434"]),
    "cvd": (1, ["G45", "G46", "H340", "I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67",
                "I68", "I69"], ["36234", "430", "431", "432", "433", "434", "435", "436", "437",
                                "438"]),
    "dementia": (1, ["F00", "F01", "F02", "F03", "F051", "G30", "G311"], ["290", "2941", "3312"]),
    "copd": (1, ["I278", "I279", "J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47", "J60",
                 "J61", "J62", "J63", "J64", "J65", "J66", "J67", "J684", "J701", "J703"],
             ["4168", "4169", "490", "491", "492", "493", "494", "495", "496", "500", "501",
              "502", "503", "504", "505", "5064", "5081", "5088"]),
    "rheum": (1, ["M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"],
              ["4465", "7100", "7101", "7102", "7103", "7104", "7140", "7141", "7142", "7148",
               "725"]),
    "pud": (1, ["K25", "K26", "K27", "K28"], ["531", "532", "533", "534"]),
    "mild_liver": (1, ["B18", "K700", "K701", "K702", "K703", "K709", "K713", "K714", "K715",
                       "K717", "K73", "K74", "K760", "K762", "K763", "K764", "K768", "K769",
                       "Z944"], ["07022", "07023", "07032", "07033", "07044", "07054", "0706",
                                 "0709", "570", "571", "5733", "5734", "5738", "5739", "V427"]),
    "diabetes": (1, ["E100", "E101", "E106", "E108", "E109", "E110", "E111", "E116", "E118",
                     "E119", "E120", "E121", "E126", "E128", "E129", "E130", "E131", "E136",
                     "E138", "E139", "E140", "E141", "E146", "E148", "E149"],
                 ["2500", "2501", "2502", "2503", "2508", "2509"]),
    "diabetes_cc": (2, ["E102", "E103", "E104", "E105", "E107", "E112", "E113", "E114", "E115",
                        "E117", "E122", "E123", "E124", "E125", "E127", "E132", "E133", "E134",
                        "E135", "E137", "E142", "E143", "E144", "E145", "E147"],
                    ["2504", "2505", "2506", "2507"]),
    "paraplegia": (2, ["G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832",
                       "G833", "G834", "G839"], ["3341", "342", "343", "3440", "3441", "3442",
                                                 "3443", "3444", "3445", "3446", "3449"]),
    "renal": (2, ["I120", "I131", "N032", "N033", "N034", "N035", "N036", "N037", "N052",
                  "N053", "N054", "N055", "N056", "N057", "N18", "N19", "N250", "Z490", "Z491",
                  "Z492", "Z940", "Z992"], ["40301", "40311", "40391", "40402", "40403",
                                            "40412", "40413", "40492", "40493", "582", "5830",
                                            "5831", "5832", "5834", "5836", "5837", "585", "586",
                                            "5880", "V420", "V451", "V56"]),
    "cancer": (2, ["C0", "C1", "C2", "C30", "C31", "C32", "C33", "C34", "C37", "C38", "C39",
                   "C40", "C41", "C43", "C45", "C46", "C47", "C48", "C49", "C50", "C51", "C52",
                   "C53", "C54", "C55", "C56", "C57", "C58", "C60", "C61", "C62", "C63", "C64",
                   "C65", "C66", "C67", "C68", "C69", "C70", "C71", "C72", "C73", "C74", "C75",
                   "C76", "C81", "C82", "C83", "C84", "C85", "C88", "C90", "C91", "C92", "C93",
                   "C94", "C95", "C96", "C97"],
               [str(i) for i in range(140, 173)] + [str(i) for i in range(174, 196)]
               + [str(i) for i in range(200, 209)] + ["2386"]),
    "severe_liver": (3, ["I850", "I859", "I864", "I982", "K704", "K711", "K721", "K729",
                         "K765", "K766", "K767"], ["4560", "4561", "4562", "5722", "5723",
                                                   "5724", "5728"]),
    "metastatic": (6, ["C77", "C78", "C79", "C80"], ["196", "197", "198", "199"]),
    "aids": (6, ["B20", "B21", "B22", "B24"], ["042", "043", "044"]),
}

# Milder category is not counted when the severe form is present
CHARLSON_HIERARCHY = [("diabetes", "diabetes_cc"), ("mild_liver", "severe_liver"),
                      ("cancer", "metastatic")]


def charlson_index(codes_by_stay, return_flags=False):
    """
    codes_by_stay: DataFrame with columns stay_id, icd_code, icd_version (9 or 10).
    Returns Series stay_id -> Charlson index
    (and, with return_flags, the per-category boolean flags, e.g. for subgroups).
    """
    codes = codes_by_stay.copy()
    codes["icd_code"] = codes["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()

    flags = {}
    for name, (_, icd10, icd9) in CHARLSON.items():
        p10 = tuple(icd10)
        p9 = tuple(icd9)
        hit = np.where(
            codes["icd_version"] == 10,
            codes["icd_code"].str.startswith(p10),
            codes["icd_code"].str.startswith(p9),
        )
        flags[name] = codes.assign(hit=hit).groupby("stay_id")["hit"].any()

    import pandas as pd

    flags = pd.DataFrame(flags).fillna(False)
    for mild, severe in CHARLSON_HIERARCHY:
        flags[mild] = flags[mild] & ~flags[severe]

    weights = pd.Series({k: v[0] for k, v in CHARLSON.items()})
    index = (flags.astype(int) * weights).sum(axis=1)
    return (index, flags) if return_flags else index


def dose_weight(weight, gender):
    """
    Body weight used ONLY to convert vasopressor rates to mcg/kg/min.
    Missing weights fall back to the cohort's sex-specific median (then 80 kg), so a
    vasopressor infusion is never silently dropped because weight was not charted.
    """
    w = weight.where(weight.between(25, 300))
    med = w.groupby(gender).transform("median")
    return w.fillna(med).fillna(80.0)
