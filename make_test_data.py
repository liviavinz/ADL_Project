"""make_test_data.py - a small fake grid in the format of model_data_real_kg.csv (+ column idx).

P1 (12 bins): every bin kind, every cons value (coma, 7 RASS groups, NA), every item with
              0, 1 and NA in an assessed bin, v_air 0 and 1, exposures 0 and > 0.
P2 (1 bin):   shortest possible patient (one filled coma bin).
P3 (126 bins): longest possible patient (cap), almost all empty.
No real patient data.
"""
import numpy as np
import pandas as pd
from bin_tokens import RASS_GROUPS

NA = np.nan
ITEMS = [f"item{j}" for j in range(2, 9)]

#        cons     item2..item8                sdv   opi   bzd   ap    a2    v_air
P1 = [
    ("coma",  [NA, NA, NA, NA, NA, NA, NA], .71, .40, 0,    0,    0,    0),  # coma
    ("coma",  [NA, NA, NA, NA, NA, NA, NA], .65, .38, .10,  0,    0,    0),  # coma
    (NA,      [NA, NA, NA, NA, NA, NA, NA], 0,   0,   0,    0,    0,    0),  # empty
    ("<=-3",  [1,  0,  NA, 1,  0,  0,  1 ], .30, .35, 0,    0,    .20,  1),  # arousable, airway
    ("-2",    [0,  1,  1,  NA, 1,  0,  0 ], .20, .30, 0,    .05,  .20,  0),
    ("-1",    [NA, NA, NA, NA, NA, NA, NA], .10, .25, 0,    .05,  .15,  0),  # RASS only
    (NA,      [1,  1,  0,  0,  NA, 1,  0 ], 0,   .20, 0,    .10,  .10,  0),  # items, no RASS
    (NA,      [NA, NA, NA, NA, NA, NA, NA], 0,   0,   0,    0,    0,    0),  # empty
    ("0",     [0,  0,  0,  0,  0,  NA, 0 ], 0,   .10, 0,    .10,  0,    0),
    ("+1",    [1,  1,  1,  1,  1,  1,  NA], 0,   .05, .30,  .20,  0,    0),
    ("+2",    [NA, NA, NA, NA, NA, NA, 1 ], 0,   0,   .25,  .30,  0,    0),  # almost all not assessable
    (">=+3",  [0,  1,  0,  1,  0,  1,  0 ], 0,   0,   .20,  .40,  0,    0),
]
P2 = [("coma", [NA] * 7, .80, .50, 0, 0, 0, 0)]                             # 1 bin
P3 = ([("0", [0, 0, 0, 0, 0, 0, 0], 0, 0, 0, 0, 0, 0)]
      + [(NA, [NA] * 7, 0, 0, 0, 0, 0, 0)] * 124
      + [("coma", [NA] * 7, .60, .30, 0, 0, 0, 0)])                         # 126 bins

rows = []
for pid, bins, idx0 in [("P1", P1, 60000), ("P2", P2, 60001), ("P3", P3, 60002)]:
    for b, (cons, it, *cov) in enumerate(bins, start=1):
        rows.append({"PatientID": pid, "bin": b, "idx": idx0 + b - 1, "cons": cons,
                     **dict(zip(ITEMS, it)),
                     **dict(zip(["e_ass_sdv", "e_ass_opi", "e_ass_bzd", "e_ass_ap", "e_ass_a2", "v_air"], cov))})
df = pd.DataFrame(rows)
for c in ITEMS:
    df[c] = df[c].astype("Int64")      # 0 / 1 / NA as in R
df["v_air"] = df["v_air"].astype(int)

def fake_cohort(n=600, seed=1, with_truth=False):
    """Fake cohort WITH structure, for testing that training learns something (not real data).
    Each patient has a type that sets its item profile and RASS level; bins follow a course
    coma -> arousable with runs; sedative exposure is high in coma. So a masked bin can be
    predicted from the patient's other bins, the neighbours and the drugs."""
    rng = np.random.default_rng(seed)
    profiles = np.array([[.8, .7, .2, .1, .6, .2, .3],      # type 0: inattention, hypoactive
                         [.6, .5, .7, .8, .3, .7, .6],      # type 1: hallucinations, agitated
                         [.1, .1, .1, .1, .1, .1, .1]])     # type 2: few symptoms
    rass_centre = [1, 5, 3]                                 # index in RASS_GROUPS: -2, +2, 0
    out, truth = [], []
    for p in range(n):
        k = rng.integers(3)
        truth.append({"PatientID": f"F{p:04d}", "z": int(k) + 1})
        L = int(np.clip(round(rng.lognormal(np.log(19), 0.9)), 1, 126))
        coma_len = rng.integers(0, max(1, L // 3) + 1)
        for b in range(1, L + 1):
            r = {"PatientID": f"F{p:04d}", "bin": b, "idx": 60000 + p + b - 1}
            empty = rng.random() < 0.3 and b > 1
            if empty:
                r["cons"] = np.nan; r.update({c: np.nan for c in ITEMS})
            elif b <= coma_len:
                r["cons"] = "coma"; r.update({c: np.nan for c in ITEMS})
            else:
                g = int(np.clip(rass_centre[k] + rng.choice([-1, 0, 0, 0, 1]), 0, 6))
                r["cons"] = RASS_GROUPS[g] if rng.random() > 0.04 else np.nan
                fade = 0.97 ** (b - coma_len)                  # symptoms fade over the course
                r.update({c: (np.nan if rng.random() < 0.08 else float(rng.random() < profiles[k, j] * fade))
                          for j, c in enumerate(ITEMS)})
                if all(np.isnan(r[c]) for c in ITEMS):
                    r["item2"] = 0.0
            in_coma = (not empty) and b <= coma_len
            r["e_ass_sdv"] = 0.0 if empty else round(min(.95, (.7 if in_coma else .1) + .1 * rng.random()), 2)
            r["e_ass_opi"] = 0.0 if empty else round(.3 * rng.random(), 2)
            r["e_ass_bzd"] = 0.0
            r["e_ass_ap"] = 0.0 if empty else round(.4 * (k == 1) * rng.random(), 2)
            r["e_ass_a2"] = 0.0 if empty else round(.3 * (k == 1) * rng.random(), 2)
            r["v_air"] = int((not empty) and (not in_coma) and r["cons"] is not np.nan and rng.random() < .1)
            out.append(r)
    d = pd.DataFrame(out)
    for c in ITEMS:
        d[c] = d[c].astype("Int64")
    return (d, pd.DataFrame(truth)) if with_truth else d


if __name__ == "__main__":
    df.to_csv("test_grid.csv", index=False, na_rep="NA")
    print(f"test_grid.csv: {df.PatientID.nunique()} patients, {len(df)} bins")
