"""
Religion in Europe, 2036 — Turkey
=================================
A small system that, from the integrated EVS/WVS trend file, calculates
BELIEVING, BELONGING and PRACTICE by birth cohort and by survey wave,
forecasts each to 2036 with a range, and back-casts the latest wave.

Usage (in a terminal or a Colab cell):
    python religion2036.py PATH_TO_DATA_FILE            # .dta, .sav or .csv
    python religion2036.py PATH_TO_DATA_FILE --country 792 --out results

Turkey = ISO numeric country code 792 (variable S003).
Only needs pandas, numpy, matplotlib (pyreadstat only for .sav files).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. Variables we need (IVS / WVS time-series / EVS trend file names)
# ----------------------------------------------------------------------------
NEEDED = [
    "S001",  # study: 1 = EVS, 2 = WVS
    "S003",  # country (ISO numeric), Turkey = 792
    "S020",  # year of survey
    "S017",  # weight
    "X001",  # sex: 1 male, 2 female
    "X002",  # year of birth
    "X003",  # age
    "F050",  # believe in God: 1 yes, 0 no
    "F024",  # belong to a religious denomination: 1 yes, 0 no
    "F025",  # which denomination (0 = none) – fallback for belonging
    "F028",  # attendance at religious services (1 = >weekly ... 7/8 = never)
    "F034",  # religious person: 1 religious, 2 not religious, 3 atheist
    "F063",  # importance of God, 1–10
    "F028B",  # how often do you pray (1 = several times a day ... 8 = never)
]

DIMENSIONS = {
    "believing": "Believes in God (F050)",
    "belonging": "Belongs to a religious denomination (F024/F025)",
    "practice": "Attends religious services at least monthly (F028)",
}
EXTRAS = {
    "god_important": "God very important, 8–10 on 1–10 scale (F063)",
    "religious_person": "Calls self 'a religious person' (F034)",
    "weekly_attend": "Attends at least weekly (F028)",
    "pray_daily": "Prays at least once a day (F028B, asked from 2011)",
}
FORECAST_YEAR = 2036
# Adult (18+) age structure assumed for 2036, shares of adults by broad age group.
# Rough figures built from TurkStat's main-scenario projection (65+ = 13.5% of the total
# population in 2030 and 17.9% in 2040, so about 16% in 2036, i.e. about 20% of adults).
# The other groups are approximate. Change them here to test sensitivity.
AGE_2036 = {(18, 29): 0.21, (30, 44): 0.28, (45, 64): 0.31, (65, 85): 0.20}


def projected_age_structure(groups=AGE_2036):
    ages, w = [], []
    for (a0, a1), share in groups.items():
        yrs = np.arange(a0, a1 + 1, dtype=float)
        # flat within groups, except 65+ where numbers fall with age
        prof = np.ones_like(yrs) if a0 < 65 else np.linspace(1.0, 0.15, len(yrs))
        ages += list(yrs)
        w += list(share * prof / prof.sum())
    return np.array(ages), np.array(w)
COHORT_BINS = list(range(1900, 2030, 10))


# ----------------------------------------------------------------------------
# 2. Loading
# ----------------------------------------------------------------------------
def load(path, country):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dta":
        # read in chunks: the integrated file is large; keep only one country
        cols = _available_cols_stata(path)
        parts = []
        reader = pd.read_stata(path, columns=cols, convert_categoricals=False,
                               iterator=True)
        while True:
            try:
                chunk = reader.read(200_000)
            except StopIteration:
                break
            if chunk.empty:
                break
            chunk.columns = [c.upper() for c in chunk.columns]
            parts.append(chunk[chunk["S003"] == country])
        df = pd.concat(parts)
    elif ext == ".sav":
        import pyreadstat  # pip install pyreadstat
        df, _ = pyreadstat.read_sav(path, apply_value_formats=False)
        df.columns = [c.upper() for c in df.columns]
        df = df[df["S003"] == country]
    elif ext == ".csv":
        df = pd.read_csv(path, low_memory=False)
        df.columns = [c.upper() for c in df.columns]
        df = df[df["S003"] == country]
    else:
        sys.exit(f"Unknown file type {ext}: use .dta, .sav or .csv")
    if df.empty:
        sys.exit(f"No rows for country code {country}. Check S003.")
    keep = [c for c in NEEDED if c in df.columns]
    return df[keep].copy()


def _available_cols_stata(path):
    with pd.read_stata(path, iterator=True) as r:
        names = list(r.variable_labels().keys())
    upper = {n.upper(): n for n in names}
    return [upper[c] for c in NEEDED if c in upper]


# ----------------------------------------------------------------------------
# 3. Recoding
# ----------------------------------------------------------------------------
def recode(df):
    d = df.copy()
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d.loc[d[c] < 0, c] = np.nan  # negative codes = missing / not asked

    d["year"] = d["S020"]
    study = d["S001"].map({1: "EVS", 2: "WVS"}).fillna("IVS") if "S001" in d else "IVS"
    d["survey"] = study + "-" + d["year"].astype("Int64").astype(str)
    d["w"] = d["S017"].fillna(1.0) if "S017" in d else 1.0

    by = d["X002"] if "X002" in d else pd.Series(np.nan, index=d.index)
    if "X003" in d:
        by = by.fillna(d["year"] - d["X003"])
    d["birth_year"] = by
    d["age"] = d["year"] - d["birth_year"]
    d = d[(d["age"] >= 18) & (d["age"] <= 95)]
    d["cohort"] = pd.cut(d["birth_year"], COHORT_BINS, right=False,
                         labels=[f"{b}s" for b in COHORT_BINS[:-1]])

    # BELIEVING
    d["believing"] = d["F050"].where(d["F050"].isin([0, 1])) if "F050" in d else np.nan
    # BELONGING (F024; fallback F025 where 0 = no denomination)
    bel = d["F024"].where(d["F024"].isin([0, 1])) if "F024" in d else pd.Series(np.nan, index=d.index)
    if "F025" in d:
        bel = bel.fillna((d["F025"] > 0).astype(float).where(d["F025"].notna()))
    # rows where the religion block was not asked (code -3) must not count as 'no denomination'
    not_asked = pd.Series(False, index=d.index)
    for c in ["F028", "F050"]:
        if c in df.columns:
            not_asked |= pd.to_numeric(df[c], errors="coerce") == -3
    bel[not_asked] = np.nan
    # if nobody in a survey answered 'no denomination', that answer was probably not offered:
    # a 100% then reflects the questionnaire, not the people, so the survey is left out
    no_zero = bel.eq(0).groupby(d["S020"]).transform("sum") == 0
    bel[no_zero] = np.nan
    d["belonging"] = bel
    # PRACTICE (1 = more than once a week, 2 = weekly, 3 = monthly)
    if "F028" in d:
        d["practice"] = (d["F028"] <= 3).astype(float).where(d["F028"].notna())
        d["weekly_attend"] = (d["F028"] <= 2).astype(float).where(d["F028"].notna())
    else:
        d["practice"] = d["weekly_attend"] = np.nan
    # extras
    d["god_important"] = (d["F063"] >= 8).astype(float).where(d["F063"].notna()) if "F063" in d else np.nan
    d["religious_person"] = (d["F034"] == 1).astype(float).where(d["F034"].notna()) if "F034" in d else np.nan
    # daily prayer (F028B: 1 several times a day, 2 once a day); asked only from 2011
    d["pray_daily"] = (d["F028B"] <= 2).astype(float).where(d["F028B"].notna()) if "F028B" in d else np.nan
    # a measure is used for a survey only if at least half of respondents answered it
    for v in list(DIMENSIONS) + list(EXTRAS):
        share = d[v].notna().groupby(d["year"]).transform("mean")
        d.loc[share < 0.5, v] = np.nan
    d["sex"] = d["X001"].map({1: "men", 2: "women"}) if "X001" in d else "all"
    return d


# ----------------------------------------------------------------------------
# 4. Descriptive tables
# ----------------------------------------------------------------------------
def wmean(x, w):
    m = x.notna()
    return np.nan if m.sum() == 0 else float(np.average(x[m], weights=w[m]))


def table_by(d, keys, vars_):
    rows = []
    for k, g in d.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        row["n"] = len(g)
        for v in vars_:
            row[v] = wmean(g[v], g["w"])
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. Models: weighted logistic regression (IRLS) in plain numpy
# ----------------------------------------------------------------------------
def logit_fit(X, y, w, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        W = w * p * (1 - p) + 1e-9
        z = X @ beta + (y - p) / (p * (1 - p) + 1e-9)
        new = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1]),
                              X.T @ (W * z))
        if np.max(np.abs(new - beta)) < 1e-8:
            beta = new
            break
        beta = new
    return beta


CENTER_YEAR, CENTER_BIRTH = 2000.0, 1960.0
MODELS = {
    # name: (uses birth year, uses survey year, description)
    "A_trend": (False, True, "Period trend only: the national share keeps moving as it did between waves"),
    "B_cohort": (True, False, "Cohort replacement only: each cohort keeps its level; young cohorts replace old ones"),
    "C_cohort_period": (True, True, "Cohort replacement + period trend: generational change and a shared shift over time"),
}


def design(birth, year, model):
    use_b, use_y, _ = MODELS[model]
    cols = [np.ones(len(birth))]
    if use_b:
        cols.append((np.asarray(birth) - CENTER_BIRTH) / 10)
    if use_y:
        cols.append((np.asarray(year) - CENTER_YEAR) / 10)
    return np.column_stack(cols)


def predict_share(beta, model, year, ages, age_w):
    """Population share in `year` for an age structure (ages, weights)."""
    births = year - ages
    X = design(births, np.full(len(ages), year), model)
    p = 1 / (1 + np.exp(-X @ beta))
    return float(np.average(p, weights=age_w))


def age_structure(g):
    """Weighted distribution of single years of age 18–85 in one survey."""
    a = g["age"].clip(18, 85).round()
    s = g.groupby(a)["w"].sum()
    return s.index.values.astype(float), s.values


def fit_predict(d, var, model, year, ages, age_w, n_boot=200, seed=1):
    s = d[d[var].notna() & d["birth_year"].notna()]
    if s["year"].nunique() < 2 and MODELS[model][1]:
        return np.nan, np.nan, np.nan
    X = design(s["birth_year"].values, s["year"].values, model)
    y, w = s[var].values, s["w"].values
    beta = logit_fit(X, y, w)
    point = predict_share(beta, model, year, ages, age_w)
    # bootstrap: resample respondents within each survey
    rng = np.random.default_rng(seed)
    groups = [np.where(s["survey"].values == sv)[0] for sv in s["survey"].unique()]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        b = logit_fit(X[idx], y[idx], w[idx], iters=25)
        boots.append(predict_share(b, model, year, ages, age_w))
    if not boots:
        return point, point, point
    lo, hi = np.percentile(boots, [5, 95])
    return point, min(lo, point), max(hi, point)


# ----------------------------------------------------------------------------
# 6. Main pipeline
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--country", type=int, default=792)
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = recode(load(args.data, args.country))
    allvars = list(DIMENSIONS) + list(EXTRAS)

    # --- tables ------------------------------------------------------------
    by_wave = table_by(d, ["survey", "year"], allvars).sort_values("year")
    by_cohort = table_by(d, ["cohort", "year"], list(DIMENSIONS)).sort_values(["cohort", "year"])
    by_sex = table_by(d, ["year", "sex"], list(DIMENSIONS) + ["pray_daily"]).sort_values(["year", "sex"])
    by_wave.round(3).to_csv(f"{args.out}/table_by_wave.csv", index=False)
    by_cohort.round(3).to_csv(f"{args.out}/table_by_cohort_and_wave.csv", index=False)
    by_sex.round(3).to_csv(f"{args.out}/table_by_sex_and_wave.csv", index=False)
    print("\nSurveys found:\n", by_wave[["survey", "n"]].to_string(index=False))
    if d["year"].nunique() < 3:
        print("\nWARNING: fewer than three survey years for this country.")

    # 2036 age structure: TurkStat-based projection (see AGE_2036); sensitivity: latest survey's
    last_year = d["year"].max()
    ages, age_w = projected_age_structure()
    s_ages, s_w = age_structure(d[d["year"] == last_year])

    # --- forecast ----------------------------------------------------------
    fc_rows = []
    for var in DIMENSIONS:
        for m in MODELS:
            p, lo, hi = fit_predict(d, var, m, FORECAST_YEAR, ages, age_w, args.boot)
            fc_rows.append(dict(dimension=var, model=m, point=p, lo90=lo, hi90=hi))
    fc = pd.DataFrame(fc_rows)
    # sensitivity: same models, but the age structure of the latest survey
    sens = []
    for var in DIMENSIONS:
        for m in MODELS:
            p, _, _ = fit_predict(d, var, m, FORECAST_YEAR, s_ages, s_w, n_boot=0)
            sens.append(p)
    fc["point_if_survey_age_structure"] = sens
    fc.round(3).to_csv(f"{args.out}/forecast_2036_by_model.csv", index=False)
    summary = (fc.groupby("dimension")
               .agg(central=("point", "mean"), low=("lo90", "min"), high=("hi90", "max"))
               .reset_index())
    summary.round(3).to_csv(f"{args.out}/forecast_2036_summary.csv", index=False)

    # --- back-cast: hide the latest year, predict it from earlier years ----
    bc_rows = []
    test = d[d["year"] == last_year]
    t_ages, t_w = age_structure(test)
    train = d[d["year"] < last_year]
    for var in DIMENSIONS:
        observed = wmean(test[var], test["w"])
        for m in MODELS:
            if train[var].notna().sum() == 0:
                p = lo = hi = np.nan
            else:
                p, lo, hi = fit_predict(train, var, m, last_year, t_ages, t_w, args.boot)
            bc_rows.append(dict(dimension=var, model=m, year=int(last_year),
                                observed=observed, predicted=p, lo90=lo, hi90=hi,
                                error_pp=None if np.isnan(p) else 100 * (p - observed),
                                inside_range=None if np.isnan(p) else bool(lo <= observed <= hi)))
    bc = pd.DataFrame(bc_rows)
    bc.round(3).to_csv(f"{args.out}/backcast_{int(last_year)}.csv", index=False)

    # --- charts ------------------------------------------------------------
    plot_forecast(by_wave, fc, summary, args.out)
    plot_cohorts(by_cohort, args.out)
    plot_backcast(bc, args.out)
    plot_sex(by_sex, args.out)
    write_summary(by_wave, summary, fc, bc, last_year, args.out)
    print(f"\nDone. Results are in '{args.out}/'.\n")
    print(open(f"{args.out}/results_summary.md", encoding="utf-8").read())
    print(by_cohort.round(3).to_string(index=False))


# ----------------------------------------------------------------------------
# 7. Charts and text summary
# ----------------------------------------------------------------------------
COLORS = {"believing": "#2a6f97", "belonging": "#6a994e", "practice": "#bc4749"}


def plot_forecast(by_wave, fc, summary, out):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for var, label in DIMENSIONS.items():
        obs = by_wave.dropna(subset=[var]).groupby("year")[var].mean()
        if obs.empty:
            continue
        c = COLORS[var]
        ax.plot(obs.index, 100 * obs.values, "o-", color=c, label=label)
        s = summary[summary.dimension == var].iloc[0]
        x0, y0 = obs.index[-1], 100 * obs.values[-1]
        ax.fill_between([x0, FORECAST_YEAR], [y0, 100 * s.low], [y0, 100 * s.high],
                        color=c, alpha=0.15)
        ax.plot([x0, FORECAST_YEAR], [y0, 100 * s.central], "--", color=c)
        ax.errorbar(FORECAST_YEAR, 100 * s.central,
                    yerr=[[100 * (s.central - s.low)], [100 * (s.high - s.central)]],
                    fmt="s", color=c, capsize=4)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of adults")
    ax.set_title("Turkey: believing, belonging and practice, observed and forecast to 2036")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/fig1_forecast_2036.png", dpi=150)
    plt.close(fig)


def plot_cohorts(by_cohort, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    years = sorted(by_cohort["year"].unique())
    cmap = plt.get_cmap("viridis")
    ycol = {y: cmap(i / max(1, len(years) - 1)) for i, y in enumerate(years)}
    for ax, (var, label) in zip(axes, DIMENSIONS.items()):
        sub = by_cohort.dropna(subset=[var])
        sub = sub[sub["n"] >= 30]  # hide tiny cells
        for yr, g in sub.groupby("year"):
            ax.plot(g["cohort"].astype(str), 100 * g[var], "o-", label=int(yr),
                    color=ycol[yr], alpha=0.85)
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of cohort")
    axes[-1].legend(title="Survey year", fontsize=7, frameon=False)
    fig.suptitle("Turkey: religion by birth cohort (each line = one survey wave; cells n ≥ 30)")
    fig.tight_layout()
    fig.savefig(f"{out}/fig2_by_cohort.png", dpi=150)
    plt.close(fig)


def plot_backcast(bc, out):
    bc = bc.dropna(subset=["predicted"])
    if bc.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = []
    for i, r in enumerate(bc.itertuples()):
        ax.errorbar(i, 100 * r.predicted, yerr=[[100 * (r.predicted - r.lo90)],
                                                [100 * (r.hi90 - r.predicted)]],
                    fmt="o", color=COLORS[r.dimension], capsize=4)
        ax.plot(i, 100 * r.observed, "kx", markersize=10)
        labels.append(f"{r.dimension}\n{r.model}")
    ax.set_xticks(range(len(labels)), labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("%")
    ax.set_title(f"Back-cast of {int(bc.year.iloc[0])}: predicted range (dot + bar) vs observed (×)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig3_backcast.png", dpi=150)
    plt.close(fig)


def plot_sex(by_sex, out):
    if by_sex["sex"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for sex, g in by_sex.dropna(subset=["practice"]).groupby("sex"):
        ax.plot(g["year"], 100 * g["practice"], "o-", label=sex)
    ax.set_ylabel("% attending at least monthly")
    ax.set_title("Turkey: practice (service attendance) by sex")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig4_practice_by_sex.png", dpi=150)
    plt.close(fig)


def pct(x):
    return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"


def write_summary(by_wave, summary, fc, bc, last_year, out):
    L = ["# Results summary (generated by religion2036.py)\n",
         "## Observed, by survey\n",
         "| survey | n | believing | belonging | practice (monthly+) | weekly | prays daily | God important 8–10 | religious person |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in by_wave.itertuples():
        L.append(f"| {r.survey} | {r.n} | {pct(r.believing)} | {pct(r.belonging)} | {pct(r.practice)} "
                 f"| {pct(r.weekly_attend)} | {pct(r.pray_daily)} | {pct(r.god_important)} | {pct(r.religious_person)} |")
    L += ["\nn = all respondents in the survey; shares are weighted (S017) among valid answers. "
          "A measure is blank for a survey where fewer than half of respondents answered it.\n"]
    L += ["\n## Forecast for 2036\n",
          "Central = average of the three models; range = lowest 5th to highest 95th percentile across models.\n",
          "| dimension | central | range |", "|---|---|---|"]
    for r in summary.itertuples():
        L.append(f"| {r.dimension} | {pct(r.central)} | {pct(r.low)} – {pct(r.high)} |")
    L += ["\n### By model\n", "| dimension | model | point | 90% range | point if age structure of latest survey |", "|---|---|---|---|---|"]
    for r in fc.itertuples():
        L.append(f"| {r.dimension} | {r.model} | {pct(r.point)} | {pct(r.lo90)} – {pct(r.hi90)} | {pct(r.point_if_survey_age_structure)} |")
    L += [f"\n## Back-cast: predicting {int(last_year)} from earlier waves only\n",
          "| dimension | model | observed | predicted | 90% range | error (pp) | observed inside range? |",
          "|---|---|---|---|---|---|---|"]
    for r in bc.itertuples():
        err = "n/a" if r.error_pp is None or pd.isna(r.error_pp) else f"{r.error_pp:+.1f}"
        L.append(f"| {r.dimension} | {r.model} | {pct(r.observed)} | {pct(r.predicted)} | "
                 f"{pct(r.lo90)} – {pct(r.hi90)} | {err} | {r.inside_range} |")
    L += ["\n## Models\n"] + [f"- **{k}**: {v[2]}" for k, v in MODELS.items()]
    L += ["\n## Assumptions and limits\n",
          "- 2036 adult age structure: " + ", ".join(f"{a}–{b}: {int(100*v)}%" for (a, b), v in AGE_2036.items())
          + " (approximation from TurkStat's main-scenario projection of the 65+ share). The last column of the "
          "by-model table shows how much the result moves if the latest survey's own age structure is used instead.",
          "- Belonging: in WVS 1990, 1996 and 2001 (Turkey) 'no denomination' was missing or never chosen, "
          "so belonging is measured only from 2007 on.",
          "- Cohorts born after the last survey (2036 adults aged ~18–35) are extrapolated, not observed.",
          "- F028 measures attendance at services; in Turkey mosque attendance is mainly a male practice, "
          "so 'practice' for women is under-measured (see fig4).",
          "- Question wording and sampling differ between EVS and WVS and between waves."]
    with open(f"{out}/results_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
