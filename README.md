# Religion in Turkey, 2036: believing, belonging, practice

Individual homework, Sociology (KSE), autumn 2026. Author: Valeriia Lukina.

**Question:** what will religion in Turkey look like in 2036: who will believe, who will belong, and who will practise?

**My own forecast**, written before using AI or the data: [`MY_FORECAST_TURCEY.md`](MY_FORECAST_TURCEY.md). It was the first commit and has not been edited since.

## Data

**WVS Trend File 1981–2022, v4.1** (Haerpfer et al. 2022, doi:10.14281/18241.27). This is the WVS half of the joint EVS/WVS trend data (Integrated Values Surveys), downloaded from worldvaluessurvey.org (page "WVS/EVS Trend 1981–2022"). Turkey also took part in EVS 2001 and 2008. Those surveys are in the EVS Trend File (GESIS, ZA7503), which was not merged in here. With six WVS waves, the requirement of at least three waves is met, but adding the two EVS surveys would be the first improvement.

Turkey (S003 = 792) has **6 survey waves**: 1990, 1996, 2001, 2007, 2011, 2018 (n = 11,658 adults).
The data file is not in this repository because of its licence and size. To reproduce, download it and run the script.

## Main results ([full tables](results/results_summary.md))

| | 1996 | 2001 | 2007 | 2011 | 2018 | **2036 forecast (range)** |
|---|---|---|---|---|---|---|
| **Believing**: believes in God | 98% | 98% | – | 99% | 95% | **94% (89–97%)** |
| **Belonging**: belongs to a denomination | – | – | 99% | 99% | 99% | **98% (94–99%)** |
| **Practice**: attends services monthly+ | 53% | 40% | 36% | 38% | 42% | **37% (33–42%)** |
| *God very important (8–10 of 10)* | 91% | 89% | 91% | 89% | 66% | *(not forecast)* |
| *Prays at least daily* | – | – | – | 64% | 56% | *(not forecast)* |

Practice is strongly gendered. In every wave 58–73% of men attend monthly or more, but only 7–32% of women. Women, however, pray daily more often than men (2011: 70% vs 58%; 2018: 59% vs 54%). See `fig4`.

![forecast](results/fig1_forecast_2036.png)
![cohorts](results/fig2_by_cohort.png)

## Files

| File | What it is |
|---|---|
| `MY_FORECAST_TURCEY.md` | My own forecast (first commit) |
| `religion2036.py` | The system: recoding, tables by cohort and wave, forecast, back-cast, charts |
| `religion2036.ipynb` | Colab notebook that runs the script |
| `results/` | Tables (CSV), charts (PNG), `results_summary.md` |
| `SCENARIO_2036.md` | One-page scenario for a general reader |
| `AI_log.md` | AI-use log |

Run: `python religion2036.py Trends_VS_1981_2022_Stata_v4_1.dta --country 792 --out results`

## Measures

| Dimension | Variable | Coded as 1 |
|---|---|---|
| Believing | F050 "Do you believe in God?" | yes |
| Belonging | F024; F024 is not asked in Turkey, so F025 (denomination) is used, coded 0 if "none" | any denomination |
| Practice | F028 attendance at religious services | at least once a month (codes 1–3) |
| Extra checks | F063 importance of God; F034 religious person; F028B prayer; F028 weekly | 8–10; "religious"; daily+; weekly+ |

Weighted by S017. Cohorts are decades of birth (X002). Codes below 0 are treated as missing. A measure is left out for a survey where fewer than half of respondents answered it.

## Method

1. **By cohort and by wave**: weighted shares for each survey and for each birth decade within each survey (`table_by_cohort_and_wave.csv`, `fig2`).
2. **Forecast to 2036**: three weighted logistic models:
   - **A**: period trend only;
   - **B**: cohort replacement only (each generation keeps its level, and young cohorts replace old ones);
   - **C**: cohort + period.
   Each model predicts the 2036 adult population using an age structure based on TurkStat's main-scenario projection (the 65+ share rises to about 16% of the total population, about 20% of adults). The 90% range of each model comes from a bootstrap with 200 resamples. **Reported range = the lowest 5th to the highest 95th percentile across the three models.**
3. **Back-cast (self-test)**: the 2018 wave is hidden, the models are fitted on 1990–2011, and they "predict" 2018:

| | observed 2018 | predicted (3 models) | error |
|---|---|---|---|
| Believing | 95% | 98–99% | +2.5 to +4.1 pp: missed the 2018 dip |
| Belonging | 99% | 99–100% | −0.0 to +0.8 pp: good |
| Practice | 42% | 34–35% | −7.3 to −8.2 pp: missed the 2018 rise |

The back-cast shows that the models catch slow trends but not sudden shifts between waves. The 2036 range should therefore be read as a minimum level of uncertainty.

## Data problems found and how they were handled

- **1996**: 405 respondents were not asked the religion block (code −3), but F025 records them as "no denomination". They are set to missing. Without this fix, belonging in 1996 would read 86% instead of about 100%.
- **Belonging 1990–2001**: "no denomination" is missing (1990) or never chosen (1996, 2001). This suggests the answer was not offered, so belonging is measured only from 2007 (3 waves).
- **Believing 1990 and 2007**: F050 was not asked.
- **2018 sample**: only about 2% of respondents are over 60, compared with roughly one in six Turkish adults. 2018 figures therefore describe a younger population than the real one. The 2036 forecast uses the TurkStat-based age structure, not the survey's. The sensitivity column in the results shows the difference is at most 3 pp.
- **1996 practice (53%)** stands out. The weights in 1996 vary strongly (0.18–5.4), and unweighted the figure is 44%.
- **F028** measures attendance at services. In Turkey that mostly means men at the mosque (Friday prayer), so it under-measures women's practice.
