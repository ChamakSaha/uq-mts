# Data

Three public multivariate time-series benchmarks, in the exact form distributed with the
[Time-Series-Library (TSLib)](https://github.com/thuml/Time-Series-Library) and used by Autoformer,
DLinear, PatchTST, iTransformer and ProbTS. **The data files are not stored in this repository**; download them with
`python scripts/download_data.py` (TSLib copies, CC BY 4.0 on Hugging Face). The files in `raw/` are unmodified copies; every script
checks their SHA-256 checksum (`uqmts/config.py`) and warns if a file differs.

| File | Dataset | Variables | Rows | Frequency | SHA-256 |
|---|---|---|---|---|---|
| `raw/ETTh2.csv` | ETTh2 | 7 | 17,420 | hourly | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` |
| `raw/exchange_rate.csv` | Exchange Rate | 8 | 7,588 | daily (business days) | `48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842` |
| `raw/national_illness.csv` | ILI | 7 | 966 | weekly | `93601f64d2566dc796ca4305adad8b8560c2db1a1ff04543c3bd813a7263570a` |

Verify with `sha256sum data/raw/*.csv` (Linux/macOS) or `pytest -q tests -k checksums`.

## Sources and licences

| Dataset | Original source | Cite | Licence |
|---|---|---|---|
| ETTh2 | Electricity Transformer Dataset, <https://github.com/zhouhaoyi/ETDataset> (`ETT-small/ETTh2.csv`; byte-identical to the TSLib copy) | Zhou et al., *Informer*, AAAI 2021 | CC BY 4.0 |
| Exchange Rate | <https://github.com/laiguokun/multivariate-time-series-data> | Lai et al., *LSTNet*, SIGIR 2018 | see source repository |
| ILI | US CDC ILINet (FluView), <https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html>; benchmark version prepared by Autoformer (<https://github.com/thuml/Autoformer>) | CDC FluView; Wu et al., *Autoformer*, NeurIPS 2021 | US government public data |

TSLib download: Google Drive / Hugging Face links in the TSLib README
(<https://huggingface.co/datasets/thuml/Time-Series-Library>, folders `ETT-small/`, `exchange_rate/`, `illness/`).

## Variables

**ETTh2** - an electricity transformer in China (Zhou et al., 2021). Loads at three voltage levels,
each split into "useful" and "useless" (reactive) load, plus the target, oil temperature.

| Column | Meaning |
|---|---|
| HUFL, HULL | High useful load, high useless load |
| MUFL, MULL | Middle useful load, middle useless load |
| LUFL, LULL | Low useful load, low useless load |
| OT | Oil temperature |

**Exchange Rate** - daily exchange rates of eight currencies against the US dollar, 1990-2016 (Lai et al., 2018).
The columns are unnamed (`0`-`6`, `OT`). The currency of each column is **inferred** from the 1990 levels
(US dollars per unit of currency, e.g. AUD 0.79, GBP 1.61, JPY 0.0068):

| Column | 0 | 1 | 2 | 3 | 4 | 5 | 6 | OT |
|---|---|---|---|---|---|---|---|---|
| Currency | AUD | GBP | CAD | CHF | CNY | JPY | SGD | NZD |

**ILI** - weekly influenza-like-illness surveillance for the USA (CDC ILINet), national level.

| Column | Meaning |
|---|---|
| % WEIGHTED ILI | % of outpatient visits for influenza-like illness, weighted by state population |
| %UNWEIGHTED ILI | the same, unweighted |
| AGE 0-4, AGE 5-24 | number of ILI patients in each age group |
| ILITOTAL | total number of ILI patients |
| NUM. OF PROVIDERS | number of reporting healthcare providers |
| OT | total number of patients seen ("TOTAL PATIENTS" in the CDC export) |

## Known quirks (documented, not altered)

1. **Placeholder dates (Exchange, ILI).** The `date` column of these two files is a running index,
   not the real calendar. No model uses dates; the experiments drop the column.
   * Exchange: the dates run daily from 1990-01-01 to 2010-10-10, but the data cover 1990-2016 in
     business days. The exact calendar alignment is not documented by the original authors.
   * ILI: the dates run weekly from 2002-01-01 to 2020-06-30. Matching the values against a CDC ILINet
     export shows that the rows are the CDC weeks **2002-W40 to 2021-W13** (week starts 2002-09-29 to
     2021-03-28). The EDA uses this reconstructed calendar for plots only.
2. **Column order (Exchange).** The original LSTNet file has New Zealand before Singapore; the TSLib
   file swaps the last two columns. We keep the TSLib order (the benchmark everyone uses).
3. **Data revisions (ILI).** The CDC revises past weeks when late reports arrive. 62 of the 966 weeks
   (all in 2017-2021) differ by more than 1 % from a CDC export downloaded in 2026. We keep the
   benchmark values so results remain comparable with prior work.
4. **Unused rows (ETTh2).** Following the Informer protocol, only the first 20 months (14,400 hours:
   12 / 4 / 4 months for train / validation / test) are used; the last 3,020 hours are not.
5. **Repeated values.** ETTh2 has 372 hours in which no variable changes from the previous hour, and
   some loads sit exactly at one value for long periods (e.g. HULL = 0 in 22 % of hours, LULL = 0 in
   33 %, MUFL = 88.298 in 5.9 %). Exchange has 182 days with no change in any currency (likely
   holidays carried forward), and CNY is near-constant for long stretches (managed exchange rate).
   These are properties of the data and are kept.

See `results/eda/EDA_SUMMARY.md` and `notebooks/01_exploratory_data_analysis.ipynb` for the full analysis.
