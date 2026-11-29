# Will the Code Recover? Forecasting U.S. Software-Development Job Postings

**CSCI E-116 Dynamic Modeling and Forecasting in Big Data (Harvard Extension), Final Project.** Ganapathy Lakshmanaperumal, Fall 2026.

- **Live dashboard:** https://lilly-tech-collab.github.io/software-jobs-forecast-lab/
- **Source code:** https://github.com/Lilly-Tech-Collab/software-jobs-forecast-lab

The project forecasts the Indeed **Software Development** job postings index, using a panel of 47 occupational sectors (daily data from 2020 to 2026, 231,616 raw rows) plus two FRED macro series. It compares **27 forecasters** on the same out-of-sample window:

- **13 conventional forecasters:**
  - **Single models:** naive, drift, ETS, ARIMA, Theta, STL+ETS, Prophet, a FAVAR dynamic factor model, Random Forest, XGBoost, and an ARIMAX with the 10-year Treasury yield and the Nasdaq.
  - **Ensembles:** a classical ensemble, and a hybrid of the classical ensemble and Chronos-2.
- **14 AI forecasters:**
  - **Time-series foundation models:** Amazon Chronos-Bolt, Chronos-2, and Chronos-2 with past-only covariates, run zero-shot.
  - **Frontier LLMs:** Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5, each run with two prompts, plus an ensemble of those six runs.
  - **Local open LLMs:** Llama 3 8B and Qwen 3.5 4B, run through Ollama with the same two prompts.

The test is out of sample. Models are trained through **28 Jun 2026**, and the hold-out is the 17 weeks from Jul to Oct 2026. That window falls after the Claude models' June-2026 knowledge cutoff. The main test is backed by three checks:
- a 21-origin rolling backtest;
- an all-sector horse race;
- three independent runs of every Claude configuration (18 runs in total).

Diebold–Mariano tests use a HAC (Newey–West) variance, because multi-step forecast errors, and the overlapping backtest origins, are serially correlated.

## Deliverables
| File | What it is |
|---|---|
| `FinalProject_Report_Ganapathy_Lakshmanaperumal.docx` / `.pdf` | Written report (17 pages) with an executive summary |
| `FinalProject_Slides_Ganapathy_Lakshmanaperumal.pptx` | Slide deck (10 slides) with speaker notes |
| `dashboard/index.html` | Interactive dashboard (Option B). It is live on GitHub Pages and also works offline as one file. |
| `CRISP-DM_Tracker_FinalProject_Ganapathy_Lakshmanaperumal.xlsx` | CRISP-DM tracker |
| `output/` | Tables (CSV/XLSX), figures (`figs/`), console log, the Claude repeat-run table and the dashboard data |
| `ai_forecasts/` | LLM prompts, raw AI answers (JSON; repeat runs are in `raw/repeats/`) and tidy AI forecasts |

## Reproduce (Windows, R 4.6 and Python 3.14)
```
Rscript code/01_data_prep.R             # downloads Indeed data and builds the weekly panel, split and backtest origins
Rscript code/01b_macro_data.R           # downloads FRED DGS10 and NASDAQCOM and builds data/macro_weekly.csv
python  code/02_ai_forecasts.py         # Chronos (incl. Chronos-2 + covariates) and Ollama forecasts; collects the Claude JSON answers
Rscript code/03_models_and_evaluation.R # all models, hold-out test, backtest, sector race, repeat-run check, forward forecast, figures
python  code/04_build_dashboard.py      # writes dashboard/index.html
```
- **R packages:** forecast, prophet, vars, randomForest, xgboost, tseries, ggplot2, dplyr, tidyr, scales, writexl, jsonlite, zoo.
- **Python packages:** pandas, torch, chronos-forecasting (>= 2.3), requests. Chronos needs `huggingface-hub < 1.0`; a separate virtual environment avoids conflicts with other packages. Ollama must be running with `llama3` and `qwen3.5:4b` pulled.
- Setting `FP_REUSE_BT=1` reuses the cached backtest.

## How the Claude forecasts were produced
Each Claude model ran as an isolated Claude Code sub-agent, with a fresh context. Its only instruction was to read one prompt file (`ai_forecasts/prompts/`) with a single tool call and to use no other tool: no web, no code and no other files. Every agent made exactly one read, and the answers are saved verbatim.

- **First run** (9 Nov 2026): the pre-registered forecasts, saved in `ai_forecasts/raw/claude_*.json` and used in the main table.
- **Two repeat runs** (28 Nov 2026): run with new agents under the same protocol, saved in `ai_forecasts/raw/repeats/` and used to measure run-to-run variation.
- **Prompt A** gives the anonymous weekly numbers only.
- **Prompt B** adds what the series is and permits domain knowledge up to 28 Jun 2026.

## AI tools used
- **Claude Code (Claude Opus 5.5)** helped design the study and write and debug the R and Python code, the dashboard, the report and the slides. It also ran the repeat Claude forecasts as isolated sub-agents.
- **Claude Opus, Sonnet and Haiku 5.5, Chronos, Llama 3 and Qwen 3.5** are themselves the forecasters under evaluation.

All results were run and checked.

## Data
- **Job postings:** Indeed Hiring Lab, *Job Postings Tracker* (https://github.com/hiring-lab/job_postings_tracker), CC BY 4.0. The same Software Development series is on FRED as `IHLIDXUSTPSOFTDEVE`.
- **Macro covariates:** FRED `DGS10` (10-year Treasury yield) and `NASDAQCOM` (Nasdaq Composite), Federal Reserve Bank of St. Louis.
