###################################################################
# Harvard Extension - Dynamic Modeling and Forecasting in Big Data (CSCI E-116)
# Final Project - Step 1: data download and preparation
#   "Will the Code Recover? Forecasting U.S. Software-Development Job Postings
#    with Classical, Machine-Learning, Foundation-Model and LLM Forecasters"
# Student: Ganapathy Lakshmanaperumal
#
# Source: Indeed Hiring Lab, Job Postings Tracker (public, CC-BY 4.0)
#   https://github.com/hiring-lab/job_postings_tracker  (US folder)
#   Daily index of job postings, 7-day trailing average, 1 Feb 2020 = 100,
#   47 occupational sectors x {total, new} postings, 2020-02-01 to latest.
#   The same Software Development series is on FRED as IHLIDXUSTPSOFTDEVE.
#
# Output (data/):
#   job_postings_by_sector_US.csv  raw daily panel (snapshot kept for reproducibility)
#   aggregate_job_postings_US.csv  raw daily all-sector index
#   weekly_panel.csv               weekly mean of total postings, 47 sectors + aggregate
#   split.csv                      train / test boundary used by every model
#   ai_input_software_weekly_train.csv  the ONLY data given to the AI forecasters
#
# AI acknowledgment: I used Claude Code (Anthropic) to help write and debug this code.
###################################################################

# Run from the project folder (the one that will contain data/).
dir.create("data", showWarnings = FALSE)

suppressPackageStartupMessages({ library(dplyr); library(tidyr) })

base <- "https://raw.githubusercontent.com/hiring-lab/job_postings_tracker/master/US/"
for (f in c("job_postings_by_sector_US.csv", "aggregate_job_postings_US.csv")) {
  ok <- tryCatch({ download.file(paste0(base, f), file.path("data", f), quiet = TRUE, mode = "wb"); TRUE },
                 error = function(e) FALSE)
  cat(f, if (ok) "downloaded" else "download failed - using local snapshot", "\n")
}

sec <- read.csv("data/job_postings_by_sector_US.csv", stringsAsFactors = FALSE)
agg <- read.csv("data/aggregate_job_postings_US.csv", stringsAsFactors = FALSE)
sec$date <- as.Date(sec$date); agg$date <- as.Date(agg$date)
cat("Raw sector panel:", nrow(sec), "rows,", length(unique(sec$display_name)), "sectors,",
    format(min(sec$date)), "to", format(max(sec$date)), "\n")

daily <- sec %>% filter(variable == "total postings") %>%
  select(date, sector = display_name, value = indeed_job_postings_index) %>%
  bind_rows(agg %>% filter(variable == "total postings") %>%
              transmute(date, sector = "All Sectors (SA)", value = indeed_job_postings_index_SA))

# Weekly mean, weeks ending Sunday; keep complete weeks only
daily$week <- daily$date + (7 - as.integer(format(daily$date, "%u"))) %% 7
weekly <- daily %>% group_by(sector, week) %>% summarise(value = mean(value), n = n(), .groups = "drop") %>%
  filter(n == 7) %>% select(-n) %>% pivot_wider(names_from = sector, values_from = value) %>% arrange(week)
weekly <- weekly[complete.cases(weekly), ]
write.csv(weekly, "data/weekly_panel.csv", row.names = FALSE)
cat("Weekly panel:", nrow(weekly), "weeks x", ncol(weekly) - 1, "series,",
    format(min(weekly$week)), "to", format(max(weekly$week)), "\n")

# Train / test split. The test window starts AFTER the June-2026 training cutoff of the
# Claude models used as LLM forecasters, so they cannot have memorised the test values.
train_end <- as.Date("2026-06-28")
test_wk   <- weekly$week[weekly$week > train_end]
write.csv(data.frame(train_end = train_end, test_start = min(test_wk), test_end = max(test_wk),
                     h = length(test_wk)), "data/split.csv", row.names = FALSE)
cat("Train: through", format(train_end), "| Test:", format(min(test_wk)), "to", format(max(test_wk)),
    "(", length(test_wk), "weeks )\n")

ai_in <- weekly %>% filter(week <= train_end) %>% transmute(week_ending = week, index = round(`Software Development`, 2))
write.csv(ai_in, "data/ai_input_software_weekly_train.csv", row.names = FALSE)
cat("AI input file:", nrow(ai_in), "weekly values\n")

# Rolling-origin backtest (pre-test period only): forecast origins every 8 weeks from
# 2023-01-01, horizon 17 weeks, all target weeks on or before train_end.
wk <- weekly$week
orig <- wk[wk >= as.Date("2023-01-01") & wk + 7 * 17 <= train_end]
orig <- orig[seq(1, length(orig), by = 8)]
write.csv(data.frame(origin = orig), "data/backtest_origins.csv", row.names = FALSE)
cat("Backtest origins:", length(orig), "(", format(min(orig)), "to", format(max(orig)), ")\n")
