###################################################################
# Harvard Extension - CSCI E-116 Dynamic Modeling and Forecasting in Big Data
# Final Project - Step 1b: macro covariates from FRED
# Student: Ganapathy Lakshmanaperumal
#
# Downloads two daily FRED series (no API key needed) and averages them to the same
# Sunday-ending weeks as data/weekly_panel.csv:
#   DGS10      10-year Treasury constant-maturity yield (%)  -> cost of capital for tech
#   NASDAQCOM  Nasdaq Composite index                          -> tech valuations / funding
# Output: data/macro_weekly.csv (week, dgs10, nasdaq)
# Kept separate from 01_data_prep.R so the Indeed snapshot is not re-downloaded.
# AI acknowledgment: written with help from Claude Code (Anthropic).
###################################################################
if (!dir.exists("data")) stop("Run from the project folder")
suppressPackageStartupMessages({ library(dplyr); library(tidyr) })

fred <- function(id) {
  f <- file.path("data", paste0("fred_", id, ".csv"))
  ok <- tryCatch({ download.file(paste0("https://fred.stlouisfed.org/graph/fredgraph.csv?id=", id, "&cosd=2020-01-01"),
                                 f, quiet = TRUE, mode = "wb"); TRUE }, error = function(e) FALSE)
  cat(id, if (ok) "downloaded" else "download failed - using local snapshot", "\n")
  d <- read.csv(f, stringsAsFactors = FALSE); names(d) <- c("date", "value")
  d$date <- as.Date(d$date); d$value <- suppressWarnings(as.numeric(d$value))   # "." = market holiday
  d[!is.na(d$value), ]
}
panel_wk <- as.Date(read.csv("data/weekly_panel.csv")$week)
weekly <- function(d) {
  d$week <- d$date + (7 - as.integer(format(d$date, "%u"))) %% 7
  d %>% group_by(week) %>% summarise(value = mean(value), .groups = "drop")
}
m <- data.frame(week = panel_wk) %>%
  left_join(weekly(fred("DGS10")) %>% rename(dgs10 = value), by = "week") %>%
  left_join(weekly(fred("NASDAQCOM")) %>% rename(nasdaq = value), by = "week") %>%
  tidyr::fill(dgs10, nasdaq, .direction = "down")
stopifnot(!anyNA(m))
write.csv(m, "data/macro_weekly.csv", row.names = FALSE)
cat("Macro covariates:", nrow(m), "weeks,", format(min(m$week)), "to", format(max(m$week)), "\n")
