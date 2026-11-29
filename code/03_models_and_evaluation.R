###################################################################
# Harvard Extension - Dynamic Modeling and Forecasting in Big Data (CSCI E-116)
# Final Project - Step 3: models, validation, AI-vs-classical comparison, forward forecast
#   "Will the Code Recover? Forecasting U.S. Software-Development Job Postings"
# Student: Ganapathy Lakshmanaperumal
#
# Inputs : data/weekly_panel.csv, data/split.csv, data/backtest_origins.csv  (from 01_data_prep.R)
#          data/macro_weekly.csv (from 01b_macro_data.R)
#          ai_forecasts/ai_forecasts_test.csv, ai_forecasts/chronos_backtest.csv, chronos2_cov_backtest.csv,
#          claude_repeats_test.csv (from 02_ai_forecasts.py)
# Target : Indeed Software Development job postings index (weekly mean, Feb-2020 = 100)
# Split  : train 2020-02-09 .. 2026-06-28 (334 weeks); test 2026-07-05 .. 2026-10-25 (17 weeks)
# Models (all fitted on log index, forecasts back-transformed):
#   Naive (random walk), RW + drift, ETS (auto, damped allowed), auto.arima, Theta, STL+ETS (52-week
#   seasonality), Prophet, FAVAR dynamic factor model (PCA on 47 sectors + VAR), Random Forest and
#   XGBoost (direct multi-horizon on lags + factors), Classical ensemble (ETS, ARIMA, Theta),
#   ARIMAX (regression with ARIMA errors on the 10y Treasury yield and log Nasdaq, ex-ante),
#   and AI forecasters (Chronos-Bolt, Chronos-2, Chronos-2 + covariates, Claude Opus/Sonnet/Haiku 5.5,
#   Llama 3, Qwen 3.5).
# Validation: 17-week hold-out after the LLMs' training cutoff + 21-origin rolling backtest (2023-2026)
#   + Diebold-Mariano tests (HAC variance, because multi-step errors are serially correlated)
#   + all-47-sector horse race + repeat-run check of the Claude forecasts.
# Packages: forecast, prophet, vars, randomForest, xgboost, tseries, ggplot2, dplyr, tidyr, scales,
#           writexl, jsonlite
# AI acknowledgment: I used Claude Code (Anthropic) to help write and debug this code. All results
#   were run and checked; I take full responsibility for the work.
###################################################################

if (!dir.exists("data")) stop("Run this script from the project folder (the one that contains data/).")
dir.create("output/figs", recursive = TRUE, showWarnings = FALSE)
sink("output/console_output.txt", split = TRUE)

suppressPackageStartupMessages({
  library(forecast); library(prophet); library(vars); library(randomForest); library(xgboost)
  library(tseries); library(ggplot2); library(dplyr); library(tidyr); library(scales)
  library(writexl); library(jsonlite)
})
options(width = 160, scipen = 6, warn = 1)
set.seed(2026)
H <- 17

theme_fp <- theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 13), plot.subtitle = element_text(color = "grey30"),
        legend.position = "bottom", panel.grid.minor = element_blank(),
        plot.caption = element_text(color = "grey45", size = 8))
SRC <- "Source: Indeed Hiring Lab Job Postings Tracker (weekly mean of daily index, 1 Feb 2020 = 100)."
savefig <- function(p, f, w = 9, h = 5) ggsave(file.path("output/figs", f), p, width = w, height = h, dpi = 200, bg = "white")

#########################################
# 0. Data
#########################################
panel  <- read.csv("data/weekly_panel.csv", check.names = FALSE); panel$week <- as.Date(panel$week)
split  <- read.csv("data/split.csv"); train_end <- as.Date(split$train_end)
origins <- as.Date(read.csv("data/backtest_origins.csv")$origin)
if (nzchar(Sys.getenv("FP_QUICK"))) origins <- origins[1:2]   # quick smoke test
sectors <- setdiff(names(panel), c("week", "All Sectors (SA)"))
macro  <- read.csv("data/macro_weekly.csv"); macro$week <- as.Date(macro$week)
stopifnot(identical(macro$week, panel$week))
XREG   <- cbind(dgs10 = macro$dgs10, lnasdaq = log(macro$nasdaq))   # 10y Treasury yield, log Nasdaq
TARGET <- "Software Development"
y_all  <- panel[[TARGET]]; wk_all <- panel$week
tr <- wk_all <= train_end; te <- which(wk_all > train_end)[1:H]
cat("Panel:", nrow(panel), "weeks x", length(sectors), "sectors | train", sum(tr), "weeks | test", length(te), "weeks\n")
cat("Software index: Feb-2020 = 100, peak", round(max(y_all), 1), "on", format(wk_all[which.max(y_all)]),
    ", trough", round(min(y_all[wk_all > as.Date("2023-01-01")]), 1), "on",
    format(wk_all[wk_all > as.Date("2023-01-01")][which.min(y_all[wk_all > as.Date("2023-01-01")])]),
    ", last train", round(y_all[max(which(tr))], 2), ", last test", round(y_all[te[H]], 2), "\n")

#########################################
# 1. Exploratory analysis & story
#########################################
events <- data.frame(date = as.Date(c("2020-03-15", "2022-03-16", "2022-11-30", "2024-09-18")),
                     lab = c("COVID-19", "Fed starts hiking", "ChatGPT launch", "Fed starts cutting"))
d1 <- panel %>% select(week, `Software Development`, `All Sectors (SA)`) %>%
  pivot_longer(-week, names_to = "series", values_to = "index")
p1 <- ggplot(d1, aes(week, index, color = series)) +
  geom_vline(data = events, aes(xintercept = date), linetype = "dashed", color = "grey60") +
  geom_text(data = events, aes(x = date, y = c(252, 252, 240, 252), label = lab), inherit.aes = FALSE, hjust = -0.04, size = 3, color = "grey35") +
  annotate("rect", xmin = min(wk_all[-seq_len(which(tr)[sum(tr)])]), xmax = max(wk_all), ymin = -Inf, ymax = Inf, alpha = 0.08, fill = "#d62728") +
  geom_hline(yintercept = 100, color = "grey40", linewidth = 0.3) +
  geom_line(linewidth = 0.9) + scale_color_manual(values = c("grey50", "#1f4e9c")) +
  labs(title = "Software-development postings: boom, bust, and a tentative 2026 recovery",
       subtitle = "Indeed job postings index, weekly; shaded = 17-week test window (Jul-Oct 2026)", x = NULL, y = "Index (1 Feb 2020 = 100)", color = NULL, caption = SRC) + theme_fp
savefig(p1, "Fig01_software_history.png")

last <- panel[nrow(panel), ]; chat <- panel[which.min(abs(panel$week - as.Date("2022-11-27"))), ]
techs <- c("Software Development", "Data & Analytics", "IT Infrastructure, Operations & Support", "IT Systems & Solutions")
sec_tab <- data.frame(sector = sectors, vs_feb2020 = as.numeric(last[sectors]) - 100,
                      since_chatgpt = 100 * (as.numeric(last[sectors]) / as.numeric(chat[sectors]) - 1)) %>%
  mutate(group = ifelse(sector %in% techs, "Tech / software", "Other sectors")) %>% arrange(vs_feb2020)
write.csv(sec_tab, "output/sector_changes.csv", row.names = FALSE)
p2 <- ggplot(sec_tab, aes(reorder(sector, vs_feb2020), vs_feb2020, fill = group)) + geom_col() + coord_flip() +
  geom_hline(yintercept = 0) + scale_fill_manual(values = c("grey70", "#1f4e9c")) +
  labs(title = "Tech jobs are the laggards of the post-pandemic labor market",
       subtitle = paste0("Change in postings vs. 1 Feb 2020, % (week ending ", format(last$week), ")"),
       x = NULL, y = "% change vs. pre-pandemic baseline", fill = NULL, caption = SRC) + theme_fp + theme(axis.text.y = element_text(size = 7))
savefig(p2, "Fig02_sector_ranking.png", 8, 8)

grp <- panel %>% pivot_longer(all_of(sectors), names_to = "sector") %>%
  mutate(group = ifelse(sector %in% techs, "Tech / software (4 sectors)", "Other 43 sectors")) %>%
  group_by(week, group) %>% summarise(index = mean(value), .groups = "drop")
p3 <- ggplot(grp, aes(week, index, color = group)) + geom_line(linewidth = 0.9) +
  geom_vline(xintercept = as.Date("2022-11-30"), linetype = "dashed") +
  annotate("text", x = as.Date("2022-12-15"), y = 190, label = "ChatGPT\nlaunch", hjust = 0, size = 3) +
  scale_color_manual(values = c("grey50", "#1f4e9c")) +
  labs(title = "The great divergence: tech vs. everything else", subtitle = "Equal-weighted mean of sector indices",
       x = NULL, y = "Index (1 Feb 2020 = 100)", color = NULL, caption = SRC) + theme_fp
savefig(p3, "Fig03_tech_vs_rest.png")

ly <- log(y_all[tr])
cat("\nStationarity (training sample):\n")
cat(sprintf("  ADF log level p = %.3f | ADF diff(log) p = %.3f | KPSS diff(log) p = %.3f\n",
            suppressWarnings(adf.test(ly)$p.value), suppressWarnings(adf.test(diff(ly))$p.value),
            suppressWarnings(kpss.test(diff(ly))$p.value)))
cat("  -> log level is I(1); models work on log levels (ETS/ARIMA) or weekly log changes (FAVAR/ML).\n")

#########################################
# 2. Forecasting functions (each returns data.frame point, lo80, hi80 on the index scale)
#########################################
pi_df <- function(m, l, u) data.frame(point = exp(as.numeric(m)), lo80 = exp(as.numeric(l)), hi80 = exp(as.numeric(u)))
fc_fun <- list(
  "Naive (random walk)" = function(y, ...) { f <- naive(log(y), h = H, level = 80); pi_df(f$mean, f$lower, f$upper) },
  "RW + drift"          = function(y, ...) { f <- rwf(log(y), h = H, drift = TRUE, level = 80); pi_df(f$mean, f$lower, f$upper) },
  "ETS"                 = function(y, ...) { f <- forecast(ets(log(y)), h = H, level = 80); pi_df(f$mean, f$lower, f$upper) },
  "ARIMA"               = function(y, ...) { f <- forecast(auto.arima(log(y)), h = H, level = 80); pi_df(f$mean, f$lower, f$upper) },
  "Theta"               = function(y, ...) { f <- thetaf(log(y), h = H, level = 80); pi_df(f$mean, f$lower, f$upper) },
  "STL + ETS (seasonal)"= function(y, ...) { f <- stlf(ts(log(y), frequency = 52), h = H, method = "ets", level = 80); pi_df(f$mean, f$lower, f$upper) },
  "Prophet"             = function(y, wk, ...) {
    m <- suppressMessages(prophet(data.frame(ds = wk, y = log(y)), yearly.seasonality = TRUE, weekly.seasonality = FALSE,
                                  daily.seasonality = FALSE, interval.width = 0.8))
    f <- predict(m, make_future_dataframe(m, periods = H, freq = "week", include_history = FALSE))
    pi_df(f$yhat, f$yhat_lower, f$yhat_upper) }
)

# Dynamic factor model: PCA on weekly log-changes of all 47 sectors -> factors; VAR on (software, F1..Fk)
favar_fc <- function(Ytr, k = 4, sims = 1000) {          # Ytr: matrix weeks x sectors (index levels), training only
  D <- 100 * diff(log(as.matrix(Ytr)))
  mu <- colMeans(D); sdv <- apply(D, 2, sd)
  pc <- prcomp(scale(D, mu, sdv))
  Fk <- pc$x[, 1:k, drop = FALSE]
  Z <- data.frame(sw = D[, TARGET], Fk)
  v <- VAR(Z, lag.max = 6, ic = "AIC", type = "const")
  pr <- predict(v, n.ahead = H)$fcst$sw[, "fcst"]
  # simulate cumulative paths from residual bootstrap for 80% bands
  res <- residuals(v); p <- v$p; B <- Bcoef(v); n <- nrow(Z)
  paths <- replicate(sims, {
    hist <- as.matrix(Z[(n - p + 1):n, ]); out <- numeric(H)
    for (h in 1:H) {
      xlag <- c(t(hist[nrow(hist):(nrow(hist) - p + 1), ]), 1)
      nxt <- as.numeric(B %*% xlag) + res[sample(nrow(res), 1), ]
      hist <- rbind(hist, nxt); out[h] <- nxt[1] }
    cumsum(out) })
  base <- log(tail(Ytr[[TARGET]], 1))
  list(fc = data.frame(point = exp(base + cumsum(pr) / 100),
                       lo80 = exp(base + apply(paths, 1, quantile, 0.1) / 100),
                       hi80 = exp(base + apply(paths, 1, quantile, 0.9) / 100)),
       pca = pc, var = v, D = D)
}

# Direct multi-horizon ML: target = log(y[t+h]) - log(y[t]); features at t
ml_features <- function(Ytr) {
  L <- log(as.matrix(Ytr)); D <- rbind(NA, 100 * diff(L))
  pc <- prcomp(scale(D[-1, ]))
  F <- rbind(NA, pc$x[, 1:3])
  s <- D[, TARGET]; a <- rowMeans(D)
  data.frame(s1 = s, s2 = dplyr::lag(s, 1), s4 = dplyr::lag(s, 3), s8 = dplyr::lag(s, 7),
             m4 = zoo::rollmeanr(s, 4, fill = NA), m13 = zoo::rollmeanr(s, 13, fill = NA),
             gap52 = 100 * (L[, TARGET] - dplyr::lag(L[, TARGET], 52)),
             agg1 = a, agg4 = zoo::rollmeanr(a, 4, fill = NA), F1 = F[, 1], F2 = F[, 2], F3 = F[, 3])
}
ml_fc <- function(Ytr, engine) {
  X <- ml_features(Ytr); ly <- log(Ytr[[TARGET]]); n <- nrow(X); pts <- numeric(H)
  for (h in 1:H) {
    yy <- c(100 * (ly[(1 + h):n] - ly[1:(n - h)]), rep(NA, h))
    ok <- complete.cases(X) & !is.na(yy)
    if (engine == "rf") {
      m <- randomForest(X[ok, ], yy[ok], ntree = 300, mtry = 4)
      pts[h] <- predict(m, X[n, , drop = FALSE])
    } else {
      dtr <- xgb.DMatrix(as.matrix(X[ok, ]), label = yy[ok])
      m <- xgb.train(params = list(objective = "reg:squarederror", eta = 0.05, max_depth = 3, subsample = 0.8,
                                   colsample_bytree = 0.8, nthread = 2), data = dtr, nrounds = 300, verbose = 0)
      pts[h] <- predict(m, xgb.DMatrix(as.matrix(X[n, , drop = FALSE])))
    }
  }
  data.frame(point = exp(tail(ly, 1) + pts / 100), lo80 = NA, hi80 = NA)
}

run_all <- function(idx_train) {     # idx_train: logical over panel rows
  Ytr <- panel[idx_train, sectors]; y <- Ytr[[TARGET]]; wk <- panel$week[idx_train]
  out <- lapply(fc_fun, function(f) f(y, wk = wk))
  fv <- favar_fc(Ytr)
  out[["FAVAR (dynamic factor)"]] <- fv$fc
  out[["Random Forest"]] <- ml_fc(Ytr, "rf")
  out[["XGBoost"]] <- ml_fc(Ytr, "xgb")
  out[["Classical ensemble"]] <- data.frame(point = (out$ETS$point + out$ARIMA$point + out$Theta$point) / 3,
                                            lo80 = (out$ETS$lo80 + out$ARIMA$lo80 + out$Theta$lo80) / 3,
                                            hi80 = (out$ETS$hi80 + out$ARIMA$hi80 + out$Theta$hi80) / 3)
  # ARIMAX: regression with ARIMA errors on macro covariates. Ex-ante: future covariates are not known at
  # the forecast origin, so they are held at their last observed value (a no-change forecast).
  X <- XREG[idx_train, , drop = FALSE]
  out[["ARIMAX (rates + Nasdaq)"]] <- tryCatch({
    f <- forecast(auto.arima(log(y), xreg = X), xreg = X[rep(nrow(X), H), , drop = FALSE], level = 80)
    pi_df(f$mean, f$lower, f$upper) }, error = function(e) out[["ARIMA"]])
  attr(out, "favar") <- fv
  out
}

#########################################
# 3. Hold-out test (Jul-Oct 2026)
#########################################
cat("\nFitting models on the training window...\n")
fits <- run_all(tr)
fv <- attr(fits, "favar")
ve <- summary(fv$pca)$importance[2, 1:6]
cat("FAVAR: PCA on", ncol(fv$D), "sector log-changes; variance share of PC1-6:", paste(round(100 * ve, 1), collapse = ", "),
    "%; VAR lag order (AIC):", fv$var$p, "\n")
cat("ARIMA order:", paste(arimaorder(auto.arima(log(y_all[tr]))), collapse = ","), "| ETS:", ets(log(y_all[tr]))$method, "\n")

actual <- y_all[te]; wk_te <- wk_all[te]
classical <- bind_rows(lapply(names(fits), function(m) data.frame(model = m, week = wk_te, fits[[m]])))

ai <- read.csv("ai_forecasts/ai_forecasts_test.csv"); ai$week <- as.Date(ai$week)
pretty_ai <- c(chronos_bolt_base = "Chronos-Bolt (TS foundation)", chronos_2 = "Chronos-2 (TS foundation)",
               chronos_2_cov = "Chronos-2 + covariates (TS foundation)",
               claude_opus_5_5_A = "Claude Opus 5.5 - numbers", claude_opus_5_5_B = "Claude Opus 5.5 - context",
               claude_sonnet_5_5_A = "Claude Sonnet 5.5 - numbers", claude_sonnet_5_5_B = "Claude Sonnet 5.5 - context",
               claude_haiku_5_5_A = "Claude Haiku 5.5 - numbers", claude_haiku_5_5_B = "Claude Haiku 5.5 - context",
               llama3_8b_A = "Llama 3 8B (local) - numbers", llama3_8b_B = "Llama 3 8B (local) - context",
               qwen3_5_4b_A = "Qwen 3.5 4B (local) - numbers", qwen3_5_4b_B = "Qwen 3.5 4B (local) - context")
ai$model <- ifelse(ai$model %in% names(pretty_ai), pretty_ai[ai$model], ai$model)
ai <- ai %>% filter(week %in% wk_te)
llm_names <- grep("Claude", unique(ai$model), value = TRUE)
ai_ens <- ai %>% filter(model %in% llm_names) %>% group_by(week) %>%
  summarise(point = mean(point), lo80 = mean(lo80), hi80 = mean(hi80), .groups = "drop") %>% mutate(model = "Claude LLM ensemble (6)")
hyb <- classical %>% filter(model == "Classical ensemble") %>% select(week, p1 = point, l1 = lo80, h1 = hi80) %>%
  inner_join(ai %>% filter(model == "Chronos-2 (TS foundation)") %>% select(week, p2 = point, l2 = lo80, h2 = hi80), by = "week") %>%
  transmute(week, model = "Hybrid: classical + Chronos-2", point = (p1 + p2) / 2, lo80 = (l1 + l2) / 2, hi80 = (h1 + h2) / 2)
allfc <- bind_rows(classical, ai, ai_ens, hyb) %>% left_join(data.frame(week = wk_te, actual = actual, h = 1:H), by = "week")

family <- function(m) case_when(grepl("Hybrid", m) ~ "Hybrid", grepl("Claude", m) ~ "Frontier LLM (Claude)", grepl("Llama|Qwen", m) ~ "Local open LLM",
                                grepl("Chronos", m) ~ "TS foundation model",
                                grepl("Random|XGB", m) ~ "Machine learning", grepl("FAVAR", m) ~ "Dynamic factor",
                                grepl("ARIMAX", m) ~ "Dynamic regression (macro)",
                                grepl("Naive|drift", m) ~ "Benchmark", TRUE ~ "Classical time series")
scale_mase <- mean(abs(diff(y_all[tr])))
metrics <- allfc %>% group_by(model) %>%
  summarise(RMSE = sqrt(mean((actual - point)^2)), MAE = mean(abs(actual - point)),
            MAPE = 100 * mean(abs(actual - point) / actual), MASE = MAE / scale_mase,
            Bias = mean(point - actual), Err_h17 = point[h == H] - actual[h == H],
            Coverage80 = ifelse(all(is.na(lo80)), NA, 100 * mean(actual >= lo80 & actual <= hi80)), .groups = "drop") %>%
  mutate(Family = family(model)) %>% arrange(RMSE)
naive_e <- with(filter(allfc, model == "Naive (random walk)"), actual - point)
# Diebold-Mariano on a single origin: the 17 errors are a multi-step path, so they are serially correlated.
# Use a HAC (Bartlett / Newey-West) variance with the automatic bandwidth floor(4 (n/100)^(2/9)) = 2 lags
# (h = 3 in dm.test), plus the Harvey-Leybourne-Newbold small-sample correction. With 17 correlated errors
# the test has little power, so these p-values are indicative only.
dm_h <- floor(4 * (H / 100)^(2 / 9)) + 1
metrics$DM_p_vs_naive <- sapply(metrics$model, function(m) {
  if (m == "Naive (random walk)") return(NA)
  e <- with(filter(allfc, model == m), actual - point)
  tryCatch(dm.test(e, naive_e, h = dm_h, power = 2, alternative = "less", varestimator = "bartlett")$p.value,
           error = function(e) NA) })
metrics$Skill_vs_naive <- 100 * (1 - metrics$RMSE / metrics$RMSE[metrics$model == "Naive (random walk)"])
cat("\n==== Hold-out accuracy, 17 weeks (2026-07-05 .. 2026-10-25), sorted by RMSE ====\n")
print(as.data.frame(metrics %>% mutate(across(where(is.numeric), ~ round(.x, 3)))), row.names = FALSE)

# Sanity check on LLM answers: how many forecast values are exact copies of numbers in the prompt?
train_vals <- round(y_all[tr], 2)
copy_chk <- ai %>% filter(grepl("Claude|Llama|Qwen", model)) %>% group_by(model) %>%
  summarise(copied_pct = 100 * mean(round(point, 2) %in% train_vals),
            avg_pi_width = mean(hi80 - lo80), .groups = "drop") %>% arrange(desc(copied_pct))
write.csv(copy_chk, "output/llm_copy_check.csv", row.names = FALSE)
cat("
LLM sanity check: % of forecast points that exactly equal a value in the prompt, and average 80% interval width
")
print(as.data.frame(copy_chk %>% mutate(across(where(is.numeric), ~ round(.x, 1)))), row.names = FALSE)

# Repeat-run check: each Claude configuration was run 2 more times with fresh agents and the same protocol.
# Run 1 stays the pre-registered forecast in the main table; runs 1-3 show how much the answer varies.
rep_raw <- read.csv("ai_forecasts/claude_repeats_test.csv") %>% mutate(week = as.Date(week),
  run = as.integer(sub(".*_r", "", model)), base = sub("_r[0-9]+$", "", model), model = unname(pretty_ai[base])) %>%
  select(model, run, week, point, lo80, hi80)
runs <- bind_rows(ai %>% filter(model %in% llm_names) %>% mutate(run = 1L) %>% select(model, run, week, point, lo80, hi80), rep_raw) %>%
  left_join(data.frame(week = wk_te, actual = actual), by = "week")
run_m <- runs %>% group_by(model, run) %>% summarise(RMSE = sqrt(mean((actual - point)^2)), Bias = mean(point - actual),
                                                     Coverage80 = 100 * mean(actual >= lo80 & actual <= hi80), .groups = "drop")
rep_tab <- run_m %>% group_by(model) %>%
  summarise(RMSE_run1 = RMSE[run == 1], RMSE_run2 = RMSE[run == 2], RMSE_run3 = RMSE[run == 3],
            RMSE_mean = mean(RMSE), RMSE_sd = sd(RMSE), Bias_mean = mean(Bias), Coverage_mean = mean(Coverage80), .groups = "drop") %>%
  left_join(runs %>% group_by(model, week) %>% summarise(p = mean(point), a = first(actual), .groups = "drop") %>%
              group_by(model) %>% summarise(RMSE_of_3run_avg = sqrt(mean((a - p)^2))), by = "model") %>% arrange(RMSE_mean)
write.csv(rep_tab, "output/claude_repeat_runs.csv", row.names = FALSE)
cat("\nClaude repeat-run check (3 independent runs per configuration, hold-out RMSE):\n")
print(as.data.frame(rep_tab %>% mutate(across(where(is.numeric), ~ round(.x, 2)))), row.names = FALSE)
naive_rmse <- metrics$RMSE[metrics$model == "Naive (random walk)"]
cat(sprintf("All 18 Claude runs: RMSE %.2f-%.2f (median %.2f); %d of 18 beat the naive RMSE of %.2f; mean 80%% coverage %.0f%%\n",
            min(run_m$RMSE), max(run_m$RMSE), median(run_m$RMSE), sum(run_m$RMSE < naive_rmse), naive_rmse, mean(run_m$Coverage80)))

#########################################
# 4. Rolling-origin backtest (21 origins, 2023-01 .. 2026-01, all targets before the test window)
#########################################
cat("\nRolling-origin backtest over", length(origins), "origins (horizon", H, "weeks)...\n")
bt_cache <- "output/backtest_cache.rds"   # set FP_REUSE_BT=1 to reuse a previous backtest run (it takes several minutes)
if (nzchar(Sys.getenv("FP_REUSE_BT")) && file.exists(bt_cache)) bt <- readRDS(bt_cache) else {
bt <- bind_rows(lapply(origins, function(o) {
  idx <- panel$week <= o
  f <- run_all(idx)
  tgt <- which(panel$week > o)[1:H]
  bind_rows(lapply(names(f), function(m) data.frame(model = m, origin = o, h = 1:H, week = panel$week[tgt],
                                                    point = f[[m]]$point, actual = y_all[tgt])))
}))
if (!nzchar(Sys.getenv("FP_QUICK"))) saveRDS(bt, bt_cache) }
chr_bt <- bind_rows(read.csv("ai_forecasts/chronos_backtest.csv"), read.csv("ai_forecasts/chronos2_cov_backtest.csv")) %>%
  mutate(origin = as.Date(origin), week = as.Date(week), model = unname(pretty_ai[model])) %>% select(model, origin, h, week, point, actual)
bt <- bind_rows(bt, chr_bt)
write.csv(bt, "output/backtest_forecasts.csv", row.names = FALSE)
bt_m <- bt %>% group_by(model) %>% summarise(RMSE = sqrt(mean((actual - point)^2)), MAE = mean(abs(actual - point)),
                                             MAPE = 100 * mean(abs(actual - point) / actual), .groups = "drop") %>%
  mutate(Family = family(model)) %>% arrange(RMSE)
orig_loss <- bt %>% group_by(model, origin) %>% summarise(mse = mean((actual - point)^2), .groups = "drop")
nv <- orig_loss %>% filter(model == "Naive (random walk)") %>% arrange(origin)
# Origins are 8 weeks apart but forecasts run 17 weeks, so neighbouring origins share target weeks and their
# loss differences are autocorrelated. Test the mean loss difference with a Newey-West (Bartlett) HAC variance,
# lag = ceiling(17/8) - 1 = 2, instead of a plain t-test.
hac_p_less <- function(d, L = ceiling(H / 8) - 1) {
  n <- length(d); u <- d - mean(d); v <- sum(u^2) / n
  for (l in seq_len(L)) v <- v + 2 * (1 - l / (L + 1)) * sum(u[(l + 1):n] * u[1:(n - l)]) / n
  pt(mean(d) / sqrt(v / n), df = n - 1) }
bt_m$DM_p_vs_naive <- sapply(bt_m$model, function(m) {
  if (m == "Naive (random walk)") return(NA)
  x <- orig_loss %>% filter(model == m) %>% arrange(origin)
  x <- inner_join(x, nv, by = "origin"); d <- x$mse.x - x$mse.y; tryCatch(hac_p_less(d), error = function(e) NA) })
cat("\n==== Rolling backtest accuracy (21 origins x 17 horizons = 357 forecasts per model) ====\n")
print(as.data.frame(bt_m %>% mutate(across(where(is.numeric), ~ round(.x, 3)))), row.names = FALSE)
bt_h <- bt %>% group_by(model, h) %>% summarise(RMSE = sqrt(mean((actual - point)^2)), .groups = "drop")

#########################################
# 5. Breadth check: simple models on all 47 sectors (hold-out)
#########################################
cat("\nAll-sector horse race (Naive, Drift, ETS, ARIMA, Theta) on the 17-week hold-out...\n")
race <- bind_rows(lapply(sectors, function(s) {
  y <- panel[[s]][tr]; a <- panel[[s]][te]
  r <- sapply(fc_fun[c("Naive (random walk)", "RW + drift", "ETS", "ARIMA", "Theta")], function(f) sqrt(mean((a - f(y)$point)^2)))
  data.frame(sector = s, model = names(r), RMSE = r, actual_change = 100 * (a[H] / y[length(y)] - 1))
}))
wins <- race %>% group_by(sector) %>% slice_min(RMSE, n = 1, with_ties = FALSE) %>% ungroup() %>% count(model, name = "wins") %>% arrange(desc(wins))
cat("Wins by model across", length(sectors), "sectors:\n"); print(as.data.frame(wins), row.names = FALSE)
race_rel <- race %>% group_by(sector) %>% mutate(rel = RMSE / RMSE[model == "Naive (random walk)"]) %>% ungroup()
cat("Median RMSE relative to naive:\n"); print(as.data.frame(race_rel %>% group_by(model) %>% summarise(median_rel = round(median(rel), 3))), row.names = FALSE)

#########################################
# 6. Forward forecast: refit on all data through 2026-10-25, 26 weeks ahead (to Apr 2027)
#########################################
H_fwd <- 26
fwd_one <- function(y) {
  f1 <- forecast(ets(log(y)), h = H_fwd, level = 80); f2 <- forecast(auto.arima(log(y)), h = H_fwd, level = 80)
  f3 <- thetaf(log(y), h = H_fwd, level = 80)
  data.frame(h = 1:H_fwd, ETS = exp(as.numeric(f1$mean)), ARIMA = exp(as.numeric(f2$mean)), Theta = exp(as.numeric(f3$mean)),
             point = exp(as.numeric(f1$mean + f2$mean + f3$mean) / 3), lo80 = exp(as.numeric(f1$lower + f2$lower + f3$lower) / 3),
             hi80 = exp(as.numeric(f1$upper + f2$upper + f3$upper) / 3))
}
fwd_wk <- max(wk_all) + 7 * (1:H_fwd)
fwd <- bind_rows(lapply(c(sectors, "All Sectors (SA)"), function(s) data.frame(sector = s, week = fwd_wk, fwd_one(panel[[s]]))))
write.csv(fwd, "output/forward_forecasts_all_sectors.csv", row.names = FALSE)
fs <- fwd %>% filter(sector == TARGET)
cat(sprintf("\nForward forecast, Software Development (classical ensemble): last actual %.1f (%s) -> %.1f by %s (80%% PI %.1f - %.1f)\n",
            tail(y_all, 1), format(max(wk_all)), tail(fs$point, 1), format(tail(fs$week, 1)), tail(fs$lo80, 1), tail(fs$hi80, 1)))

#########################################
# 7. Figures for the report
#########################################
mcol <- c("Naive (random walk)" = "grey55", "RW + drift" = "grey30", "ETS" = "#2f9e44", "ARIMA" = "#1f4e9c", "Theta" = "#74c0fc",
          "Prophet" = "#9c36b5", "FAVAR (dynamic factor)" = "#1098ad", "XGBoost" = "#f06595", "Random Forest" = "#94d82d",
          "Classical ensemble" = "#c92a2a", "Chronos-2 (TS foundation)" = "#e8590c", "Chronos-Bolt (TS foundation)" = "#fab005")
show_c <- c("Naive (random walk)", "ETS", "ARIMA", "Prophet", "FAVAR (dynamic factor)", "XGBoost", "Classical ensemble")
hist_d <- data.frame(week = wk_all, actual = y_all) %>% filter(week >= as.Date("2025-07-01"))
p5 <- ggplot() +
  geom_ribbon(data = filter(allfc, model == "Classical ensemble"), aes(week, ymin = lo80, ymax = hi80), fill = "#1f4e9c", alpha = 0.12) +
  geom_line(data = filter(allfc, model %in% show_c), aes(week, point, color = model), linewidth = 0.8) +
  geom_line(data = hist_d, aes(week, actual), linewidth = 1.2) + geom_vline(xintercept = train_end, linetype = "dashed") +
  scale_color_manual(values = mcol) +
  labs(title = "Momentum models (ARIMA, ETS) tracked the rebound; most others expected a plateau",
       subtitle = "Black = actual; band = 80% interval of the classical ensemble; dashed line = forecast origin (28 Jun 2026)",
       x = NULL, y = "Index", color = NULL, caption = SRC) + theme_fp + guides(color = guide_legend(nrow = 2))
savefig(p5, "Fig05_test_classical.png")

show_ai <- c("Chronos-2 (TS foundation)", "Chronos-Bolt (TS foundation)", "Claude Opus 5.5 - context", "Claude Opus 5.5 - numbers",
             "Claude Sonnet 5.5 - context", "Claude Haiku 5.5 - numbers", grep("Llama|Qwen", unique(ai$model), value = TRUE))
p6 <- ggplot() +
  geom_ribbon(data = filter(allfc, model == "Chronos-2 (TS foundation)"), aes(week, ymin = lo80, ymax = hi80), fill = "#ff7f0e", alpha = 0.12) +
  geom_line(data = filter(allfc, model %in% show_ai), aes(week, point, color = model), linewidth = 0.8) +
  geom_line(data = hist_d, aes(week, actual), linewidth = 1.2) + geom_vline(xintercept = train_end, linetype = "dashed") +
  labs(title = "AI forecasters: frontier LLMs behave like a careful random walk",
       subtitle = "Black = actual; band = Chronos-2 80% interval", x = NULL, y = "Index", color = NULL, caption = SRC) +
  theme_fp + guides(color = guide_legend(ncol = 2))
savefig(p6, "Fig06_test_ai.png", 9, 5.6)

fam_col <- c("Benchmark" = "grey55", "Classical time series" = "#1f4e9c", "Dynamic factor" = "#17becf", "Machine learning" = "#2ca02c",
             "TS foundation model" = "#ff7f0e", "Frontier LLM (Claude)" = "#9467bd", "Local open LLM" = "#e377c2", "Hybrid" = "#8c564b",
             "Dynamic regression (macro)" = "#bcbd22")
p7 <- ggplot(metrics, aes(reorder(model, -RMSE), RMSE, fill = Family)) + geom_col() + coord_flip() +
  geom_text(aes(label = sprintf("%.2f", RMSE)), hjust = -0.1, size = 3) + scale_fill_manual(values = fam_col) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Hold-out RMSE, 17 weeks (Jul-Oct 2026): lower is better", x = NULL, y = "RMSE (index points)", fill = NULL) +
  theme_fp + guides(fill = guide_legend(nrow = 3))
savefig(p7, "Fig07_test_rmse.png", 9, 7)

key_bt <- c("Naive (random walk)", "RW + drift", "ETS", "ARIMA", "Theta", "FAVAR (dynamic factor)", "XGBoost", "Chronos-2 (TS foundation)", "Classical ensemble")
p8 <- ggplot(filter(bt_h, model %in% key_bt), aes(h, RMSE, color = model)) + geom_line(linewidth = 0.8) + geom_point(size = 1) +
  scale_color_manual(values = mcol) +
  labs(title = "Rolling backtest: Chronos-2 degrades least as the horizon grows",
       subtitle = "RMSE by horizon across 21 forecast origins (Jan 2023 - Jan 2026)", x = "Horizon (weeks ahead)", y = "RMSE", color = NULL) +
  theme_fp + guides(color = guide_legend(nrow = 3))
savefig(p8, "Fig08_backtest_horizon.png")

p9 <- ggplot(race_rel, aes(model, rel)) + geom_hline(yintercept = 1, linetype = "dashed") +
  geom_boxplot(fill = "#1f4e9c", alpha = 0.25, outlier.size = 0.8) + scale_y_log10() +
  labs(title = "Across all 47 sectors, a random walk is hard to beat at a 17-week horizon",
       subtitle = "Hold-out RMSE relative to naive (log scale; < 1 beats naive)", x = NULL, y = "RMSE / naive RMSE") + theme_fp
savefig(p9, "Fig09_sector_race.png", 8, 4.5)

pc_d <- data.frame(week = panel$week[tr][-1], PC1 = fv$pca$x[, 1], PC2 = fv$pca$x[, 2]) %>% pivot_longer(-week)
p4 <- ggplot(pc_d, aes(week, value)) + geom_line(color = "#1f4e9c") + facet_wrap(~name, ncol = 1, scales = "free_y") +
  labs(title = "Dynamic factors extracted from 47 sectors", subtitle = sprintf("PC1 explains %.0f%% of weekly co-movement; PC2 %.0f%%", 100 * ve[1], 100 * ve[2]),
       x = NULL, y = "Factor score") + theme_fp
savefig(p4, "Fig04_factors.png", 9, 4.5)

fh <- data.frame(week = wk_all, actual = y_all) %>% filter(week >= as.Date("2024-01-01"))
c2f <- if (file.exists("ai_forecasts/chronos2_forward.csv")) read.csv("ai_forecasts/chronos2_forward.csv") %>% mutate(week = as.Date(week)) else NULL
if (!is.null(c2f)) cat(sprintf("Forward forecast, Software Development (Chronos-2, best backtest model): %.1f by %s (80%% PI %.1f - %.1f)
",
                               tail(c2f$point, 1), format(tail(c2f$week, 1)), tail(c2f$lo80, 1), tail(c2f$hi80, 1)))
fw_lines <- bind_rows(data.frame(week = fs$week, point = fs$point, model = "Classical ensemble (ETS+ARIMA+Theta)"),
                      if (!is.null(c2f)) data.frame(week = c2f$week, point = c2f$point, model = "Chronos-2 (best in backtest)"))
p10 <- ggplot() + geom_ribbon(data = fs, aes(week, ymin = lo80, ymax = hi80), fill = "#1f4e9c", alpha = 0.15) +
  { if (!is.null(c2f)) geom_ribbon(data = c2f, aes(week, ymin = lo80, ymax = hi80), fill = "#e8590c", alpha = 0.15) } +
  geom_line(data = fh, aes(week, actual), linewidth = 1) +
  geom_line(data = fw_lines, aes(week, point, color = model), linewidth = 1, linetype = "dashed") +
  scale_color_manual(values = c("Classical ensemble (ETS+ARIMA+Theta)" = "#1f4e9c", "Chronos-2 (best in backtest)" = "#e8590c")) +
  geom_hline(yintercept = 100, color = "grey40", linewidth = 0.3) +
  labs(title = sprintf("Outlook: two very different methods both point to ~%.0f by April 2027", tail(fs$point, 1)),
       subtitle = sprintf("Refit through %s; 26-week forecasts with 80%% intervals. Still ~10%% below the Feb-2020 baseline.", format(max(wk_all))),
       x = NULL, y = "Index (1 Feb 2020 = 100)", color = NULL, caption = SRC) + theme_fp
savefig(p10, "Fig10_forward.png")

#########################################
# 8. Save tables & dashboard data
#########################################
write.csv(allfc, "output/test_forecasts_all_models.csv", row.names = FALSE)
write.csv(metrics, "output/test_metrics.csv", row.names = FALSE)
write.csv(bt_m, "output/backtest_metrics.csv", row.names = FALSE)
write.csv(race, "output/sector_race.csv", row.names = FALSE)
write_xlsx(list(test_metrics = metrics, backtest_metrics = bt_m, claude_repeat_runs = rep_tab, test_forecasts = allfc, backtest_by_h = bt_h,
                sector_changes = sec_tab, sector_race = race, forward = fwd), "output/FinalProject_results.xlsx")

dash <- list(
  generated = format(Sys.time(), "%Y-%m-%d %H:%M"), train_end = format(train_end), target = TARGET, techs = techs,
  weeks = format(panel$week), series = lapply(panel[c(sectors, "All Sectors (SA)")], function(v) round(v, 2)),
  test = allfc %>% mutate(week = format(week), across(c(point, lo80, hi80), ~ round(.x, 2))) %>% select(model, week, point, lo80, hi80),
  metrics = metrics %>% mutate(across(where(is.numeric), ~ round(.x, 3))),
  backtest = bt_m %>% mutate(across(where(is.numeric), ~ round(.x, 3))),
  backtest_h = bt_h %>% mutate(RMSE = round(RMSE, 3)),
  forward = fwd %>% mutate(week = format(week), across(c(ETS, ARIMA, Theta, point, lo80, hi80), ~ round(.x, 2))),
  forward_chronos2 = if (is.null(c2f)) list() else c2f %>% mutate(week = format(week), across(c(point, lo80, hi80), ~ round(.x, 2))),
  sectors = sec_tab %>% mutate(across(where(is.numeric), ~ round(.x, 2))),
  race = race_rel %>% mutate(across(where(is.numeric), ~ round(.x, 3))),
  claude_repeats = rep_tab %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
write_json(dash, "output/dashboard_data.json", dataframe = "rows", auto_unbox = TRUE, na = "null", digits = NA)
cat("\nAll outputs written to output/ (tables, figs/, dashboard_data.json, FinalProject_results.xlsx)\n")
sink()
