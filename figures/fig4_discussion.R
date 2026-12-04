# Fig. 4 | Discussion.
# Run from this folder with R >= 4.3: Rscript fig4_discussion.R
# Packages: ggplot2 >= 3.4, patchwork >= 1.2, dplyr, tidyr, jsonlite, RColorBrewer.
# Panels: a, dumbbell; b, pyramid; c, forest plot with numbered markers; d, table heatmap; e, rounded coordinates;
# f, lollipop with coloured and sized ends.
# Inputs:
#   ../data/results/unseen_counties.csv                  registered measures, unseen counties (f)
#   ../data/results/roca_label_sources.csv             ROCA same-state minus label-free, paired (a)
#   ../data/results/denied_marks.csv                 denied references by class (b)
#   ../data/results/denied_mark_cases.csv denied cases with overrun distance (b)
#   ../data/results/crossing_tolerance_paired.csv           ours minus ROCA by crossing tolerance (c)
#   ../data/results/czech_roads.csv, czech_roads_by_road.csv  Czech test file, both runs (d)
#   ../data/results/rounding.csv                   rounded development layers (e)
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr); library(jsonlite)
  library(RColorBrewer)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
DATA <- "../data/results/"

## ---------- style (as Figs. 1-3) ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"; sky <- "#3AB1F6"
navy_l <- "#9AAAD0"; rose_l <- "#EDA9B8"; navy_t <- "#E2E7F2"; navy_d <- "#24345E"
fam <- "Helvetica"
th <- theme_classic(base_size = 7, base_family = fam) +
  theme(axis.text = element_text(colour = "black", size = 6), axis.title = element_text(colour = "black", size = 6.5),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        strip.background = element_blank(), strip.text = element_text(size = 6.5, colour = "black"),
        plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
fs <- 5.6 / .pt
stl <- c(IA = "Iowa", KY = "Kentucky", PA = "Pennsylvania")
minus <- function(x) gsub("-", "−", x, fixed = TRUE)
rem <- read.csv(paste0(DATA, "unseen_counties.csv"), na.strings = c("", "NA"))
reg <- filter(rem, row_type == "registered primary paired difference", footprint == "full")

## ---------- a: advanced dumbbell -- what same-state labels add to ROCA ----------
lf <- read.csv(paste0(DATA, "roca_label_sources.csv"), na.strings = c("", "NA")) %>%
  filter(cohort == "unseen", footprint == "full", row_type == "paired difference", population == "safety R<=600",
         method == "ROCA", metric %in% c("credit_c1v", "covered_half")) %>%
  transmute(state, comparator, measure = ifelse(metric == "credit_c1v", "Credit", "Half covered"),
            d = 100 * value, lo = 100 * ci_low, hi = 100 * ci_high, sig = lo > 0 | hi < 0) %>%
  mutate(row = paste0(stl[state], ", ", ifelse(comparator == "ROCA-CZ", "Czech labels", "other states' labels")),
         row = factor(row, levels = rev(unique(row[order(match(state, names(stl)), comparator)]))),
         lab = minus(sub("^-0\\.0$", "0.0", sprintf("%.1f", d))))
stopifnot(nrow(lf) == 12, abs(lf$d[lf$state == "PA" & lf$comparator == "ROCA-CZ" & lf$measure == "Half covered"] - 16.73) < 0.01,
          abs(lf$d[lf$state == "IA" & lf$comparator == "ROCA-xstate" & lf$measure == "Credit"] - 2.26) < 0.01)
lf <- lf %>% group_by(row) %>% mutate(close = abs(diff(range(d))) < 1.6,
  lx = ifelse(close, d + ifelse(d == min(d), -1.25, 1.25), d)) %>% ungroup()
dcol <- c(Credit = navy, `Half covered` = rose)
pA <- ggplot(lf, aes(d, row)) +
  geom_line(aes(group = row), colour = "grey80", linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
  geom_point(data = filter(lf, !sig), aes(colour = measure), shape = 21, fill = "white", size = 4.6, stroke = 0.5) +
  geom_point(data = filter(lf, sig), aes(colour = measure, fill = measure), shape = 21, size = 4.6, stroke = 0.4) +
  geom_text(data = filter(lf, sig & !close), aes(lx, row, label = lab), family = fam, size = 4.6 / .pt, colour = "white") +
  geom_text(data = filter(lf, !(sig & !close)), aes(lx, row, label = lab), family = fam, size = 4.6 / .pt, colour = "black") +
  scale_colour_manual(values = dcol) + scale_fill_manual(values = dcol) +
  annotate("point", x = c(5.4, 5.4, 13.3, 13.3), y = c(1.32, 0.82, 1.32, 0.82), shape = 21, size = 2.6, stroke = 0.4,
           colour = c(navy, rose, grey, grey), fill = c(navy, rose, grey, "white")) +
  annotate("text", x = c(6.2, 6.2, 14.1, 14.1), y = c(1.32, 0.82, 1.32, 0.82),
           label = c("credit", "half covered", "CI excludes 0", "CI includes 0"), family = fam, size = fs, hjust = 0) +
  scale_x_continuous(limits = c(-7, 19), breaks = seq(-5, 15, 5), labels = minus(seq(-5, 15, 5))) +
  coord_cartesian(clip = "off") +
  labs(x = "ROCA same-state labels minus label-free (points)", y = NULL, tag = "a") + th +
  theme(axis.text.y = element_text(face = "bold", size = 6))

## ---------- b: population pyramid -- where denied marks end at reverse curves ----------
vb <- read.csv(paste0(DATA, "denied_marks.csv")) %>% filter(cohort == "unseen", state %in% c("KY", "PA"), method %in% c("default", "ROCA"))
cnt <- vb %>% group_by(state, method) %>% summarise(refs = sum(references), late = sum(references[veto_class == "late_boundary"]),
                                                    .groups = "drop") %>% mutate(share = late / refs)
stopifnot(abs(cnt$share[cnt$state == "KY" & cnt$method == "default"] - 0.70) < 0.01,
          abs(cnt$share[cnt$state == "PA" & cnt$method == "default"] - 0.72) < 0.01)
cases <- read.csv(paste0(DATA, "denied_mark_cases.csv")) %>% transmute(state, method, cls = veto_class, oc = overrun_chords)
stopifnot(nrow(cases) == sum(vb$cases))
bins <- c(1, 1.5, 2, 3, 5, Inf); blab <- c("1–1.5", "1.5–2", "2–3", "3–5", "≥ 5")
pyr <- cases %>% mutate(bin = cut(oc, bins, labels = blab, right = FALSE), bin = factor(bin, levels = blab),
                        side = ifelse(method == "default", "Ours", "ROCA"), grp = paste(side, cls)) %>%
  count(state, side, cls, grp, bin) %>% mutate(v = ifelse(side == "Ours", -n, n), st = stl[state])
stopifnot(all(!is.na(pyr$bin)))
tot <- pyr %>% group_by(st, side, bin) %>% summarise(v = sum(v), .groups = "drop")
pfill <- c(`Ours late_boundary` = navy, `Ours one_mark_for_both` = navy_l, `ROCA late_boundary` = rose, `ROCA one_mark_for_both` = rose_l)
side_lab <- cnt %>% mutate(st = stl[state], side = ifelse(method == "default", "Ours", "ROCA"),
  txt = sprintf("%s\n%s curves\n%d %% late", side, trimws(format(round(refs, -1), big.mark = ",")), round(100 * share)),
  x = ifelse(side == "Ours", -780, 780))
pB <- ggplot(pyr, aes(bin, v)) +
  geom_col(aes(fill = grp), width = 0.8) +
  geom_path(data = tot, aes(bin, v, group = side), colour = "grey50", linewidth = 0.35) +
  geom_point(data = tot, aes(bin, v), colour = "grey30", size = 0.9) +
  geom_hline(yintercept = 0, linetype = 2, colour = "white", linewidth = 0.4) +
  geom_text(data = side_lab, aes(x = 6.55, y = x, label = txt), family = fam, size = fs, lineheight = 0.9,
            hjust = 0.5, vjust = 1, fontface = "bold") +
  scale_fill_manual(values = pfill) +
  facet_wrap(~st, nrow = 1) +
  scale_y_continuous(limits = c(-1500, 1500), breaks = c(-1200, -600, 0, 600, 1200), labels = c(1200, 600, 0, 600, 1200),
                     expand = c(0, 0)) +
  scale_x_discrete(expand = expansion(add = c(0.6, 1.75))) +
  coord_flip() +
  labs(x = "Overrun past the reversal (chords)", y = "Denied cases", tag = "b") + th +
  theme(panel.spacing.x = unit(3, "mm"), strip.text = element_text(face = "bold"))
key_b <- ggplot() + xlim(0, 10) + ylim(0, 1) +
  annotate("tile", x = c(0.3, 0.75, 4.6, 5.05), y = 0.5, width = 0.4, height = 0.6, fill = c(navy, rose, navy_l, rose_l)) +
  annotate("text", x = c(1.1, 5.4), y = 0.5, label = c("one mark ends late", "one mark spans both halves"),
           family = fam, size = fs, hjust = 0) + theme_void() + theme(plot.margin = margin(0, 2, 0, 14, "mm"))

## ---------- c: forest plot -- ours minus ROCA as the crossing tolerance grows ----------
tp <- read.csv(paste0(DATA, "crossing_tolerance_paired.csv"), na.strings = c("", "NA")) %>%
  filter(cohort == "unseen", population == "safety R<=600", state %in% c("KY", "PA"), ours_method == "default",
         ours_tier == "combined", comparator_method == "ROCA", tolerance %in% c("1h", "1.5h", "2h", "3h", "sign_only"),
         metric %in% c("credit_rate", "credit_and_covered_rate")) %>%
  transmute(state, tol = factor(tolerance, levels = c("1h", "1.5h", "2h", "3h", "sign_only")), metric,
            d = 100 * difference, lo = 100 * ci_low, hi = 100 * ci_high)
stopifnot(nrow(tp) == 20, abs(tp$d[tp$state == "KY" & tp$tol == "3h" & tp$metric == "credit_rate"] + 0.03) < 0.005,
          abs(tp$d[tp$state == "PA" & tp$tol == "1h" & tp$metric == "credit_rate"] + 4.55) < 0.01)
fp <- tp %>% filter(metric == "credit_rate") %>%
  left_join(tp %>% filter(metric == "credit_and_covered_rate") %>% select(state, tol, cc = d), by = c("state", "tol")) %>%
  arrange(desc(state), desc(tol)) %>% mutate(id = row_number(),
    tl = c(`1h` = "1", `1.5h` = "1.5", `2h` = "2", `3h` = "3", sign_only = "–")[as.character(tol)],
    ci = minus(sprintf("%.2f (%.2f to %.2f)", d, lo, hi)), cct = sprintf("+%.1f", cc))
tolcol <- setNames(c(rose, gold, "#00A087", navy, grey), c("1", "1.5", "2", "3", "\u2013"))
ymax <- max(fp$id)
pC <- ggplot(fp, aes(y = id)) +
  geom_rect(data = filter(fp, id %% 2 == 0), aes(ymin = id - 0.5, ymax = id + 0.5), xmin = -19.5, xmax = 4.6, fill = navy_t,
            inherit.aes = FALSE) +
  annotate("segment", x = 0, xend = 0, y = 0.5, yend = ymax + 0.5, linetype = 2, linewidth = 0.3) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.25, linewidth = 0.35) +
  geom_point(aes(x = d), shape = 15, size = 1.6, colour = navy) +
  geom_point(aes(x = -17.3, colour = tl, fill = tl), shape = 21, size = 3.4) +
  geom_text(aes(x = -17.3, label = tl), family = fam, size = 5 / .pt, colour = "white", fontface = "bold") +
  geom_text(aes(x = -11.6, label = ci), family = fam, size = fs) +
  geom_text(aes(x = 3.6, label = cct), family = fam, size = fs, fontface = "bold", colour = navy) +
  annotate("text", x = c(-17.3, -11.6, 3.6), y = ymax + 1.05, label = c("Tolerance", "Credit, ours − ROCA (95 % CI)", "Credited and\nhalf covered"),
           family = fam, size = fs, fontface = "bold", lineheight = 0.9, vjust = 0.3) +
  annotate("segment", x = -19.6, xend = -19.6, y = c(5.6, 0.6), yend = c(10.4, 5.4), linewidth = 0.5) +
  annotate("text", x = -20.3, y = c(8, 3), label = c("KY", "PA"), angle = 90, family = fam, size = 6 / .pt, fontface = "bold") +
  scale_colour_manual(values = tolcol) + scale_fill_manual(values = tolcol) +
  scale_x_continuous(limits = c(-20.8, 4.6), breaks = c(-6, -4, -2, 0, 2), labels = minus(c(-6, -4, -2, 0, 2)), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.5, ymax + 1.6), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = NULL, tag = "c") + th +
  theme(axis.line.y = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.x = element_blank()) +
  annotate("segment", x = -6.5, xend = 2.5, y = 0.5, yend = 0.5, linewidth = 0.3)

## ---------- d: table heatmap -- the authors' Czech test file, both runs ----------
cz <- read.csv(paste0(DATA, "czech_roads.csv"), na.strings = c("", "NA")) %>% filter(split == "test", status_scope == "all",
  (method %in% c("default", "repaired") & tier == "combined") | !(method %in% c("default", "repaired")))
road <- read.csv(paste0(DATA, "czech_roads_by_road.csv"), na.strings = c("", "NA")) %>% filter(split == "test")
proc <- road %>% filter(grepl("^processed", route_status)) %>% group_by(method) %>% summarise(n = n_distinct(road))
info <- tibble::tribble(~method, ~Method, ~Labels,
  "default", "Ours, frozen run", "none", "repaired", "Ours, repaired", "none", "AiTsai", "Ai–Tsai", "none",
  "Bejleri", "Bejleri", "speed class", "curvefinder", "CurveFinder", "none", "ROCA-CZ", "ROCA-CZ", "Czech",
  "ROCA-IA", "ROCA-IA", "Iowa", "ROCA-KY", "ROCA-KY", "Kentucky", "ROCA-PA", "ROCA-PA", "Pennsylvania") %>%
  mutate(id = factor(Method, levels = rev(Method)))
czech_table <- cz %>% inner_join(info, by = "method") %>%
  mutate(Roads = ifelse(method %in% proc$method, proc$n[match(method, proc$method)], 20))
stopifnot(nrow(czech_table) == 9, czech_table$Roads[czech_table$method == "default"] == 1, abs(czech_table$mark_precision[czech_table$method == "repaired"] - 0.782) < 0.0006)
hcols <- c(touch_same_rate = "Curves\ntouched", covered_half_rate = "Half\ncovered", mark_precision = "On expert\ncurves",
           vertex_agreement = "Vertex\nagreement", credit_1h_rate = "Credit,\n1 chord")
binlev <- c("\u2265 95", "90\u201395", "85\u201390", "80\u201385", "75\u201380", "70\u201375", "60\u201370", "< 60")
bincol <- setNames(c(navy_d, navy, "#7F92BF", "#C9D2E8", "#F8E1E7", "#EDA9B8", rose, "#A3263F"), binlev)
x0 <- 3.45  # first heat column
H4 <- czech_table %>% select(id, all_of(names(hcols))) %>% pivot_longer(-id) %>%
  mutate(v = 100 * value, x = x0 + match(name, names(hcols)) - 1, y = as.numeric(id),
         b = cut(v, c(-Inf, 60, 70, 75, 80, 85, 90, 95, Inf), labels = rev(binlev), right = FALSE), b = factor(b, levels = binlev))
L4 <- czech_table %>% transmute(y = as.numeric(id), Method, Roads)
hdr <- data.frame(x = c(0, 2.35, x0 + 0:4), lab = c("Method", "Roads\nprocessed", unname(hcols)), hj = c(0, 0.5, rep(0.5, 5)))
pD <- ggplot(H4, aes(x, y)) +
  geom_tile(aes(fill = b), colour = "black", linewidth = 0.25, width = 1, height = 1) +
  geom_text(aes(label = sprintf("%.1f", v), colour = I(ifelse(as.integer(b) %in% c(1, 2, 7, 8), "white", "black"))),
            family = fam, size = fs) +
  geom_text(data = L4, aes(0, y, label = Method), family = fam, size = fs, hjust = 0) +
  geom_text(data = L4, aes(2.35, y, label = Roads), family = fam, size = fs) +
  geom_text(data = hdr, aes(x, 9.62, label = lab, hjust = hj), family = fam, size = 5.1 / .pt, fontface = "bold", vjust = 0,
            lineheight = 0.9) +
  annotate("segment", x = -0.05, xend = 2.85, y = c(9.5, 7.5, 4.5, 0.5), yend = c(9.5, 7.5, 4.5, 0.5), linewidth = 0.35) +
  scale_fill_manual(values = bincol, drop = FALSE, name = "%") +
  scale_x_continuous(limits = c(-0.05, x0 + 4.5), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.5, 10.45), expand = c(0, 0)) +
  coord_cartesian(clip = "off") + labs(x = NULL, y = NULL, tag = "d") + th +
  theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text = element_blank(), legend.position = "bottom",
        legend.title = element_text(size = 6, face = "bold"), legend.text = element_text(size = 5.4),
        legend.key.size = unit(2.4, "mm"), legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(1, "mm")) +
  guides(fill = guide_legend(nrow = 1, title.position = "left", label.position = "bottom", keywidth = unit(4.4, "mm")))

## ---------- e: marks kept when coordinates are rounded ----------
rd <- read.csv(paste0(DATA, "rounding.csv"), na.strings = c("", "NA")) %>%
  filter(kind %in% c("simulated", "county"), version %in% c("1mm", "1cm", "0.1m")) %>%
  mutate(lvl = factor(version, levels = c("1mm", "1cm", "0.1m"), labels = c("1 mm", "1 cm", "0.1 m")),
         k = factor(ifelse(kind == "simulated", "Simulated (24 layers)", "Field (3 counties)"),
                    levels = c("Simulated (24 layers)", "Field (3 counties)")),
         pooled = grepl("pooled", fixture), v = 100 * matched_share,
         kind = factor(kind, levels = c("simulated", "county")))
stopifnot(all(abs(filter(rd, pooled, kind == "simulated") %>% arrange(lvl) %>% pull(v) - c(99.5, 94.7, 62.6)) < 0.051),
          all(abs(filter(rd, pooled, kind == "county") %>% arrange(lvl) %>% pull(v) - c(98.2, 97.4, 22.9)) < 0.051))
lay <- filter(rd, !pooled) %>% mutate(x = as.numeric(lvl))
iqr <- lay %>% filter(kind == "simulated") %>% group_by(x) %>% summarise(q1 = quantile(v, 0.25), q3 = quantile(v, 0.75), .groups = "drop")
pool <- filter(rd, pooled) %>% mutate(x = as.numeric(lvl))
kc <- c(simulated = navy, county = rose)
labE <- pool %>% arrange(kind, x) %>%  # value labels clear of lines and dots
  mutate(lx = c(1, 2, 2.8, 1, 2, 3.2), ly = v + c(5.5, -6.5, 0, -6.5, 5.5, 0), hj = c(0.5, 0.5, 1, 0.5, 0.5, 0))
pE <- ggplot() +
  geom_ribbon(data = iqr, aes(x, ymin = q1, ymax = q3), fill = navy_t, alpha = 0.9) +
  geom_point(data = lay, aes(x + ifelse(kind == "simulated", -0.13, 0.13), v, colour = kind), size = 0.7, alpha = 0.45,
             position = position_jitter(width = 0.03, height = 0, seed = 11)) +
  geom_line(data = pool, aes(x, v, colour = kind), linewidth = 0.7) +
  geom_point(data = pool, aes(x, v, colour = kind), shape = 21, fill = "white", size = 1.9, stroke = 0.7) +
  geom_text(data = labE, aes(lx, ly, label = sprintf("%.1f", v), colour = kind, hjust = hj), family = fam, size = fs) +
  scale_colour_manual(values = kc) +
  annotate("segment", x = 0.75, xend = 0.95, y = c(30, 22), yend = c(30, 22), colour = c(navy, rose), linewidth = 0.7) +
  annotate("point", x = 0.85, y = c(30, 22), shape = 21, fill = "white", colour = c(navy, rose), size = 1.6, stroke = 0.6) +
  annotate("tile", x = 0.85, y = 14, width = 0.2, height = 5, fill = navy_t) +
  annotate("point", x = c(0.81, 0.89), y = 6, colour = c(navy, rose), size = 0.7, alpha = 0.6) +
  annotate("text", x = 1.02, y = c(30, 22, 14, 6), label = c("simulated, pooled (24 layers)", "field, pooled (3 counties)",
                                                            "simulated, middle half of layers", "single layers"),
           family = fam, size = fs, hjust = 0) +
  scale_x_continuous(breaks = 1:3, labels = levels(rd$lvl), expand = expansion(add = c(0.42, 0.42))) +
  scale_y_continuous(limits = c(0, 108), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Coordinates rounded to", y = "Marks kept (%)", tag = "e") + th

## ---------- f: lollipop -- preset settings along the credit-precision trade-off ----------
pick <- function(mt, ru, po = NULL) { x <- filter(rem, footprint == "full", is.na(comparator), is.na(lambda_bin), metric == mt, rule == ru)
  if (!is.null(po)) x <- filter(x, population == po); x }
cr <- pick("detection", "c1_visible", "safety R<=600"); pr <- pick("survey_touch_precision", "c1_visible"); fm <- pick("false_marks_per_mile", "c1_visible")
F <- bind_rows(
  data.frame(p = "strict", method = "strict", tier = "combined"), data.frame(p = "confirmed tier", method = "default", tier = "curve"),
  data.frame(p = "both tiers", method = "default", tier = "combined"), data.frame(p = "screening", method = "screening", tier = "combined")) %>%
  inner_join(cr %>% select(state, method, tier, credit = value), by = c("method", "tier")) %>%
  left_join(pr %>% select(state, method, tier, prec = value), by = c("state", "method", "tier")) %>%
  left_join(fm %>% select(state, method, tier, fmm = value), by = c("state", "method", "tier")) %>%
  mutate(st = factor(stl[state], levels = stl), credit = 100 * credit, prec = 100 * prec,
         p = factor(p, levels = rev(c("strict", "confirmed tier", "both tiers", "screening"))))
stopifnot(nrow(F) == 12, abs(F$credit[F$state == "KY" & F$p == "screening"] - 92.3) < 0.051,
          abs(F$prec[F$state == "IA" & F$p == "strict"] - 91.0) < 0.051)
pF <- ggplot(F, aes(credit, p)) +
  geom_segment(aes(x = 0, xend = credit, yend = p), linewidth = 0.45, colour = grey) +
  geom_vline(xintercept = 0, colour = "grey80") +
  geom_point(aes(colour = prec, size = fmm)) +
  geom_text(aes(x = credit + 5.5, label = sprintf("%.1f", credit)), family = fam, size = fs, hjust = 0) +
  scale_colour_gradientn(colours = colorRampPalette(c(gold, "#B8C2DB", navy, navy_d))(100), name = "Precision (%)",
                         breaks = c(80, 85, 90)) +
  scale_size_area(max_size = 4.2, breaks = c(0.05, 0.2, 0.5), name = "False marks per mile") +
  facet_grid(st ~ ., switch = "y") +
  scale_x_continuous(limits = c(0, 116), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  guides(colour = guide_colourbar(order = 1, barwidth = unit(14, "mm"), barheight = unit(2.2, "mm"), title.position = "top"),
         size = guide_legend(order = 2, title.position = "top", nrow = 1)) +
  labs(x = "Credit (%)", y = NULL, tag = "f") + th +
  theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 0, face = "bold"), axis.ticks.y = element_blank(),
        axis.line.y = element_blank(), legend.position = "bottom", legend.box = "horizontal", legend.margin = margin(0, 0, 0, 0),
        legend.box.spacing = unit(1, "mm"),
        legend.title = element_text(size = 5.6), legend.text = element_text(size = 5.6), legend.key.size = unit(3, "mm"),
        panel.spacing.y = unit(1.2, "mm"))

## ---------- assemble (180 mm wide) ----------
row1 <- wrap_plots(pA, wrap_plots(pB, key_b, ncol = 1, heights = c(1, 0.08)), nrow = 1, widths = c(0.95, 1.05))
row2 <- wrap_plots(wrap_elements(full = pC), wrap_elements(full = pD), nrow = 1, widths = c(1, 1))
row3 <- wrap_plots(wrap_elements(full = pE), wrap_elements(full = pF), nrow = 1, widths = c(1, 1))
fig <- wrap_plots(row1, row2, row3, ncol = 1, heights = c(58, 58, 58))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "fig4_discussion.pdf", 180, 180)
ggsave("fig4_discussion.png", fig, width = 180, height = 180, units = "mm", dpi = 300, bg = "white")
cat("done\n")
