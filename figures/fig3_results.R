# Fig. 3 | Results.
# Run from this folder with R >= 4.3: Rscript fig3_results.R
# Packages: ggplot2 >= 3.4, patchwork >= 1.2, dplyr, tidyr.
# Inputs:
#   ../data/results/simulated_roads.csv     simulated confirmatory panels (Table 1a)
#   ../data/results/unseen_counties.csv        registered measures and strict precision, unseen counties (Tables 1b, 2)
#   ../data/results/paired_counts.csv           credited and covered, unseen counties
#   ../data/results/paired_counts_by_county.csv    county-by-county paired counts, unseen counties
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
DATA <- "../data/results/"

## ---------- style (as Figs. 1 and 2) ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"; green <- "#00A087"
navy_t <- "#E2E7F2"
fam <- "Helvetica"
th <- theme_classic(base_size = 7, base_family = fam) +
  theme(axis.text = element_text(colour = "black", size = 6), axis.title = element_text(colour = "black", size = 6.5),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        strip.background = element_blank(), strip.text = element_text(size = 6.5, colour = "black"),
        plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
thv <- theme_void(base_size = 7, base_family = fam) +
  theme(plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
fs <- 5.6 / .pt

# one encoding for every panel
lev <- c("Ours", "Ours, confirmed tier", "Ai–Tsai", "ROCA", "ROCA-CZ", "ROCA-xstate", "Bejleri", "CurveFinder")
mcol <- setNames(c(navy, navy, gold, rose, rose, rose, green, grey), lev)
mshp <- setNames(c(21, 21, 22, 21, 23, 24, 25, 21), lev)
mfil <- setNames(c(navy, "white", gold, rose, rose, rose, green, grey), lev)
key_of <- c(default = "Ours", AiTsai = "Ai–Tsai", ROCA = "ROCA", `ROCA-CZ` = "ROCA-CZ", `ROCA-xstate` = "ROCA-xstate",
            Bejleri = "Bejleri", curvefinder = "CurveFinder")
bench <- names(key_of)[-1]
stl <- c(IA = "Iowa", KY = "Kentucky", PA = "Pennsylvania")
pts <- function(size = 1.7) list(geom_point(aes(shape = m, fill = m, colour = m), size = size, stroke = 0.45),
  scale_shape_manual(values = mshp), scale_fill_manual(values = mfil), scale_colour_manual(values = mcol))

## ---------- a: simulated roads, curves found by vertex spacing ----------
syn <- read.csv(paste0(DATA, "simulated_roads.csv")) %>%
  filter(panel %in% c("gentle", "sharp"),
         method %in% c("ours_default", "AiTsai", "ROCA", "Bejleri", "curvefinder")) %>%
  filter(!(method != "ours_default" & tier == "curve")) %>%
  mutate(m = case_when(method == "ours_default" & tier == "combined" ~ "Ours", method == "ours_default" ~ "Ours, confirmed tier",
                       TRUE ~ unname(key_of[method])),
         m = factor(m, levels = lev),
         sp = factor(scenario, levels = c("uniform5", "uniform10", "uniform20", "uniform30", "clustered"),
                     labels = c("16 ft", "33 ft", "66 ft", "98 ft", "clustered")),
         pn = factor(ifelse(grepl("gentle", panel), "gentle curves", "sharp curves"), levels = c("gentle curves", "sharp curves")))
stopifnot(nrow(syn) == 2 * 5 * 6)
stopifnot(all(arrange(filter(syn, m == "Ours", pn == "gentle curves"), sp)$detected_n == c(275, 278, 247, 264, 272)),
          all(arrange(filter(syn, m == "Ours, confirmed tier", pn == "sharp curves"), sp)$detected_n == c(299, 309, 296, 305, 232)))
pA <- ggplot(syn, aes(sp, detected_n, group = m)) +
  geom_hline(yintercept = 160, linetype = 2, linewidth = 0.25, colour = "grey70") +
  geom_line(aes(colour = m, linetype = m == "Ours, confirmed tier"), linewidth = 0.45) +
  scale_linetype_manual(values = c(`FALSE` = 1, `TRUE` = 2)) +
  pts(1.5) + scale_colour_manual(values = mcol) +
  geom_text(data = data.frame(pn = factor(c("gentle curves", "sharp curves"), levels = levels(syn$pn)), y = c(128, 45)),
            aes(x = 0.6, y = y, label = pn), inherit.aes = FALSE, family = fam, size = 6 / .pt, hjust = 0, fontface = "bold") +
  facet_wrap(~pn, nrow = 1) + scale_y_continuous(limits = c(0, 320), breaks = c(0, 80, 160, 240, 320), expand = c(0, 4)) +
  labs(x = "Vertex spacing", y = "Curves found (of 320)", tag = "a") + th +
  theme(panel.spacing.x = unit(4, "mm"), axis.text.x = element_text(size = 5.6), strip.text = element_blank())

## legend shared by a-e
leg <- data.frame(m = factor(lev, levels = lev), y = rev(seq_along(lev)))
leg$lab <- c("Ours (both tiers)", "Ours, confirmed tier", "Ai–Tsai", "ROCA (same-state labels)", "ROCA-CZ (Czech labels)",
             "ROCA-xstate (other-state labels)", "Bejleri (speed class)", "CurveFinder (1.25°)")
pLeg <- ggplot(leg, aes(1, y)) + pts(1.7) +
  geom_segment(aes(x = 0.55, xend = 1.45, y = y, yend = y, colour = m), linewidth = 0.45,
               linetype = ifelse(leg$m == "Ours, confirmed tier", 2, 1), data = leg) +
  geom_point(aes(shape = m, fill = m, colour = m), size = 1.7, stroke = 0.45) +
  geom_text(aes(1.8, y, label = lab), family = fam, size = fs, hjust = 0) +
  scale_x_continuous(limits = c(0.5, 6.5)) + scale_y_continuous(limits = c(0.4, length(lev) + 0.6)) +
  coord_cartesian(expand = FALSE, clip = "off") + thv + theme(plot.margin = margin(6, 2, 6, 4, "mm"))

## ---------- b: the four registered measures, unseen counties ----------
rem <- read.csv(paste0(DATA, "unseen_counties.csv"), na.strings = c("", "NA"))
reg <- filter(rem, row_type == "registered primary paired difference", footprint == "full")
b_ours <- reg %>% distinct(state, metric, value = method_value) %>% mutate(m = "Ours")
b_oth <- reg %>% transmute(state, metric, value = comparator_value, m = unname(key_of[comparator]))
mlab <- c(credit_c1v = "Credit (%)", covered_half = "Half covered (%)", survey_touch_precision = "Precision (%)",
          false_marks_per_mile = "False marks per mile")
B <- bind_rows(b_ours, b_oth) %>%
  mutate(v = ifelse(metric == "false_marks_per_mile", value, 100 * value),
         ms = factor(mlab[metric], levels = mlab), st = factor(stl[state], levels = stl),
         m = factor(m, levels = rev(lev[lev != "Ours, confirmed tier"])))
stopifnot(nrow(B) == 3 * 4 * 7)
chk <- function(st, me, mm, x, tol = 0.051) { v <- B$v[B$state == st & B$metric == me & B$m == mm]
  if (abs(v - x) > tol) stop(sprintf("%s %s %s: %.3f vs %.3f", st, me, mm, v, x)) }
chk("IA", "credit_c1v", "Ours", 53.8); chk("KY", "covered_half", "Ours", 90.4); chk("PA", "covered_half", "Ai–Tsai", 80.5)
chk("KY", "survey_touch_precision", "ROCA-CZ", 86.6); chk("PA", "false_marks_per_mile", "Ours", 0.19, 0.0051)
pB <- ggplot(B, aes(v, m)) + geom_blank() +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 6.5, ymax = 7.5, fill = navy_t) +
  geom_segment(aes(x = 0, xend = v, y = m, yend = m), colour = "grey85", linewidth = 0.3,
               data = function(d) filter(d, metric == "false_marks_per_mile")) +
  pts(1.5) +
  facet_grid(st ~ ms, scales = "free_x", switch = "x") +
  scale_y_discrete(labels = function(x) ifelse(x == "Ours", "Ours", x)) +
  labs(x = NULL, y = NULL, tag = "b") + th +
  theme(strip.placement = "outside", strip.text.y = element_text(angle = 0, hjust = 0), panel.spacing.x = unit(5, "mm"),
        strip.switch.pad.grid = unit(0.3, "mm"),
        panel.spacing.y = unit(2, "mm"), axis.text.y = element_text(size = 5.6))

## ---------- c: credited and at least half covered ----------
pr <- read.csv(paste0(DATA, "paired_counts.csv"))
cc <- filter(pr, cohort == "unseen", footprint == "full", population == "safety R<=600", metric == "credit_and_covered",
             method == "default", tier == "combined", comparator %in% bench)
C <- bind_rows(distinct(cc, state, value = method_value) %>% mutate(m = "Ours"),
               transmute(cc, state, value = comparator_value, m = unname(key_of[comparator]))) %>%
  mutate(v = 100 * value, st = factor(stl[state], levels = stl), m = factor(m, levels = rev(lev)))
stopifnot(nrow(C) == 21, abs(C$v[C$state == "KY" & C$m == "Ours"] - 86.0) < 0.05, abs(C$v[C$state == "IA" & C$m == "Ai–Tsai"] - 51.6) < 0.05)

## ---------- e: strict precision (confirmed tier for ours) ----------
E <- filter(rem, metric == "strict_precision", footprint == "full", is.na(comparator), method %in% names(key_of)) %>%
  transmute(state, v = 100 * value, m = ifelse(method == "default", "Ours, confirmed tier", unname(key_of[method]))) %>%
  mutate(st = factor(stl[state], levels = stl), m = factor(m, levels = rev(lev)))
stopifnot(nrow(E) == 21, abs(E$v[E$state == "IA" & E$m == "Ours, confirmed tier"] - 73.4) < 0.05,
          abs(min(E$v[E$m != "Ours, confirmed tier"]) - 20.3) < 0.05, abs(max(E$v[E$m != "Ours, confirmed tier"]) - 57.6) < 0.05)

dot_by_state <- function(D, xl, tag, lims, band, brk) {
  ggplot(D, aes(v, m)) + geom_blank() + annotate("rect", xmin = -Inf, xmax = Inf, ymin = band - 0.5, ymax = band + 0.5, fill = navy_t) +
    pts(1.5) + facet_wrap(~state, nrow = 1) + scale_x_continuous(limits = lims, breaks = brk) +
    labs(x = xl, y = NULL, tag = tag) + th + theme(panel.spacing.x = unit(2.5, "mm"), axis.text.y = element_text(size = 5.6))
}
yl <- rev(lev)
C$m <- factor(as.character(C$m), levels = rev(lev[lev != "Ours, confirmed tier"]))
E$m <- factor(as.character(E$m), levels = rev(lev[lev != "Ours"]))
pC <- dot_by_state(C, "Credited and half covered (%)", "c", c(30, 92), 7, c(40, 80))
pE <- dot_by_state(E, "Strict precision (%)", "e", c(12, 82), 7, c(30, 70))

## ---------- d: confirmed tier, precision against marks on straight road ----------
D <- filter(rem, footprint == "full", is.na(comparator), is.na(lambda_bin), rule == "c1_visible",
            metric %in% c("survey_touch_precision", "false_marks_per_mile"), method %in% names(key_of)) %>%
  mutate(m = case_when(method == "default" & tier == "combined" ~ "Ours", method == "default" ~ "Ours, confirmed tier",
                       TRUE ~ unname(key_of[method]))) %>%
  select(state, m, metric, value) %>% pivot_wider(names_from = metric, values_from = value) %>%
  mutate(st = factor(stl[state], levels = stl), m = factor(m, levels = lev), prec = 100 * survey_touch_precision)
stopifnot(nrow(D) == 24, abs(D$prec[D$state == "PA" & D$m == "Ours, confirmed tier"] - 91.8) < 0.05,
          abs(D$false_marks_per_mile[D$state == "KY" & D$m == "Ours, confirmed tier"] - 0.089) < 0.0005)
arrows_d <- D %>% filter(m %in% c("Ours", "Ours, confirmed tier")) %>% select(st, m, x = false_marks_per_mile, y = prec) %>%
  pivot_wider(names_from = m, values_from = c(x, y))
names(arrows_d) <- c("st", "x0", "x1", "y0", "y1")
arrows_d$state <- names(stl)[match(arrows_d$st, stl)]
pD <- ggplot(D, aes(false_marks_per_mile, prec)) +
  geom_segment(data = arrows_d, aes(x = x0, xend = x1, y = y0, yend = y1), inherit.aes = FALSE, colour = navy, linewidth = 0.3,
               arrow = arrow(length = unit(0.8, "mm"), type = "closed")) +
  pts(1.5) + facet_wrap(~state, nrow = 1) +
  scale_x_log10(limits = c(0.012, 2.2), breaks = c(0.02, 0.5), labels = c("0.02", "0.5")) +
  scale_y_continuous(limits = c(54, 94), breaks = c(60, 70, 80, 90)) +
  labs(x = "False marks per mile", y = "Precision (%)", tag = "d") + th +
  theme(panel.spacing.x = unit(2.5, "mm"))

## ---------- f: county-by-county difference in half covered, ours minus each ROCA variant ----------
cp <- read.csv(paste0(DATA, "paired_counts_by_county.csv"))
f <- filter(cp, cohort == "unseen", footprint == "full", population == "safety R<=600", method == "default", tier == "combined",
            metric == "covered_half", comparator %in% c("ROCA", "ROCA-CZ", "ROCA-xstate"), state %in% c("KY", "PA"), references > 0) %>%
  mutate(d = 100 * (ours_only - other_only) / references, st = stl[state],
         row = factor(paste(st, comparator, sep = "|"), levels = rev(paste(rep(stl[c("KY", "PA")], each = 3),
                                                                        c("ROCA", "ROCA-xstate", "ROCA-CZ"), sep = "|"))))
stopifnot(sum(f$state == "KY") == 64 * 3, sum(f$state == "PA") == 16 * 3, all(f$d > 0))
pool <- f %>% group_by(row, st, comparator) %>% summarise(d = 100 * sum(ours_only - other_only) / sum(references), n = n(), .groups = "drop")
regd <- reg %>% filter(metric == "covered_half", state %in% c("KY", "PA"), comparator %in% c("ROCA", "ROCA-CZ", "ROCA-xstate")) %>%
  transmute(row = factor(paste(stl[state], comparator, sep = "|"), levels = levels(f$row)), lo = 100 * ci_low, hi = 100 * ci_high,
            est = 100 * value)
stopifnot(all(abs(left_join(pool, regd, by = "row") %>% with(d - est)) < 1e-6))
set.seed(20261128)
pF <- ggplot(f, aes(d, row)) +
  geom_point(aes(size = references, colour = comparator), position = position_jitter(height = 0.18, width = 0), alpha = 0.55, stroke = 0) +
  geom_errorbarh(data = regd, aes(xmin = lo, xmax = hi, y = row), inherit.aes = FALSE, height = 0.5, linewidth = 0.45) +
  geom_point(data = regd, aes(est, row), inherit.aes = FALSE, shape = 108, size = 3.2) +
  scale_colour_manual(values = c(ROCA = rose, `ROCA-CZ` = rose, `ROCA-xstate` = rose)) +
  scale_size_area(max_size = 2.6) +
  scale_y_discrete(labels = function(x) sub("^[^|]+\\|", "", x)) +
  # draft-1 layout: the axis runs from -0.5 to 52.5 under the panels above, with space either side
  scale_x_continuous(limits = c(-5.67, 58.8), breaks = seq(0, 50, 10), expand = c(0, 0)) +
  annotate("segment", x = -0.5, xend = 52.5, y = 0.4, yend = 0.4, linewidth = 0.3, lineend = "square") +
  coord_cartesian(clip = "off") +
  annotate("text", x = 51.5, y = c(5, 2), label = c("Kentucky (64 counties)", "Pennsylvania (16 counties)"), family = fam, size = fs, hjust = 1) +
  annotate("segment", x = 0, xend = 52, y = 3.5, yend = 3.5, linewidth = 0.2, colour = "grey80") +
  labs(x = "Half covered, ours minus benchmark, by county (percentage points)", y = NULL, tag = "f") + th +
  theme(axis.text.y = element_text(size = 5.6), axis.line.x = element_blank(), axis.title.x = element_text(hjust = 0.49))

## ---------- assemble (180 mm wide) ----------
row1 <- wrap_plots(pA, pLeg, nrow = 1, widths = c(2.15, 1))
row3 <- wrap_plots(pC, pD, pE, nrow = 1, widths = c(1.1, 1, 1.1))
fig <- wrap_plots(row1, wrap_elements(full = pB), row3, pF, ncol = 1, heights = c(42, 70, 36, 32))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "fig3_results.pdf", 180, 186)
ggsave("fig3_results.png", fig, width = 180, height = 186, units = "mm", dpi = 300, bg = "white")
cat("done\n")
