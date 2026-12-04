# Fig. 2 | Evaluation design.
# Run from this folder with R >= 4.3: Rscript fig2_evaluation.R
# Packages: ggplot2 >= 3.4, patchwork, dplyr, tidyr, sf, maps, jsonlite.
# Inputs:
#   ../data/results/cohorts.json                 counties of the unseen and development groups
#   ../data/inputs/czech/testing-data-vertices.txt  the 20 Czech test roads, if downloaded (S-JTSK, EPSG:5514)
#   ../data/results/figure_2_czech_roads.csv       otherwise, their outline simplified to 5 m
# Counts in the tables are those of Section 4.1; panels c, e and f are schematic.
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(sf); library(maps); library(jsonlite)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
set.seed(20261128); sf_use_s2(FALSE)

## ---------- style (as Fig. 1) ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"
navy_t <- "#E2E7F2"; rose_t <- "#F8E1E7"; gold_t <- "#FBEFD8"
fam <- "Helvetica"
th <- theme_classic(base_size = 7, base_family = fam) +
  theme(axis.text = element_text(colour = "black", size = 6), axis.title = element_text(colour = "black", size = 6.5),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
thv <- theme_void(base_size = 7, base_family = fam) +
  theme(plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
txt <- function(...) annotate("text", family = fam, size = 6 / .pt, ...)
fs <- 5.6 / .pt

## ---------- a: counties by cohort, Czech inset ----------
reg <- "../data/results/cohorts.json"
co <- fromJSON(reg)
norm <- function(x) gsub("[^a-z]", "", tolower(x))
stname <- c(IA = "iowa", KY = "kentucky", PA = "pennsylvania")
cty <- st_as_sf(map("county", regions = unname(stname), plot = FALSE, fill = TRUE)) %>%
  mutate(state = names(stname)[match(sub(",.*", "", ID), stname)], key = norm(sub("^[^,]+,", "", ID))) %>%
  st_transform(5070)
cohort_of <- function(st, key) {
  if (key %in% norm(co$unseen[[st]])) "unseen" else if (key %in% norm(co$development[[st]])) "development" else "earlier"
}
cty$cohort <- mapply(cohort_of, cty$state, cty$key)
cty <- st_make_valid(cty)
sts <- st_as_sf(map("state", regions = unname(stname), plot = FALSE, fill = TRUE)) %>%
  mutate(state = names(stname)[match(ID, stname)]) %>% st_transform(5070) %>% st_make_valid()
stopifnot(all(table(cty$cohort[!duplicated(paste(cty$state, cty$key))]) == c(development = 45, earlier = 118, unseen = 123)))
fill_co <- c(unseen = navy, development = gold, earlier = "grey82")
state_map <- function(st, tag = NULL) {
  d <- filter(cty, state == st)
  p <- ggplot(d) + geom_sf(aes(fill = cohort), colour = "white", linewidth = 0.12) +
    geom_sf(data = filter(sts, state == st), fill = NA, colour = "black", linewidth = 0.3) +
    scale_fill_manual(values = fill_co) + coord_sf(datum = NA, expand = FALSE) + thv +
    theme(plot.margin = margin(1, 1, 0, 1, "mm"))
  if (!is.null(tag)) p <- p + labs(tag = tag)
  p
}
cz <- st_as_sf(map("world", regions = "Czech Republic", plot = FALSE, fill = TRUE)) %>% st_transform(3035)
czf <- "../data/inputs/czech/testing-data-vertices.txt"  # full file, after scripts/download_inputs.py czech
czv <- if (file.exists(czf)) read.delim(czf) else read.csv("../data/results/figure_2_czech_roads.csv")
czl <- czv %>% st_as_sf(coords = c("x", "y"), crs = 5514) %>% group_by(id) %>% summarise(do_union = FALSE) %>%
  st_cast("LINESTRING") %>% st_transform(3035)
pCZ <- ggplot() + geom_sf(data = cz, fill = "grey92", colour = "black", linewidth = 0.3) +
  geom_sf(data = czl, colour = rose, linewidth = 0.9) + coord_sf(datum = NA, expand = FALSE) + thv +
  theme(plot.margin = margin(1, 1, 0, 1, "mm"))
key_a <- ggplot() + xlim(0, 100) + ylim(0, 1) +
  annotate("tile", x = c(2, 30, 47), y = 0.5, width = 2.4, height = 0.7, fill = fill_co[c("unseen", "development", "earlier")]) +
  txt(x = c(4, 32, 49), y = 0.5, label = c("unseen (scored once after registration)", "development", "validation and earlier tests"), hjust = 0) +
  annotate("segment", x = 73, xend = 76, y = 0.5, yend = 0.5, colour = rose, linewidth = 0.8) +
  txt(x = 77, y = 0.5, label = "Czech test roads", hjust = 0) +
  coord_cartesian(expand = FALSE) + thv + theme(plot.margin = margin(0, 1, 0, 1, "mm"))

## ---------- b: small tables, one per map ----------
tab <- tibble::tribble(
  ~region, ~ref,                               ~how,                                   ~roads,                      ~counties,      ~curves,
  "Iowa", "Iowa DOT Pathway 2018–19",          "vehicle survey",                       "county and state roads",    "99 (42 unseen)",  "2,836",
  "Kentucky", "KYTC Highway Information System", "plans, windshield estimates, GIS",  "state mainlines",           "120 (64 unseen)", "47,428",
  "Pennsylvania", "PennDOT 2025 inventory",    "vehicle survey (Fugro ARAN)",          "state routes",              "67 (17 unseen)",  "23,461",
  "Czechia", "ROCA authors' test file",        "expert marking",                       "secondary roads",           "20 roads",        "219")
mini_tab <- function(i, tag = NULL) {
  r <- tab[i, ]
  lab <- c("Reference", "Made by", "Roads", "Extent", ifelse(i < 4, "Safety curves, unseen", "Expert curves"))
  val <- c(r$ref, r$how, r$roads, r$counties, r$curves)
  p <- ggplot() + xlim(0, 100) + scale_y_reverse(limits = c(4.95, -1.0)) +
    annotate("segment", x = 0, xend = 100, y = c(-0.35, 4.9), yend = c(-0.35, 4.9), linewidth = 0.3) +
    annotate("text", x = 0, y = 0:4 + 0.05, label = lab, family = fam, size = fs, hjust = 0, colour = grey) +
    annotate("text", x = 0, y = 0:4 + 0.55, label = val, family = fam, size = fs, hjust = 0) +
    coord_cartesian(expand = FALSE, clip = "off") + thv + theme(plot.margin = margin(0.5, 2, 0.5, 1, "mm"))
  if (!is.null(tag)) p <- p + labs(tag = tag)
  p
}
w_maps <- c(0.95, 1.45, 1.15, 0.75)
row_maps <- wrap_plots(state_map("IA", "a"), state_map("KY"), state_map("PA"), pCZ, nrow = 1, widths = w_maps)
row_tabs <- wrap_plots(mini_tab(1, "b"), mini_tab(2), mini_tab(3), mini_tab(4), nrow = 1, widths = w_maps)
pAB <- wrap_plots(row_maps, key_a, row_tabs, ncol = 1, heights = c(1, 0.12, 0.93))

## ---------- c: simulated roads ----------
make_road <- function(type, L, R, x0 = 0, y0 = 0, h0 = 0, ds = 4) {
  s <- 0; x <- x0; y <- y0; h <- h0; out <- data.frame(s = 0, x = x0, y = y0, h = h0, k = 0)
  for (e in seq_along(type)) { n <- ceiling(L[e] / ds); k <- if (type[e] == "T") 0 else if (type[e] == "A") 1 / R[e] else NA
    for (i in 1:n) { kk <- if (type[e] == "S") (i / n) / R[e] else if (type[e] == "Z") (1 - i / n) / R[e] else k
      h <- h + kk * ds / 2; x <- x + cos(h) * ds; y <- y + sin(h) * ds; h <- h + kk * ds / 2; s <- s + ds
      out[nrow(out) + 1, ] <- c(s, x, y, h, kk) } }
  out
}
# each family drawn in plan (tangents grey, left turns navy, right turns rose) above its curvature along the road
fam4 <- list(arc = list(c("T","A","T"), c(330, 620, 330), c(NA, 620, NA)),
             `spiral–arc–spiral` = list(c("T","S","A","Z","T"), c(330, 190, 340, 190, 330), c(NA, 560, 560, 560, NA)),
             compound = list(c("T","A","A","T"), c(330, 420, 330, 330), c(NA, 1050, 400, NA)),
             reverse = list(c("T","A","A","T"), c(330, 430, 430, 330), c(NA, 620, -620, NA)))
kmax <- 1 / 400; kh <- 520; cw <- 2150; rh <- 1650
thumbs <- bind_rows(lapply(seq_along(fam4), function(i) {
  g <- fam4[[i]]; L <- g[[2]]; R <- g[[3]]
  turn <- sum(ifelse(g[[1]] == "A", L / R, ifelse(g[[1]] %in% c("S", "Z"), L / (2 * R), 0)), na.rm = TRUE)
  d <- make_road(g[[1]], L, R, h0 = -turn / 2)
  d$x <- d$x - min(d$x); d$y <- d$y - min(d$y); d$i <- i; d$name <- names(fam4)[i]
  d$col <- (i - 1) %% 2; d$row <- (i - 1) %/% 2; d$X <- d$x + d$col * cw; d$Y <- d$y - d$row * rh
  d$base <- -620 - d$row * rh; d$K <- d$base + d$k / kmax * kh
  d$dir <- ifelse(abs(d$k) < 1e-9, "T", ifelse(d$k > 0, "L", "R")); d }))
seg <- thumbs %>% group_by(i) %>% mutate(Xe = lead(X), Ye = lead(Y), dir = lead(dir)) %>% filter(!is.na(Xe)) %>% ungroup()
kpoly <- thumbs %>% group_by(i) %>% group_modify(~ data.frame(X = c(.x$X[1], .x$X, .x$X[nrow(.x)]),
  K = c(.x$base[1], .x$K, .x$base[1]), base = .x$base[1])) %>% ungroup()
kdir <- thumbs %>% group_by(i) %>% summarise(dir = ifelse(min(k) < -1e-9, "both", "L"))
labs4 <- thumbs %>% group_by(row) %>% mutate(top = max(Y)) %>% group_by(i, name) %>%
  summarise(X = min(X), Y = top[1] + 330, .groups = "drop")
kp_pos <- kpoly %>% mutate(K = pmax(K, base)); kp_neg <- kpoly %>% mutate(K = pmin(K, base))
pC1 <- ggplot() +
  geom_polygon(data = kp_pos, aes(X, K, group = i), fill = navy, colour = NA) +
  geom_polygon(data = filter(kp_neg, i == 4), aes(X, K, group = i), fill = rose, colour = NA) +
  geom_segment(data = distinct(thumbs, i, base, col), aes(x = col * cw - 40, xend = col * cw + 1720, y = base, yend = base),
               linewidth = 0.25, colour = grey) +
  geom_segment(data = seg, aes(X, Y, xend = Xe, yend = Ye, colour = dir), linewidth = 0.7, lineend = "round") +
  scale_colour_manual(values = c(T = "grey60", L = navy, R = rose)) +
  geom_text(data = labs4, aes(X, Y, label = name), family = fam, size = fs, hjust = 0, vjust = 1) +
  annotate("text", x = -60, y = -620 + kh / 2, label = "k", family = fam, fontface = "italic", size = fs, hjust = 1) +
  annotate("text", x = 0, y = -2 * rh + 100, label = "gentle: \u0394 6–17\u00b0, R 984–9,843 ft", family = fam, size = fs, hjust = 0) +
  annotate("text", x = 0, y = -2 * rh - 220, label = "sharp: \u0394 20–120\u00b0, R 49–1,969 ft", family = fam, size = fs, hjust = 0) +
  coord_equal(clip = "off") + labs(tag = "c") + thv + theme(plot.margin = margin(3, 1, 1, 2, "mm"))
rr <- make_road(c("T","A","A","T"), c(600, 500, 500, 600), c(NA, 900, -900, NA), ds = 2)
samp <- function(st) data.frame(x = approx(rr$s, rr$x, st)$y, y = approx(rr$s, rr$y, st)$y)
sp <- list(`16 ft` = seq(0, max(rr$s), 16), `33 ft` = seq(0, max(rr$s), 33), `66 ft` = seq(0, max(rr$s), 66),
           `98 ft` = seq(0, max(rr$s), 98),
           clustered = sort(unique(c(seq(600, 1600, 16), cumsum(c(0, runif(4, 98, 492))), max(rr$s) - cumsum(c(0, runif(4, 98, 492)))))))
sps <- bind_rows(lapply(seq_along(sp), function(i) { d <- samp(pmin(pmax(sp[[i]], 0), max(rr$s))); d$k <- names(sp)[i]; d$off <- -i * 420; d }))
pC2 <- ggplot() +
  geom_path(data = sps, aes(x, y + off, group = k), colour = "grey80", linewidth = 1.2) +
  geom_point(data = sps, aes(x, y + off), size = 0.25) +
  geom_text(data = distinct(sps, k, off), aes(-120, off + 60, label = k), family = fam, size = fs, hjust = 1) +
  coord_equal(clip = "off") + thv + theme(plot.margin = margin(2, 1, 1, 14, "mm"))
ou <- function(n, a) { z <- numeric(n); for (i in 2:n) z[i] <- a * z[i - 1] + sqrt(1 - a^2) * rnorm(1); z }
nn <- 160
errs <- bind_rows(data.frame(s = 1:nn, e = rnorm(nn) * 0.6, m = "white"),
                  data.frame(s = 1:nn, e = ou(nn, 0.93), m = "OU"),
                  data.frame(s = 1:nn, e = ou(nn, 0.93) + rnorm(nn) * 0.35, m = "OU + white"),
                  data.frame(s = 1:nn, e = cumsum(rnorm(nn)) * 0.18, m = "Brownian")) %>%
  group_by(m) %>% mutate(e = e - mean(e)) %>% ungroup() %>%
  mutate(o = -as.numeric(factor(m, levels = c("white", "OU", "OU + white", "Brownian"))) * 3.2)
pC3 <- ggplot(errs, aes(s, e + o, group = m)) + geom_line(linewidth = 0.3, colour = rose) +
  geom_text(data = distinct(errs, m, o), aes(nn + 6, o, label = m), family = fam, size = fs, hjust = 0, inherit.aes = FALSE) +
  scale_x_continuous(limits = c(0, nn + 128)) + thv + theme(plot.margin = margin(2, 3, 1, 2, "mm"))
pC <- wrap_plots(pC1, pC2, pC3, nrow = 1, widths = c(1.2, 0.95, 0.8))

## ---------- d: methods and what each reads ----------
meth <- tibble::tribble(
  ~m,             ~vert, ~speed, ~labels,                         ~tiers,
  "Ours",          1,     0,      "development counties, once",    "2",
  "CurveFinder",   1,     0,      "none (published 1.25°)",         "1",
  "Ai–Tsai",       1,     0,      "none (set to authors' layer)",   "1",
  "Bejleri",       1,     1,      "none (published table)",         "1",
  "ROCA",          1,     0,      "same state, development",        "1",
  "ROCA-xstate",   1,     0,      "other two states",               "1",
  "ROCA-CZ",       1,     0,      "authors' Czech roads",           "1") %>% mutate(y = row_number())
cx <- c(m = 0, vert = 36, speed = 50, labels = 60, tiers = 112)
pD <- ggplot(meth) + scale_y_reverse(limits = c(7.7, -1.25)) + xlim(-1, 118) +
  annotate("rect", xmin = -1, xmax = 118, ymin = 0.55, ymax = 1.45, fill = navy_t) +
  annotate("segment", x = -1, xend = 118, y = c(-0.6, 0.45, 7.55), yend = c(-0.6, 0.45, 7.55), linewidth = c(0.4, 0.25, 0.4)) +
  annotate("text", x = cx, y = 0, label = c("Method", "Vertices", "Speed", "Labels used to fit", "Tiers"),
           family = fam, fontface = "bold", size = fs, hjust = c(0, 0.5, 0.5, 0, 0.5)) +
  geom_text(aes(cx["m"], y, label = m), family = fam, size = fs, hjust = 0) +
  geom_point(aes(cx["vert"], y, fill = factor(vert)), shape = 21, size = 1.8, stroke = 0.4) +
  geom_point(aes(cx["speed"], y, fill = factor(speed)), shape = 21, size = 1.8, stroke = 0.4) +
  geom_text(aes(cx["labels"], y, label = labels), family = fam, size = fs, hjust = 0) +
  geom_text(aes(cx["tiers"], y, label = tiers), family = fam, size = fs) +
  scale_fill_manual(values = c(`1` = "black", `0` = "white")) +
  coord_cartesian(expand = FALSE, clip = "off") + labs(tag = "d") + thv + theme(plot.margin = margin(3, 3, 1, 2, "mm"))

## ---------- e: how the four registered measures score the same marks ----------
refs <- data.frame(id = c("A", "B", "C", "D"), x0 = c(300, 1800, 2400, 3700), x1 = c(1100, 2400, 3000, 4300),
                   dir = c("L", "R", "L", "L"))
mk <- data.frame(id = c("1", "2", "3", "4"), x0 = c(350, 1850, 3750, 5200), x1 = c(1050, 2700, 3950, 5500),
                 dir = c("L", "R", "L", "R"))
dircol <- c(L = navy, R = rose)
pE1 <- ggplot() +
  annotate("segment", x = 0, xend = 6000, y = 0, yend = 0, colour = "grey80", linewidth = 2.2) +
  annotate("point", x = seq(0, 6000, 150), y = 0, size = 0.3, colour = grey) +
  geom_rect(data = refs, aes(xmin = x0, xmax = x1, ymin = 0.35, ymax = 0.85, colour = dir), fill = "grey95", linewidth = 0.5) +
  geom_text(data = refs, aes((x0 + x1) / 2, 1.1, label = id), family = fam, fontface = "bold", size = fs) +
  geom_rect(data = mk, aes(xmin = x0, xmax = x1, ymin = -0.85, ymax = -0.35, fill = dir), colour = NA) +
  geom_text(data = mk, aes((x0 + x1) / 2, -1.1, label = id), family = fam, size = fs) +
  scale_colour_manual(values = dircol) + scale_fill_manual(values = dircol) +
  # overrun of mark 2 into curve C, and the straight-road gap of mark 4
  annotate("segment", x = 2400, xend = 2700, y = -1.45, yend = -1.45, linewidth = 0.3,
           arrow = arrow(ends = "both", length = unit(0.6, "mm"), type = "closed")) +
  txt(x = 2550, y = -1.8, label = "> 1 chord into C") +
  annotate("segment", x = 4300, xend = 5200, y = -1.45, yend = -1.45, linewidth = 0.3,
           arrow = arrow(ends = "both", length = unit(0.6, "mm"), type = "closed")) +
  txt(x = 4750, y = -1.8, label = "≥ 656 ft") +
  txt(x = -150, y = 0.6, label = "reference", hjust = 1, colour = grey) + txt(x = -150, y = -0.6, label = "mark", hjust = 1, colour = grey) +
  annotate("segment", x = 4700, xend = 4950, y = 1.1, yend = 1.1, colour = navy, linewidth = 1.6) + txt(x = 5000, y = 1.1, label = "left", hjust = 0) +
  annotate("segment", x = 5400, xend = 5650, y = 1.1, yend = 1.1, colour = rose, linewidth = 1.6) + txt(x = 5700, y = 1.1, label = "right", hjust = 0) +
  scale_x_continuous(limits = c(-900, 6300)) + scale_y_continuous(limits = c(-2, 1.35)) +
  coord_cartesian(expand = FALSE, clip = "off") + labs(tag = "e") + thv + theme(plot.margin = margin(3, 2, 1, 2, "mm"))
sc <- bind_rows(
  data.frame(row = "Credit", col = c("A", "B", "C", "D"), v = c(1, 0, 0, 1)),
  data.frame(row = "Half covered", col = c("A", "B", "C", "D"), v = c(1, 1, 0, 0)),
  data.frame(row = "Earns credit", col = c("1", "2", "3", "4"), v = c(1, 0, 1, 0)),
  data.frame(row = "On straight road", col = c("1", "2", "3", "4"), v = c(0, 0, 0, 1))) %>%
  mutate(r = match(row, c("Credit", "Half covered", "Earns credit", "On straight road")),
         c = ifelse(col %in% c("A", "B", "C", "D"), match(col, c("A", "B", "C", "D")), match(col, c("1", "2", "3", "4"))))
pE2 <- ggplot(sc) + scale_y_reverse(limits = c(5.0, -0.2)) + xlim(0, 14.5) +
  annotate("text", x = 1:4 * 1.6 + 3.2, y = 0.2, label = c("A", "B", "C", "D"), family = fam, fontface = "bold", size = fs) +
  annotate("text", x = 1:4 * 1.6 + 3.2, y = 2.75, label = c("1", "2", "3", "4"), family = fam, size = fs) +
  annotate("segment", x = 0, xend = 14.5, y = 2.4, yend = 2.4, linewidth = 0.2, colour = grey) +
  annotate("text", x = 0, y = c(1, 2, 3.6, 4.6), label = c("Credit", "Half covered", "Precision", "False marks"),
           family = fam, size = fs, hjust = 0) +
  geom_point(aes(c * 1.6 + 3.2, r + ifelse(r > 2, 0.6, 0), fill = factor(v)), shape = 21, size = 1.8, stroke = 0.4) +
  annotate("text", x = 14.5, y = c(1, 2, 3.6, 4.6), label = c("2 of 4", "2 of 4", "2 of 4", "1 mark"), family = fam, size = fs, hjust = 1) +
  scale_fill_manual(values = c(`1` = "black", `0` = "white")) +
  coord_cartesian(expand = FALSE, clip = "off") + thv + theme(plot.margin = margin(3, 3, 1, 3, "mm"))
pE <- wrap_plots(pE1, pE2, nrow = 1, widths = c(2.4, 1))

## ---------- f: how a simulated curve is found ----------
# Each case is a road in plan, 100 station units long; h = median vertex spacing = 6 (vertex dots).
# The true curve is the tinted band under the road (navy left, rose right); marks run beside the road.
# Numbers follow the registered rules (Section 4.3), measured along the station:
# 1 mark [30, 78] on curve [25, 75]: IoU 45/53 = 0.85, 45/50 = 90 % covered;
# 2 mark [45, 88]: IoU 30/63 = 0.48 as drawn, [39, 82] after each end moves <= h: 36/57 = 0.63;
# 3 three pieces [10, 35], [37, 63], [65, 90] on curve [10, 90] (gaps < h): each below 0.5 even after
#   moving ends (0.39, 0.48, 0.39); as one bend 76/80 = 0.95, net turn 113 vs 120 deg (within 10 deg or 25 %);
# 4 a left mark [14, 66] on a reverse curve [10, 50] left + [50, 90] right runs 16 > h into the right half;
# 5 a mark [40, 60] on a straight road.
hh <- 6; slot <- 104
build <- function(L, k, h0) { ds <- 0.5; st <- seq(0, sum(L), ds)
  kk <- k[findInterval(st, cumsum(c(0, L)), rightmost.closed = TRUE, all.inside = TRUE)]
  hd <- h0 + cumsum(c(0, head(kk, -1) * ds))
  x <- cumsum(c(0, head(cos(hd), -1) * ds)); y <- cumsum(c(0, head(sin(hd), -1) * ds))
  data.frame(s = st, x = x, y = y, h = hd, k = kk) }
d2r <- pi / 180
cases <- list(
  list(L = c(25, 50, 25), turn = c(0, 120, 0)), list(L = c(25, 50, 25), turn = c(0, 120, 0)),
  list(L = c(10, 80, 10), turn = c(0, 120, 0)), list(L = c(10, 40, 40, 10), turn = c(0, 70, -70, 0)),
  list(L = 100, turn = 0))
geo <- bind_rows(lapply(seq_along(cases), function(i) { cc <- cases[[i]]
  d <- build(cc$L, cc$turn * d2r / cc$L, -sum(cc$turn) * d2r / 2)
  d$x <- d$x - (min(d$x) + max(d$x)) / 2 + (i - 1) * slot; d$y <- d$y - (min(d$y) + max(d$y)) / 2; d$case <- i; d }))
at <- function(i, st) { g <- filter(geo, case == i); data.frame(x = approx(g$s, g$x, st)$y, y = approx(g$s, g$y, st)$y,
  h = approx(g$s, g$h, st)$y) }
offline <- function(i, a, b, off, id = 1) { d <- at(i, seq(a, b, 0.5))
  data.frame(x = d$x - sin(d$h) * off, y = d$y + cos(d$h) * off, case = i, id = paste(i, id)) }
truth <- bind_rows(
  filter(geo, case %in% 1:2, s >= 25, s <= 75) %>% mutate(dir = "L"), filter(geo, case == 3, s >= 10, s <= 90) %>% mutate(dir = "L"),
  filter(geo, case == 4, s >= 10, s <= 50) %>% mutate(dir = "L"), filter(geo, case == 4, s >= 50, s <= 90) %>% mutate(dir = "R")) %>%
  mutate(grp = paste(case, dir))
ticks <- bind_rows(lapply(list(c(1, 25), c(1, 75), c(2, 25), c(2, 75), c(3, 10), c(3, 90), c(4, 10), c(4, 50), c(4, 90)), function(v) {
  d <- at(v[1], v[2]); data.frame(x = d$x - sin(d$h) * 4.2, y = d$y + cos(d$h) * 4.2, xe = d$x + sin(d$h) * 4.2, ye = d$y - cos(d$h) * 4.2) }))
off <- 6.5
mk_f <- bind_rows(offline(1, 30, 78, off), offline(2, 45, 88, off), offline(3, 10, 35, off, 1), offline(3, 37, 63, off, 2),
                  offline(3, 65, 90, off, 3), offline(4, 14, 66, off), offline(5, 40, 60, off))
moved <- offline(2, 39, 82, off + 4.5)
over <- offline(4, 50, 66, off + 4.5)
verts <- bind_rows(lapply(1:5, function(i) at(i, seq(2, 98, hh)) %>% mutate(case = i)))
tops <- max(geo$y) + 9; bot <- min(geo$y) - 7
xs <- (0:4) * slot - 46
ttl <- c("as drawn", "ends moved up to h", "as one bend", "reverse curve", "straight road")
res <- c("found", "found", "found", "neither found", "false mark")
det <- c("IoU 0.85; 90 % covered", "IoU 0.48 \u2192 0.63", "net turn 113\u00b0 vs 120\u00b0", "> h into the right half",
         "per mile of straight road")
tint <- c(L = "#BCC6E0", R = "#F2BCC9")
pF <- ggplot() +
  geom_path(data = truth, aes(x, y, group = grp, colour = dir), linewidth = 4.2, lineend = "butt") +
  scale_colour_manual(values = tint, guide = "none") +
  geom_path(data = geo, aes(x, y, group = case), colour = "grey55", linewidth = 1.1, lineend = "round") +
  geom_segment(data = ticks, aes(x, y, xend = xe, yend = ye), colour = "grey35", linewidth = 0.3) +
  geom_point(data = verts, aes(x, y), size = 0.35, colour = "white") +
  geom_path(data = moved, aes(x, y, group = id), colour = navy, linewidth = 0.45, linetype = "22") +
  geom_path(data = over, aes(x, y, group = id), colour = "black", linewidth = 0.3,
            arrow = arrow(ends = "both", length = unit(0.5, "mm"), type = "closed")) +
  geom_path(data = mk_f, aes(x, y, group = id), colour = navy, linewidth = 1.25, lineend = "round") +
  annotate("text", x = xs, y = tops, label = ttl, family = fam, size = fs, hjust = 0, fontface = "bold") +
  annotate("point", x = c(xs[1:4], xs[4] + 6) + 1.5, y = bot - 2, shape = 21, size = 1.8, stroke = 0.4,
           fill = c("black", "black", "black", "white", "white")) +
  annotate("text", x = xs + c(7, 7, 7, 12.5, 0), y = bot - 2, label = res, family = fam, size = fs, hjust = 0) +
  annotate("text", x = xs, y = bot - 10.5, label = det, family = fam, size = fs, hjust = 0, colour = grey) +
  coord_equal(clip = "off", expand = FALSE, xlim = c(-52, 4 * slot + 50), ylim = c(bot - 14, tops + 4)) +
  labs(tag = "f") + thv + theme(plot.margin = margin(3, 2, 1, 2, "mm"))
key_f <- ggplot() +
  annotate("segment", x = 0, xend = 9, y = c(3, 2), yend = c(3, 2), colour = tint, linewidth = 4.2) +
  annotate("segment", x = 0, xend = 9, y = c(3, 2), yend = c(3, 2), colour = "grey55", linewidth = 1.1) +
  annotate("point", x = c(2, 5, 8), y = 1, size = 0.6, colour = "grey55") +
  annotate("segment", x = 0, xend = 9, y = 0, yend = 0, colour = navy, linewidth = 1.25, lineend = "round") +
  annotate("segment", x = 0, xend = 9, y = -1, yend = -1, colour = navy, linewidth = 0.45, linetype = "22") +
  txt(x = 11, y = c(3, 2, 1, 0, -1), label = c("left curve", "right curve", "vertices, h apart", "mark",
                                              "ends moved"), hjust = 0) +
  scale_x_continuous(limits = c(0, 34)) + scale_y_continuous(limits = c(-1.6, 3.6)) +
  coord_cartesian(expand = FALSE, clip = "off") + thv + theme(plot.margin = margin(6, 0, 4, 1, "mm"))
pF <- wrap_plots(pF, key_f, nrow = 1, widths = c(7.2, 1))

## ---------- assemble (180 mm wide) ----------
row2 <- wrap_plots(pC, pD, nrow = 1, widths = c(1.55, 1))
fig <- wrap_plots(pAB, row2, pE, pF, ncol = 1, heights = c(62, 44, 32, 28))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "fig2_evaluation.pdf", 180, 166)
ggsave("fig2_evaluation.png", fig, width = 180, height = 166, units = "mm", dpi = 300, bg = "white")
cat("done\n")
