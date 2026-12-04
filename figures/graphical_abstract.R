# Graphical abstract.
# Run from this folder with R >= 4.3: Rscript graphical_abstract.R
# Packages: ggplot2 >= 3.4, patchwork >= 1.2, dplyr, tidyr, maps (county and state outlines).
# Inputs:
#   ../data/results/figure_d1_excerpts.csv, figure_d1_excerpt_info.csv      road excerpts of Fig. D.1a and D.1b, with the longest vertex gap of each marked
#   ../data/results/graphical_abstract_network.csv, graphical_abstract_network_info.csv   three unseen counties
#   ../data/results/simulated_roads.csv   simulated confirmatory panel, gentle curves (Table 1a)
#   ../data/results/unseen_counties.csv      registered measures and strict precision, unseen counties (Tables 1b, 2)
#   ../data/results/counties.csv   cohort of each county
#   ../data/results/us_road_statuses.csv      centerline length of all 286 counties
# Benchmarks are the four published methods at their registered settings (ROCA trained on the same state).
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
DATA <- "../data/results/"

## ---------- style (as Figs. 1-4) ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"; green <- "#00A087"
rose_l <- "#EDAAB8"; navy_t <- "#E2E7F2"
fam <- "Helvetica"
tx <- function(pt) pmax(pt, 7.2) / .pt   # no text below 7.2 pt, so labels stay legible at 13 cm width
void <- theme_void(base_size = 8, base_family = fam) + theme(legend.position = "none", plot.margin = margin(0, 0, 0, 0, "mm"))
key <- c(default = "Ours", AiTsai = "Ai–Tsai", ROCA = "ROCA", Bejleri = "Bejleri", curvefinder = "CurveFinder")
mcol <- c(Ours = navy, `Ai–Tsai` = gold, ROCA = rose, Bejleri = green, CurveFinder = grey)
txt <- function(lab, size = 7.4, face = "plain", col = "black", x = 0, hjust = 0, y = 0.5)
  ggplot() + annotate("text", x = x, y = y, label = lab, family = fam, size = tx(size), fontface = face, colour = col, hjust = hjust, lineheight = 0.9) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") + void
step <- function(n, lab, wmm) ggplot() +
  annotate("point", x = 1.6 / wmm, y = 0.5, shape = 21, size = 3.6, fill = navy, colour = navy) +
  annotate("text", x = 1.6 / wmm, y = 0.5, label = n, family = fam, size = tx(6.6), fontface = "bold", colour = "white") +
  annotate("text", x = 4.2 / wmm, y = 0.5, label = lab, family = fam, size = tx(8), fontface = "bold", colour = navy, hjust = 0) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") + void

## ---------- 1: imperfect vertices in, whole curves out (two real roads, drawn in mm) ----------
ex <- read.csv("../data/results/figure_d1_excerpts.csv", na.strings = "")
inf <- read.csv("../data/results/figure_d1_excerpt_info.csv", na.strings = "")
stopifnot(inf$road[1:2] == c("county", "KY"), inf$vertices[1:2] == c(45, 88), all(inf$refs_marked[1:2] == inf$refs[1:2]))
W1 <- 58; H1 <- 47; RW <- 53; X0 <- 2.5                 # canvas, road width and left margin, mm
prep <- function(p) {
  d <- filter(ex, panel == p); xr <- range(d$x[d$kind == "road"]); s <- RW / diff(xr)
  d <- mutate(d, X = X0 + (x - xr[1]) * s, Y = y * s)
  v <- d %>% filter(kind == "vertex") %>% arrange(order)
  list(d = d, v = v, g = sqrt(diff(v$x)^2 + diff(v$y)^2),  # g: gap between neighbouring vertices, ft
       mk = d %>% filter(kind == "mark") %>% mutate(off = ifelse(tier == "curve", 1.5, 2.4), X = X + off * nx, Y = Y + off * ny))
}
A <- prep("a"); B <- prep("b")
stopifnot(round(range(A$g)) == c(17, 441), round(range(B$g)) == c(26, 318), length(A$g) == 44, length(B$g) == 87)
dimline <- function(r, yc, lab = NULL, dx = 0, dy = 0) {         # longest gap: dimension line beside the chord
  i <- which.max(r$g); p <- c(r$v$X[i], r$v$Y[i] + yc); q <- c(r$v$X[i + 1], r$v$Y[i + 1] + yc)
  t <- (q - p) / sqrt(sum((q - p)^2)); n <- c(-t[2], t[1]); a <- p + 1.1 * n; b <- q + 1.1 * n; m <- (a + b) / 2
  list(annotate("segment", x = a[1], y = a[2], xend = b[1], yend = b[2], linewidth = 0.25, colour = rose),
       annotate("segment", x = c(a[1], b[1]) - 0.45 * n[1], y = c(a[2], b[2]) - 0.45 * n[2], xend = c(a[1], b[1]) + 0.45 * n[1],
                yend = c(a[2], b[2]) + 0.45 * n[2], linewidth = 0.25, colour = rose),
       if (!is.null(lab)) annotate("text", x = m[1] + dx, y = m[2] + dy, label = lab, family = fam, size = tx(6.2), colour = rose))
}
before <- function(r, yc) list(
  geom_path(data = filter(r$d, kind == "road"), aes(X, Y + yc), colour = "grey45", linewidth = 0.22),
  geom_point(data = r$v, aes(X, Y + yc), size = 0.62, stroke = 0, colour = "black"))
after <- function(r, yc) list(
  geom_path(data = filter(r$d, kind == "ref"), aes(X, Y + yc, group = gid), colour = rose_l, linewidth = 2.3, lineend = "round"),
  geom_path(data = filter(r$d, kind == "road"), aes(X, Y + yc), colour = "grey35", linewidth = 0.3),
  geom_point(data = r$v, aes(X, Y + yc), size = 0.4, stroke = 0, colour = "black"),
  geom_path(data = r$mk, aes(X, Y + yc, group = interaction(gid, tier), colour = tier), linewidth = 0.95, lineend = "round"))
arrow_d <- function(x, y1, y0) annotate("segment", x = x, xend = x, y = y1, yend = y0, linewidth = 0.5, colour = navy,
                                        arrow = arrow(length = unit(1.4, "mm"), type = "closed"))
rlab <- function(y, s) annotate("text", x = X0 - 1.3, y = y, label = s, family = fam, size = tx(6.6), colour = "grey25", hjust = 0)
pProc <- ggplot() +
  rlab(45.7, "county road") + before(A, 40.2) + dimline(A, 40.2, "uneven gaps", 0.6, 2.3) +
  arrow_d(29, 37.2, 35.2) + after(A, 29.6) +
  rlab(25.2, "state route") + before(B, 19.6) + dimline(B, 19.6) +
  arrow_d(29, 15.3, 13.3) + after(B, 7.4) +
  scale_colour_manual(values = c(curve = navy, potential = gold)) +
  coord_equal(xlim = c(0, W1), ylim = c(0, H1), expand = FALSE, clip = "off") + void

## ---------- 2: at every vertex spacing (simulated roads) ----------
syn <- read.csv(paste0(DATA, "simulated_roads.csv")) %>%
  filter(panel == "gentle", method %in% c("ours_default", names(key)), tier == "combined") %>%
  mutate(m = factor(ifelse(method == "ours_default", "Ours", unname(key[method])), levels = key),
         sp = factor(scenario, levels = c("uniform5", "uniform10", "uniform20", "uniform30", "clustered"),
                     labels = c("16 ft", "33 ft", "66 ft", "98 ft", "clustered")))
ours_n <- syn %>% filter(m == "Ours") %>% arrange(sp) %>% pull(detected_n)
best_n <- syn %>% filter(m != "Ours") %>% group_by(sp) %>% summarise(n = max(detected_n)) %>% arrange(sp) %>% pull(n)
stopifnot(identical(as.integer(ours_n), c(275L, 278L, 247L, 264L, 272L)), all(ours_n > best_n), max(best_n) == 238)
pLine <- ggplot(syn, aes(sp, detected_n, group = m, colour = m)) +
  geom_line(aes(linewidth = m == "Ours")) + geom_point(aes(size = m == "Ours")) +
  scale_colour_manual(values = mcol) + scale_linewidth_manual(values = c(0.45, 1)) + scale_size_manual(values = c(1, 1.9)) +
  scale_y_continuous(limits = c(0, 320), breaks = c(0, 160, 320), expand = expansion(mult = c(0.02, 0.04))) +
  scale_x_discrete(expand = expansion(add = c(0.25, 0.3))) +
  labs(x = NULL, y = "simulated curves\nfound, of 320") +
  theme_classic(base_size = 8, base_family = fam) +
  theme(legend.position = "none", axis.text = element_text(colour = "black", size = 7.2),
        axis.title.y = element_text(size = 7.2, lineheight = 0.9, margin = margin(r = 1.5)),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3), plot.margin = margin(1, 1, 0, 0, "mm"))

## ---------- 3: across whole networks (three registered counties, one per state, on a county map; drawn in mm) ----------
net <- read.csv("../data/results/graphical_abstract_network.csv", na.strings = "")
ninf <- read.csv("../data/results/graphical_abstract_network_info.csv")
cnt <- net %>% filter(kind == "mark") %>% group_by(county, tier) %>% summarise(n = n_distinct(gid), .groups = "drop")
stopifnot(ninf$county == c("IA_Ringgold", "KY_Martin", "PA_Cameron"), ninf$confirmed == c(230, 480, 240), ninf$potential == c(272, 494, 225),
          cnt$n == c(230, 272, 480, 494, 240, 225))
avail <- read.csv(paste0(DATA, "counties.csv"))
tot <- read.csv("../data/results/us_road_statuses.csv") %>% filter(scope == "all", status == "total")
shown <- data.frame(state = c("IA", "KY", "PA"), county = c("Ringgold", "Martin", "Cameron"))
stopifnot(nrow(avail) == 286, n_distinct(avail$state) == 3, sum(avail$cohort == "unseen") == 123,
          all(inner_join(avail, shown, by = c("state", "county"))$cohort == "unseen"),
          nrow(tot) == 1, round(tot$length_km / 1.609344, -3) == 164000)
W3 <- 48; H3 <- 61
place <- function(cn, x0, y0, w, h) {                     # fit one county network into a box
  d <- filter(net, county == cn); s <- min(w / diff(range(d$x)), h / diff(range(d$y)))
  mutate(d, X = x0 + w / 2 + (x - mean(range(x))) * s, Y = y0 + h / 2 + (y - mean(range(y))) * s, grp = paste(county, gid))
}
N <- bind_rows(place("IA_Ringgold", 0.5, 43.5, 20, 17.5), place("PA_Cameron", 27.5, 43.5, 20, 17.5), place("KY_Martin", 8, 0, 32, 24.5))
# county map from the R package maps (as Fig. 2a); plate carree scaled at 40 degrees north
ms <- 38 / ((96.7 - 74.65) * cos(40 * pi / 180))
mp <- function(d) mutate(d, X = 5 + (long + 96.7) * cos(40 * pi / 180) * ms, Y = 26.3 + (lat - 36.45) * ms)
cty <- mp(map_data("county", region = c("iowa", "kentucky", "pennsylvania"))) %>%
  mutate(hit = paste(region, subregion) %in% c("iowa ringgold", "kentucky martin", "pennsylvania cameron"))
ctx <- mp(map_data("state", region = c("illinois", "indiana", "ohio", "west virginia")))
stopifnot(n_distinct(paste(cty$region, cty$subregion)) == 286, n_distinct(paste(cty$region, cty$subregion)[cty$hit]) == 3)
ctr <- cty %>% filter(hit) %>% group_by(region) %>% summarise(X = mean(range(X)), Y = mean(range(Y))) %>% arrange(region) %>%
  mutate(Xe = c(10.5, 24, 37.5), Ye = c(43.2, 24.8, 43.2))    # leader ends: Iowa, Kentucky, Pennsylvania
pNet <- ggplot() +
  geom_polygon(data = ctx, aes(X, Y, group = group), fill = "#EFEFEF", colour = "white", linewidth = 0.2) +
  geom_polygon(data = filter(cty, !hit), aes(X, Y, group = group), fill = "#C3CCE2", colour = "white", linewidth = 0.07) +
  geom_polygon(data = filter(cty, hit), aes(X, Y, group = group), fill = navy, colour = navy, linewidth = 0.1) +
  geom_segment(data = ctr, aes(x = X, y = Y, xend = Xe, yend = Ye), colour = navy, linewidth = 0.25) +
  geom_path(data = filter(N, kind == "road"), aes(X, Y, group = grp), colour = "grey45", linewidth = 0.12) +
  geom_path(data = filter(N, kind == "mark", tier == "potential"), aes(X, Y, group = grp), colour = gold, linewidth = 0.42, lineend = "round") +
  geom_path(data = filter(N, kind == "mark", tier == "curve"), aes(X, Y, group = grp), colour = navy, linewidth = 0.42, lineend = "round") +
  coord_equal(xlim = c(0, W3), ylim = c(0, H3), expand = FALSE, clip = "off") + void

## ---------- 4: registered counties ----------
rem <- read.csv(paste0(DATA, "unseen_counties.csv"), na.strings = c("", "NA")) %>% filter(footprint == "full")
std <- rem %>% filter(row_type == "standard metric", is.na(lambda_bin))
pair <- rem %>% filter(row_type == "registered primary paired difference", metric == "covered_half")
reg <- c("AiTsai", "ROCA", "ROCA-CZ", "ROCA-xstate", "Bejleri", "curvefinder")
pick <- function(d, tiers) d %>% filter(method %in% names(key), (method == "default" & tier %in% tiers) | method != "default") %>%
  transmute(state, method, v = value)
credit <- pick(filter(std, metric == "detection", rule == "c1_visible", population == "safety R<=600"), "combined")
prec <- pick(filter(std, metric == "survey_touch_precision", rule == "c1_visible"), "combined")
fm <- pick(filter(std, metric == "false_marks_per_mile", rule == "c1_visible"), "combined")
strict <- pick(filter(std, metric == "strict_precision"), "curve")
half <- bind_rows(pair %>% group_by(state) %>% summarise(method = "default", v = method_value[1]),
                  pair %>% filter(comparator %in% names(key)) %>% transmute(state, method = comparator, v = comparator_value))
chk <- function(d, st, m) round(100 * d$v[d$state == st & d$method == m], 1)
stopifnot(chk(credit, "KY", "default") == 92.1, chk(credit, "KY", "ROCA") == 95.2, chk(half, "KY", "default") == 90.4,
          chk(half, "PA", "AiTsai") == 80.5, chk(prec, "IA", "default") == 84.2, chk(strict, "PA", "default") == 69.8,
          round(fm$v[fm$state == "KY" & fm$method == "default"], 2) == 0.33, max(fm$v) < 1.4,
          nrow(credit) == 15, nrow(half) == 15, nrow(prec) == 15, nrow(fm) == 15, nrow(strict) == 15)

# hex tile map: lead of our confirmed tier over the best published method, by state
sp_ <- std %>% filter(metric == "strict_precision", tier == "curve") %>%
  group_by(state) %>% summarise(ours = 100 * value[method == "default"], other = 100 * max(value[method %in% reg]))
fm_ <- std %>% filter(metric == "false_marks_per_mile", rule == "c1_visible", tier == "curve") %>%
  group_by(state) %>% summarise(ours = value[method == "default"], other = min(value[method %in% reg]))
stopifnot(all(round(sp_$ours, 1) == c(73.4, 68.3, 69.8)), all(round(sp_$other, 1) == c(49.8, 57.6, 54.6)),
          all(round(fm_$ours, 3) == c(0.020, 0.089, 0.045)), all(round(fm_$other, 3) == c(0.067, 0.269, 0.220)),
          all(round(fm_$other / fm_$ours, 1) == c(3.4, 3.0, 4.9)))
tile <- data.frame(
  st = c("MN", "WI", "MI", "NY", "SD", "IA", "IL", "IN", "OH", "PA", "NJ", "NE", "MO", "KY", "WV", "VA", "MD"),
  cx = c(4.5, 5.5, 7.5, 9.5, 4, 5, 6, 7, 8, 9, 10, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5),
  row = c(2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4)) %>% mutate(cy = -0.866 * row, ours = st %in% c("IA", "KY", "PA"))
hexv <- do.call(rbind, lapply(seq_len(nrow(tile)), function(i) {
  a <- (30 + 60 * 0:5) * pi / 180
  data.frame(st = tile$st[i], ours = tile$ours[i], x = tile$cx[i] + 0.56 * cos(a), y = tile$cy[i] + 0.56 * sin(a))
}))
lab <- tile %>% filter(ours) %>% left_join(data.frame(st = sp_$state, a = sprintf("+%.0f", sp_$ours - sp_$other),
                                                    b = sprintf("%.1f×", fm_$other / fm_$ours)), by = "st")
pHex <- ggplot() +
  geom_polygon(data = filter(hexv, !ours), aes(x, y, group = st), fill = "#ECECEC", colour = "white", linewidth = 0.3) +
  geom_polygon(data = filter(hexv, ours), aes(x, y, group = st), fill = navy, colour = "white", linewidth = 0.3) +
  geom_text(data = filter(tile, !ours), aes(cx, cy, label = st), family = fam, size = tx(4.6), colour = "grey60") +
  geom_text(data = lab, aes(cx, cy + 0.28, label = st), family = fam, size = tx(4.8), colour = "white") +
  geom_text(data = lab, aes(cx, cy + 0.02, label = a), family = fam, size = tx(7.6), colour = "white", fontface = "bold") +
  geom_text(data = lab, aes(cx, cy - 0.25, label = b), family = fam, size = tx(6), colour = "#F6D58A", fontface = "bold") +
  annotate("text", x = c(3.45, 7.75), y = -4.42, hjust = 0, family = fam, size = tx(6.6), colour = c(navy, "#B8860B"), fontface = "bold",
           label = c("+ points of strict precision", "× fewer false marks")) +
  annotate("text", x = 3.45, y = -4.85, hjust = 0, family = fam, size = tx(6), colour = "grey30", label = "against the best published method") +
  coord_equal(xlim = c(3.4, 10.6), ylim = c(-5.1, -1.1), expand = FALSE, clip = "off") + void

# radar, circle style: percentage axes run from 20 (centre) to 100 (rim); false marks from 1.4 per mile (centre) to 0 (rim)
ax <- c("credit", "half covered", "precision", "strict precision", "few false marks")
rad <- bind_rows(mutate(credit, k = 1, r = (100 * v - 20) / 80), mutate(half, k = 2, r = (100 * v - 20) / 80),
                 mutate(prec, k = 3, r = (100 * v - 20) / 80), mutate(strict, k = 4, r = (100 * v - 20) / 80),
                 mutate(fm, k = 5, r = 1 - v / 1.4)) %>%
  mutate(m = factor(unname(key[method]), levels = rev(key)), th = pi / 2 - 2 * pi * (k - 1) / 5, x = r * cos(th), y = r * sin(th))
stopifnot(all(rad$r >= 0 & rad$r <= 1))
circ <- expand.grid(rr = c(0.5, 1), a = seq(0, 2 * pi, length.out = 181)) %>% mutate(x = rr * cos(a), y = rr * sin(a))
spoke <- data.frame(k = 1:5) %>% mutate(th = pi / 2 - 2 * pi * (k - 1) / 5, x = cos(th), y = sin(th))
radar <- function(st, labels = FALSE, xr = 1.25) {
  d <- rad %>% filter(state == st) %>% arrange(m, k)
  g <- ggplot() +
    geom_segment(data = spoke, aes(x = 0, y = 0, xend = x, yend = y), colour = "grey75", linewidth = 0.22) +
    geom_path(data = filter(circ, rr == 0.5), aes(x, y), colour = "grey60", linewidth = 0.25, linetype = "22") +
    geom_path(data = filter(circ, rr == 1), aes(x, y), colour = "grey25", linewidth = 0.3, linetype = "42") +
    geom_polygon(data = filter(d, m != "Ours"), aes(x, y, group = m, colour = m), fill = NA, linewidth = 0.4) +
    geom_point(data = filter(d, m != "Ours"), aes(x, y, colour = m), size = 0.55) +
    geom_polygon(data = filter(d, m == "Ours"), aes(x, y), fill = navy, alpha = 0.25, colour = navy, linewidth = 0.8) +
    geom_point(data = filter(d, m == "Ours"), aes(x, y), colour = navy, size = 1.1) +
    annotate("text", x = 0, y = -1.3, label = st, family = fam, size = tx(7.4), fontface = "bold") +
    scale_colour_manual(values = mcol) +
    coord_equal(xlim = c(-1.25, xr), ylim = c(-1.5, 1.3), expand = FALSE, clip = "off") + void
  if (labels) g <- g + geom_text(data = mutate(spoke, lab = c("credit", "half\ncovered", "precision", "strict\nprecision", "few false\nmarks"),
                                               hj = c(0.5, 0, 0, 1, 1)),
                                 aes(x = c(0, 0.8, 0.7, -0.74, -1.08), y = c(1.19, 1.02, -1.02, -1.04, 0.52), label = lab, hjust = hj),
                                 family = fam, size = tx(5.6), colour = "grey20", lineheight = 0.85)
  g
}
pRad <- radar("IA", labels = TRUE, xr = 2.0) + radar("KY") + radar("PA") + plot_layout(nrow = 1, widths = c(3.25, 2.5, 2.5))

## ---------- one legend ----------
lg <- data.frame(m = factor(names(mcol), levels = names(mcol)), x = c(0, 0.085, 0.185, 0.27, 0.365))
pLeg <- ggplot() +
  geom_segment(data = lg, aes(x = x, xend = x + 0.022, y = 0.5, yend = 0.5, colour = m, linewidth = m == "Ours")) +
  geom_point(data = lg, aes(x = x + 0.011, y = 0.5, colour = m, size = m == "Ours")) +
  geom_text(data = lg, aes(x = x + 0.028, y = 0.5, label = m, colour = m, fontface = ifelse(m == "Ours", "bold", "plain")), hjust = 0, family = fam, size = tx(7)) +
  annotate("segment", x = c(0.55, 0.705, 0.85), xend = c(0.55, 0.705, 0.85) + 0.022, y = 0.5, yend = 0.5, linewidth = c(1, 1, 2.2),
           colour = c(navy, gold, rose_l), lineend = "round") +
  annotate("text", x = c(0.55, 0.705, 0.85) + 0.03, y = 0.5, hjust = 0, family = fam, size = tx(7), colour = "grey15",
           label = c("confirmed curve", "potential curve", "agency curve")) +
  scale_colour_manual(values = mcol) + scale_linewidth_manual(values = c(0.45, 1)) + scale_size_manual(values = c(1, 1.9)) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") + void

## ---------- assemble ----------
arrowR <- ggplot() + annotate("segment", x = 0.1, xend = 0.9, y = 0.5, yend = 0.5, linewidth = 0.9, colour = navy,
                              arrow = arrow(length = unit(2, "mm"), type = "closed")) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) + void
pTop <- txt("Whole curves for automated vehicles from map vertices alone", 10.5, "bold", navy)
colA <- step("1", "Imperfect vertices in, whole curves out", 61) / wrap_elements(full = pProc) / step("2", "at every vertex spacing", 61) / wrap_elements(full = pLine) +
  plot_layout(heights = c(4.5, 47, 4.5, 18))
colB <- step("3", "across whole networks", 48.5) / wrap_elements(full = pNet) / txt("286 counties in three states\n164,000 miles of road", 6.8, col = "grey20", y = 0.55) +
  plot_layout(heights = c(4.5, 61, 8.5))
colC <- step("4", "ahead on 123 registered counties", 59.5) / wrap_elements(full = pHex) / wrap_elements(full = pRad) + plot_layout(heights = c(4.5, 39, 30.5))
body <- wrap_elements(full = colA) + arrowR + wrap_elements(full = colB) + arrowR + wrap_elements(full = colC) + plot_layout(widths = c(61, 3.5, 48.5, 3.5, 59.5))
fig <- pTop / body / pLeg + plot_layout(heights = c(5, 74, 4)) & theme(plot.background = element_rect(fill = "white", colour = NA))
fig <- fig + plot_annotation(theme = theme(plot.margin = margin(2, 2.5, 1.5, 2.5, "mm")))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "graphical_abstract.pdf", 180, 90)
ggsave("graphical_abstract.png", fig, width = 180, height = 90, units = "mm", dpi = 600, bg = "white")
