# Fig. 1 | The method on simulated roads (schematic).
# Self-contained: every curve is generated here from simulated road geometry; no field data are read.
# Run from this folder with R >= 4.3: Rscript fig1_method.R  (packages: ggplot2 >= 3.4, patchwork, dplyr, tidyr).
# Output: fig1_method.pdf (vector, fonts embedded; svglite + rsvg-convert, else cairo_pdf) and fig1_method.png (300 dpi). On Windows set fam <- "Arial" if Helvetica is not installed.
# Style: theme_classic, black axis text, dashed reference lines, filled vs hollow markers for significant vs not.
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8"))); set.seed(20261128)

## ---------- style ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"; tint <- "#EDF0FF"
fam <- "Helvetica"
th <- theme_classic(base_size = 7, base_family = fam) +
  theme(axis.text = element_text(colour = "black", size = 6),
        axis.title = element_text(colour = "black", size = 6.5),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        axis.ticks.length = unit(0.8, "mm"),
        plot.tag = element_text(face = "bold", size = 9, family = fam),
        plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
thv <- theme_void(base_size = 7, base_family = fam) +
  theme(plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
txt <- function(...) annotate("text", family = fam, size = 6 / .pt, ...)
minus <- function(x) gsub("-", "\u2212", x, fixed = TRUE)   # true minus signs in labels
mlab <- function(x) minus(as.character(x))

## ---------- geometry ----------
# elements: type "T" tangent or "A" arc; L length (ft); R radius (ft), positive = left turn
make_road <- function(type, L, R, x0 = 0, y0 = 0, h0 = 0, ds = 2, id = 1) {
  out <- vector("list", length(type)); s <- 0; x <- x0; y <- y0; h <- h0
  for (e in seq_along(type)) {
    n <- ceiling(L[e] / ds); k <- if (type[e] == "A") 1 / R[e] else 0
    ss <- xs <- ys <- hs <- numeric(n)
    for (i in 1:n) { h <- h + k * ds / 2; x <- x + cos(h) * ds; y <- y + sin(h) * ds; h <- h + k * ds / 2
      s <- s + ds; ss[i] <- s; xs[i] <- x; ys[i] <- y; hs[i] <- h }
    out[[e]] <- data.frame(road = id, elem = e, type = type[e], k = k, s = ss, x = xs, y = ys, h = hs)
  }
  bind_rows(data.frame(road = id, elem = 1, type = type[1], k = 0, s = 0, x = x0, y = y0, h = h0), out)
}
# vertices at given stations, with white + Ornstein-Uhlenbeck lateral error
sample_road <- function(rd, st, sw = 0, sc = 0, ell = 150) {
  x <- approx(rd$s, rd$x, st)$y; y <- approx(rd$s, rd$y, st)$y; h <- approx(rd$s, rd$h, st)$y
  ou <- numeric(length(st)); if (sc > 0) { ou[1] <- rnorm(1, 0, sc)
    for (i in 2:length(st)) { a <- exp(-(st[i] - st[i - 1]) / ell); ou[i] <- a * ou[i - 1] + sqrt(1 - a^2) * rnorm(1, 0, sc) } }
  d <- rnorm(length(st), 0, sw) + ou
  data.frame(s = st, x = x - sin(h) * d, y = y + cos(h) * d, d = d)
}
dp <- function(x, y, tol) {  # Douglas-Peucker, returns kept indices
  keep <- c(1, length(x))
  rec <- function(i, j) { if (j <= i + 1) return()
    dx <- x[j] - x[i]; dy <- y[j] - y[i]; L <- sqrt(dx^2 + dy^2)
    dd <- abs(dy * x[(i + 1):(j - 1)] - dx * y[(i + 1):(j - 1)] + x[j] * y[i] - y[j] * x[i]) / L
    m <- which.max(dd); if (dd[m] > tol) { k <- i + m; keep <<- c(keep, k); rec(i, k); rec(k, j) } }
  rec(1, length(x)); sort(keep)
}

## ---------- network shared by panels a and g ----------
roads <- bind_rows(
  make_road(c("T","A","T","A","T","A","A","T","A","T","A","T","A","T","A","T","A","T"),
            c(1200, 700, 600, 700, 700, 480, 480, 800, 1100, 500, 1100, 700, 600, 500, 600, 900, 900, 1300),
            c(NA, 1200, NA, -1200, NA, -500, 500, NA, 4000, NA, -4000, NA, -900, NA, 900, NA, 9000, NA), 0, 0, 0, id = 1),
  make_road(c("T","A","T","A","T","A","T","A","T"), c(1300, 380, 700, 380, 2200, 700, 600, 700, 2000),
            c(NA, 350, NA, -350, NA, -1100, NA, 1100, NA), 300, 3300, 0, id = 2),
  make_road(c("T","A","T","A","T"), c(1200, 700, 1300, 500, 1600), c(NA, -1300, NA, 700, NA), 2900, -2900, 1.5, id = 3),
  make_road(c("T","A","T","A","T"), c(1300, 600, 1500, 800, 1500), c(NA, 900, NA, -2500, NA), 7600, -3000, 1.62, id = 4),
  make_road(c("T","A","T","A","T"), c(900, 600, 900, 600, 900), c(NA, -900, NA, 900, NA), 10200, 400, 1.5, id = 5),
  make_road(c("T","A","T","A","T"), c(1600, 900, 1200, 600, 2000), c(NA, 2000, NA, -800, NA), 300, -3300, 0.05, id = 6),
  make_road(c("T","A","T","A","T"), c(1400, 600, 1600, 500, 1600), c(NA, -700, NA, 900, NA), 11300, -3200, 1.6, id = 7),
  make_road(c("T","A","T","A","T"), c(700, 450, 600, 450, 900), c(NA, 420, NA, -420, NA), 5200, 500, 1.1, id = 8))
verts <- roads %>% group_by(road) %>% group_modify(~ { st <- seq(0, max(.x$s), by = 150); sample_road(.x, st, sw = 4, sc = 6) }) %>% ungroup()
q_cal <- 2.6                                  # 95 % conformal quantile used for the schematic intervals
arcs <- roads %>% filter(type == "A") %>% group_by(road, elem) %>%
  summarise(Delta = sum(k * 2) * 180 / pi, s0 = min(s), s1 = max(s),
            x = x[ceiling(n() / 2)], y = y[ceiling(n() / 2)], h = h[ceiling(n() / 2)], .groups = "drop") %>%
  mutate(cand = abs(Delta) >= 8, se = 3 + 60 / abs(Delta)^0.8, est = Delta + rnorm(n(), 0, 1.5),
         lo = est - q_cal * se, hi = est + q_cal * se,
         tier = case_when(!cand ~ "learned", lo > 0 | hi < 0 ~ "confirmed", TRUE ~ "potential"))
marks <- roads %>% inner_join(select(arcs, road, elem, tier, Delta, s0, s1), by = c("road", "elem"))
# refined extents of confirmed marks: ends pulled inward by a fifth of a chord (150 ft vertices)
trim <- marks %>% filter(tier == "confirmed") %>% group_by(road, elem) %>% filter(s >= min(s) + 30, s <= max(s) - 30) %>% ungroup()
ends <- trim %>% group_by(road, elem) %>% slice(c(1, n())) %>% ungroup() %>%
  mutate(x1 = x - sin(h) * 160, y1 = y + cos(h) * 160, x2 = x + sin(h) * 160, y2 = y - cos(h) * 160)
win <- list(x = c(-150, 13450), y = c(-1150, 1750))   # window shown in panel g
sc <- c(vertices = grey, b = rose, c = navy, d = navy, e = navy, f = gold)
mini <- function(stage) {
  p <- ggplot() + geom_path(data = roads, aes(x, y, group = road), colour = "grey85", linewidth = 0.9, lineend = "round")
  if (stage %in% c("vertices", "b")) p <- p + geom_point(data = verts, aes(x, y), colour = "grey45", size = 0.1)
  if (stage == "b") {
    win_b <- roads %>% group_by(road) %>% filter(type == "T", elem == 1, s <= 984) %>% ungroup()
    p <- p + geom_path(data = win_b, aes(x, y, group = road), colour = rose, linewidth = 1.3)
  }
  if (stage == "c") p <- p + geom_path(data = filter(marks, tier != "learned"),
                                       aes(x, y, group = interaction(road, elem), colour = Delta > 0), linewidth = 1.3)
  if (stage == "d") p <- p + geom_path(data = filter(marks, tier != "learned"),
                                       aes(x, y, group = interaction(road, elem), colour = tier), linewidth = 1.3)
  if (stage %in% c("e", "f")) p <- p +
      geom_path(data = filter(marks, tier == "potential"), aes(x, y, group = interaction(road, elem)), colour = gold, linewidth = 1.3) +
      geom_path(data = trim, aes(x, y, group = interaction(road, elem)), colour = navy, linewidth = 1.3) +
      geom_segment(data = ends, aes(x = x1, y = y1, xend = x2, yend = y2), linewidth = 0.3)
  if (stage == "f") p <- p +
      geom_path(data = filter(marks, tier == "learned"), aes(x, y, group = interaction(road, elem)), colour = gold, linewidth = 1.3, linetype = "22") +
      annotate("rect", xmin = win$x[1], xmax = win$x[2], ymin = win$y[1], ymax = win$y[2], fill = NA, colour = "black", linewidth = 0.25, linetype = 2) +
      annotate("text", x = win$x[2] - 250, y = win$y[1] + 250, label = "g", family = fam, fontface = "bold", size = 6 / .pt, hjust = 1, vjust = 0)
  lab <- if (stage == "vertices") "" else stage
  word <- c(vertices = "map vertices", b = "noise windows", c = "candidate bends", d = "tested bends",
            e = "ends placed", f = "learned admissions")[stage]
  p + scale_colour_manual(values = c(confirmed = navy, potential = gold, `TRUE` = navy, `FALSE` = rose)) +
    (if (lab != "") annotate("point", x = -150, y = 5000, shape = 21, size = 3.2, fill = sc[stage], colour = sc[stage])) +
    (if (lab != "") annotate("text", x = -150, y = 5000, label = lab, family = fam, fontface = "bold", size = 5.5 / .pt, colour = "white")) +
    annotate("text", x = ifelse(lab == "", -600, 650), y = 5000, label = word, family = fam, size = 5.5 / .pt, hjust = 0) +
    coord_equal(xlim = c(-700, 13500), ylim = c(-3400, 5300), expand = FALSE, clip = "off") + thv +
    theme(plot.margin = margin(1, 1, 1, 1, "mm"))
}
minis <- wrap_plots(lapply(c("vertices", "b", "c", "d", "e", "f"), mini), ncol = 3)

## ---------- workflow chart (colours as in the panels) ----------
box <- function(x0, x1, y, lab, txt, fill, line, txtcol = "black")
  list(annotate("rect", xmin = x0, xmax = x1, ymin = y - 4.2, ymax = y + 4.2, fill = fill, colour = line, linewidth = 0.4),
       if (lab != "") annotate("point", x = x0 + 4.5, y = y, shape = 21, size = 3.6, fill = line, colour = line),
       if (lab != "") annotate("text", x = x0 + 4.5, y = y, label = lab, family = fam, fontface = "bold", size = 5.5 / .pt, colour = "white"),
       annotate("text", x = x0 + ifelse(lab == "", (x1 - x0) / 2, 8.2), y = y, label = txt, family = fam, size = 5.6 / .pt,
                hjust = ifelse(lab == "", 0.5, 0), colour = txtcol))
arr <- function(x, y, xe, ye, col = "black") annotate("segment", x = x, y = y, xend = xe, yend = ye, colour = col, linewidth = 0.4,
                                                      arrow = arrow(length = unit(0.9, "mm"), type = "closed"))
rose_t <- "#F8E1E7"; navy_t <- "#E2E7F2"; gold_t <- "#FBEFD8"
pFlow <- ggplot() + xlim(0, 100) + ylim(0, 100) +
  box(18, 82, 94, "", "Map vertices of every road", "grey92", grey) +
  box(4, 96, 79, "b", "Noise and lineage fingerprint", rose_t, rose) +
  box(4, 96, 64, "c", "Heading-domain segmentation", navy_t, navy) +
  box(4, 56, 49, "d", "Calibrated bend test", navy_t, navy) +
  box(59, 100, 49, "f", "Learned admission", gold_t, gold) +
  box(4, 54, 31, "e", "Curve-end refinement", navy_t, navy) +
  box(4, 48, 12, "", "Confirmed tier", navy, navy, "white") +
  box(54, 99, 12, "", "Potential tier", gold, gold, "white") +
  arr(50, 89.8, 50, 83.2) + arr(50, 74.8, 50, 68.2) + arr(30, 59.8, 30, 53.2) + arr(80, 59.8, 80, 53.2, gold) +
  arr(20, 44.8, 20, 35.2, navy) + arr(20, 26.8, 20, 16.2, navy) +
  arr(53, 44.8, 68, 16.2, gold) + arr(82, 44.8, 82, 16.2, gold) +
  annotate("text", x = 21.5, y = 40, label = "interval excludes 0", family = fam, size = 5.3 / .pt, hjust = 0, colour = navy) +
  annotate("text", x = 62, y = 34, label = "includes 0", family = fam, size = 5.3 / .pt, hjust = 0, colour = gold, angle = -48) +
  annotate("text", x = 83.5, y = 31, label = "p ≥ 0.72", family = fam, size = 5.3 / .pt, hjust = 0, colour = gold) +
  annotate("text", x = 81.5, y = 56.5, label = "looser settings", family = fam, size = 5.3 / .pt, hjust = 0, colour = gold) +
  coord_cartesian(expand = FALSE, clip = "off") + thv + theme(plot.margin = margin(1, 1, 1, 3, "mm"))
pA <- wrap_plots(wrap_elements(full = minis) + labs(tag = "a") + thv + theme(plot.margin = margin(3, 0, 0, 0, "mm")),
                 pFlow, widths = c(2.15, 1))

## ---------- panel b: lineage and noise ----------
arc <- make_road(c("T","A","T"), c(150, 900, 150), c(NA, 700, NA))
dense <- arc[seq(1, nrow(arc), by = 1), ]
off <- c(0, -260, -520)
lin1 <- { st <- seq(0, max(arc$s), by = 100); sample_road(arc, st) } %>% mutate(lin = 1)
k2 <- dp(dense$x, dense$y, tol = 6); lin2 <- data.frame(x = dense$x[k2], y = dense$y[k2], lin = 2)
lin3 <- { st <- sort(c(0, max(arc$s), runif(14, 0, max(arc$s)))); sample_road(arc, st, sw = 7, sc = 5, ell = 120) } %>% mutate(lin = 3)
lins <- bind_rows(lin1[, c("x", "y", "lin")], lin2, lin3[, c("x", "y", "lin")]) %>% mutate(y = y + off[lin])
truth3 <- bind_rows(lapply(1:3, function(i) transmute(arc, x, y = y + off[i], lin = i)))
pB1 <- ggplot() +
  geom_path(data = truth3, aes(x, y, group = lin), colour = "grey80", linewidth = 1.4) +
  geom_path(data = lins, aes(x, y, group = lin), colour = "black", linewidth = 0.3) +
  geom_point(data = lins, aes(x, y, fill = factor(lin)), shape = 21, size = 1.1, stroke = 0.3) +
  scale_fill_manual(values = c(navy, gold, rose)) +
  txt(x = min(arc$x) - 90, y = c(0, -260, -520) + 10, label = c("sampled", "simplified", "digitized"), hjust = 1) +
  coord_equal(xlim = c(min(arc$x) - 330, max(arc$x) + 20), clip = "off") + labs(tag = "b") + thv
# offset variogram pooled over independent straight windows of a simulated digitized layer
lags <- seq(30, 600, by = 30)
wins <- lapply(1:80, function(i) sample_road(make_road("T", 1000, NA), seq(0, 1000, by = 30), sw = 2.5, sc = 4, ell = 250)$d)
gam <- sapply(lags, function(l) { k <- l / 30; mean(unlist(lapply(wins, function(d) 0.5 * (d[(k + 1):length(d)] - d[1:(length(d) - k)])^2))) })
vg <- data.frame(lag = lags, g = gam)
f_ou <- nls(g ~ a + b * (1 - exp(-lag / l)), data = vg, start = list(a = 5, b = 15, l = 200))
f_br <- lm(g ~ lag, data = vg); f_wh <- mean(gam)
gl <- seq(0, 600, by = 5)
mods <- bind_rows(data.frame(lag = gl, g = f_wh, model = "white"),
                  data.frame(lag = gl, g = predict(f_br, data.frame(lag = gl)), model = "brown"),
                  data.frame(lag = gl, g = predict(f_ou, data.frame(lag = gl)), model = "ou"))
endv <- mods %>% filter(lag == 600)
pB2 <- ggplot(vg, aes(lag, g)) +
  geom_line(data = filter(mods, model != "ou"), aes(group = model, linetype = model), colour = grey, linewidth = 0.4) +
  geom_line(data = filter(mods, model == "ou"), colour = navy, linewidth = 0.8) +
  geom_point(shape = 21, fill = "white", size = 1.1, stroke = 0.35) +
  scale_linetype_manual(values = c(white = 2, brown = 3)) +
  txt(x = 615, y = endv$g[endv$model == "white"] - 0.6, label = "white", hjust = 0, colour = grey) +
  txt(x = 615, y = endv$g[endv$model == "brown"] + 0.6, label = "Brownian", hjust = 0, colour = grey) +
  txt(x = 615, y = endv$g[endv$model == "ou"] - 1.1, label = "OU", hjust = 0, colour = navy) +
  scale_x_continuous(limits = c(0, 760), breaks = c(0, 200, 400, 600)) +
  labs(x = "Lag along road (ft)", y = expression("Semivariance (ft"^2*")")) + th
pB <- wrap_elements(full = pB1 / pB2 + plot_layout(heights = c(1.05, 1)))

## ---------- panel c: heading-domain segmentation ----------
rc <- make_road(c("T","A","T","A","A","T"), c(500, 700, 400, 450, 450, 500), c(NA, 2000, NA, 1300, -1300, NA))
kn <- c(500, 1200, 1600, 2050, 2500)
stc <- seq(0, max(rc$s), by = 66); vc <- sample_road(rc, stc, sw = 3, sc = 2, ell = 150)
ch <- vc %>% mutate(xn = lead(x), yn = lead(y), c = sqrt((xn - x)^2 + (yn - y)^2),
                    th = atan2(yn - y, xn - x), sm = (s + lead(s)) / 2) %>% filter(!is.na(xn)) %>%
  mutate(th = th * 180 / pi, sd = sqrt(2 * 3^2 / c^2 + 2 * (2^2 / 150) / c) * 180 / pi)
basis <- sapply(kn, function(k) pmax(ch$sm - k, 0))
fit <- lm(ch$th ~ ch$sm + basis, weights = 1 / ch$sd^2)
grid_s <- seq(0, max(rc$s), by = 5)
fc <- data.frame(s = grid_s, f = as.vector(cbind(1, grid_s, sapply(kn, function(k) pmax(grid_s - k, 0))) %*% coef(fit)))
# the road drawn along its station: lateral position about the chord joining its ends
ang <- atan2(tail(rc$y, 1) - rc$y[1], tail(rc$x, 1) - rc$x[1])
lat <- function(x, y) -sin(ang) * x + cos(ang) * y
seg <- rc %>% mutate(v = lat(x, y), part = case_when(s <= 500 | (s > 1200 & s <= 1600) | s > 2500 ~ "T", s > 2050 ~ "R", TRUE ~ "L"))
vv <- vc %>% mutate(v = lat(x, y))
knp <- data.frame(n = 1:5, s = kn, v = approx(seg$s, seg$v, kn)$y)
xs <- scale_x_continuous(limits = c(-40, 3040), expand = c(0, 0))
pCr <- ggplot() +
  geom_vline(xintercept = kn, linetype = 2, linewidth = 0.25, colour = grey) +
  geom_path(data = seg, aes(s, v, colour = part, group = 1), linewidth = 2.2, lineend = "round") +
  geom_path(data = vv, aes(s, v), linewidth = 0.25) + geom_point(data = vv, aes(s, v), size = 0.35) +
  geom_point(data = knp, aes(s, v), shape = 21, fill = "white", size = 3.3, stroke = 0.4) +
  geom_text(data = knp, aes(s, v, label = n), family = fam, size = 5.5 / .pt) +
  scale_colour_manual(values = c(T = "grey80", L = navy, R = rose)) + xs +
  scale_y_continuous(expand = expansion(mult = 0.25)) +
  labs(tag = "c") + thv + theme(plot.margin = margin(2, 2, 0, 2, "mm"))
pCp <- ggplot() +
  annotate("rect", xmin = 500, xmax = 1200, ymin = -Inf, ymax = Inf, fill = navy, alpha = 0.10) +
  annotate("rect", xmin = 1600, xmax = 2050, ymin = -Inf, ymax = Inf, fill = navy, alpha = 0.10) +
  annotate("rect", xmin = 2050, xmax = 2500, ymin = -Inf, ymax = Inf, fill = rose, alpha = 0.10) +
  geom_vline(xintercept = kn, linetype = 2, linewidth = 0.25, colour = grey) +
  geom_errorbar(data = ch, aes(x = sm, ymin = th - 1.96 * sd, ymax = th + 1.96 * sd), width = 0, colour = "grey60", linewidth = 0.3) +
  geom_point(data = ch, aes(sm, th), shape = 21, fill = "white", size = 1.0, stroke = 0.35) +
  geom_line(data = fc, aes(s, f), colour = "black", linewidth = 0.6) +
  txt(x = 850, y = 52, label = "left", colour = navy) + txt(x = 1825, y = 52, label = "left", colour = navy) +
  txt(x = 2275, y = 52, label = "right", colour = rose) + xs +
  labs(x = "Station (ft)", y = "Heading θ (°)") + th + theme(plot.margin = margin(0, 2, 2, 2, "mm"))
pC <- wrap_elements(full = pCr / pCp + plot_layout(heights = c(0.42, 1)))

## ---------- panel d: calibrated bend test ----------
r <- abs(rnorm(2244)) * 1.35
q <- sort(r)[ceiling((length(r) + 1) * 0.95)]
pD1 <- ggplot(data.frame(r), aes(r)) +
  geom_histogram(binwidth = 0.2, boundary = 0, fill = "grey80", colour = "white", linewidth = 0.2) +
  geom_vline(xintercept = q, linetype = 2, linewidth = 0.4, colour = navy) +
  txt(x = q + 0.15, y = Inf, label = "q", vjust = 1.5, hjust = 0, colour = navy, fontface = "italic") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(x = expression("Score "*italic(r)), y = "Bends") + th
bends <- data.frame(id = 8:1, est = c(38, 21, -27, 9, -6, 14, 3.5, -11), se = c(3.2, 4.1, 3.6, 3.9, 3.4, 4.6, 2.8, 3.1)) %>%
  mutate(lo = est - q * se, hi = est + q * se, tier = ifelse(lo > 0 | hi < 0, "confirmed", "potential"))
pD2 <- ggplot(bends, aes(est, id)) +
  geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
  geom_segment(aes(x = lo, xend = hi, yend = id, colour = tier), linewidth = 0.6) +
  geom_point(aes(fill = tier, colour = tier), shape = 21, size = 1.9, stroke = 0.6) +
  scale_colour_manual(values = c(confirmed = navy, potential = gold)) +
  scale_fill_manual(values = c(confirmed = navy, potential = "white")) +
  txt(x = -38, y = 8.6, label = "confirmed", colour = navy, hjust = 0) + txt(x = -38, y = 7.9, label = "potential", colour = gold, hjust = 0) +
  scale_y_continuous(breaks = NULL) + scale_x_continuous(labels = mlab) +
  labs(x = "Deflection \u0394 (\u00b0)", y = NULL) + th + theme(axis.line.y = element_blank())
pD <- wrap_elements(full = (pD1 + labs(tag = "d")) | pD2)

## ---------- panel e: ends at a reverse curve ----------
re <- make_road(c("T","A","A","T"), c(500, 520, 520, 500), c(NA, 600, -600, NA), 0, 0, 0)
ends <- c(PC = 500, RP = 1020, PT = 1540)
pt_at <- function(s0) data.frame(s = s0, x = approx(re$s, re$x, s0)$y, y = approx(re$s, re$y, s0)$y, h = approx(re$s, re$h, s0)$y)
offset_path <- function(s1, s2, d) { p <- pt_at(seq(s1, s2, by = 5)); transform(p, x = x - sin(h) * d, y = y + cos(h) * d) }
ve <- sample_road(re, seq(0, max(re$s), by = 80), sw = 2, sc = 2)
raw1 <- offset_path(430, 1110, 95); raw2 <- offset_path(930, 1610, -95)
cor1 <- offset_path(500, 1020, 55); cor2 <- offset_path(1020, 1540, -55)
tk <- pt_at(ends) %>% mutate(x1 = x - sin(h) * 130, y1 = y + cos(h) * 130, x2 = x + sin(h) * 130, y2 = y - cos(h) * 130)
pE <- ggplot() +
  geom_path(data = re, aes(x, y), colour = "grey80", linewidth = 2) +
  geom_path(data = ve, aes(x, y), colour = grey, linewidth = 0.25) + geom_point(data = ve, aes(x, y), colour = grey, size = 0.4) +
  geom_segment(data = tk, aes(x = x1, y = y1, xend = x2, yend = y2), linewidth = 0.3) +
  geom_text(data = tk, aes(x = x2, y = y2 - 45, label = names(ends)), family = fam, size = 6 / .pt) +
  geom_path(data = raw1, aes(x, y), colour = navy, linewidth = 0.5, linetype = 2) +
  geom_path(data = raw2, aes(x, y), colour = rose, linewidth = 0.5, linetype = 2) +
  geom_path(data = cor1, aes(x, y), colour = navy, linewidth = 1.3) +
  geom_path(data = cor2, aes(x, y), colour = rose, linewidth = 1.3) +
  annotate("segment", x = -60, xend = 60, y = 560, yend = 560, colour = "black", linewidth = 0.5, linetype = 2) +
  txt(x = 90, y = 560, label = "raw marks", hjust = 0) +
  annotate("segment", x = -60, xend = 60, y = 480, yend = 480, colour = "black", linewidth = 1.3) +
  txt(x = 90, y = 480, label = "corrected marks", hjust = 0) +
  coord_equal(clip = "off") + labs(tag = "e") + thv

## ---------- panel f: learned admission ----------
cand <- data.frame(z = c(runif(55, -2.5, 3), runif(25, 0.5, 3))) %>%
  mutate(p_raw = plogis(1.6 * z - 0.6 + rnorm(n(), 0, 0.7)))
iso <- isoreg(cand$z, cand$p_raw); cf <- data.frame(z = sort(cand$z), p = iso$yf)
cand$p <- approx(cf$z, cf$p, cand$z, ties = "ordered", rule = 2)$y
cand$adm <- cand$p >= 0.72
pF <- ggplot() +
  geom_hline(yintercept = 0.72, linetype = 2, linewidth = 0.3) +
  geom_step(data = cf, aes(z, p), colour = "black", linewidth = 0.5) +
  geom_point(data = cand, aes(z, p, fill = adm, colour = adm), shape = 21, size = 1.2, stroke = 0.35,
             position = position_jitter(height = 0.015, width = 0, seed = 1)) +
  scale_fill_manual(values = c(`TRUE` = gold, `FALSE` = "white")) +
  scale_colour_manual(values = c(`TRUE` = gold, `FALSE` = grey)) +
  txt(x = -2.4, y = 0.76, label = "threshold 0.72", hjust = 0) +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) + scale_x_continuous(labels = mlab) +
  labs(x = "Calibrated clearance", y = "Probability of a curve") + th
folds <- expand.grid(county = 1:9, fold = 1:5) %>% mutate(held = ((county - 1) %% 5 + 1) == fold)
inset_f <- ggplot(folds, aes(county, fold, fill = held)) + geom_tile(colour = "white", linewidth = 0.3) +
  scale_fill_manual(values = c(`TRUE` = gold, `FALSE` = "grey85")) + coord_equal() + theme_void() + theme(legend.position = "none")
pF <- pF + labs(tag = "f") + inset_element(inset_f, 0.52, 0.04, 0.98, 0.34, align_to = "panel")

## ---------- panel g: the two tiers, each curve labelled with the rule that placed it ----------
inwin <- function(d) d %>% filter(x >= win$x[1], x <= win$x[2], y >= win$y[1], y <= win$y[2])
lab_g <- arcs %>% inwin() %>% filter(road == 1) %>% arrange(x) %>%
  mutate(side = ifelse(row_number() %% 2 == 1, 1, -1), lx = x, ly = y + side * 560,
         n = row_number(),
         label = ifelse(tier == "learned", sprintf("(%d) p = 0.81", n),
                        minus(sprintf("(%d) %d° [%d, %d]", n, round(est), round(lo), round(hi)))))
# the inventory record of each labelled curve: turn, radius and length (estimated), tier
recs <- lab_g %>% mutate(R = round((s1 - s0) / (abs(Delta) * pi / 180) * exp(rnorm(n(), 0, 0.03)), -1),
                         L = (s1 - s0) - ifelse(tier == "confirmed", 60, 0),
                         L = round(L, -1), turn = ifelse(Delta > 0, "left", "right"),
                         tier_txt = ifelse(tier == "learned", "potential*", tier))
pG <- ggplot() +
  geom_path(data = roads, aes(x, y, group = road), colour = "grey85", linewidth = 1.6, lineend = "round") +
  geom_path(data = filter(marks, tier == "potential"), aes(x, y, group = interaction(road, elem)), colour = gold, linewidth = 2) +
  geom_path(data = filter(marks, tier == "learned"), aes(x, y, group = interaction(road, elem)), colour = gold, linewidth = 2, linetype = "22") +
  geom_path(data = trim, aes(x, y, group = interaction(road, elem)), colour = navy, linewidth = 2) +
  geom_segment(data = lab_g, aes(x = x, y = y + side * 90, xend = lx, yend = ly - side * 120), linewidth = 0.2, colour = grey) +
  geom_label(data = lab_g, aes(lx, ly, label = label, colour = tier), family = fam, size = 5.6 / .pt,
             fill = "white", label.size = 0, label.padding = unit(0.25, "mm")) +
  scale_colour_manual(values = c(confirmed = navy, potential = gold, learned = gold)) +
  coord_equal(xlim = win$x, ylim = win$y, expand = FALSE, clip = "on") +
  labs(tag = "g") + thv + theme(plot.margin = margin(2, 2, 0, 2, "mm"))
pGkey <- ggplot() + xlim(0, 100) + ylim(0, 1) +
  annotate("segment", x = 2, xend = 5, y = 0.5, yend = 0.5, colour = navy, linewidth = 2) +
  txt(x = 6, y = 0.5, label = "confirmed: 95 % interval of deflection \u0394 excludes 0", hjust = 0) +
  annotate("segment", x = 42, xend = 45, y = 0.5, yend = 0.5, colour = gold, linewidth = 2) +
  txt(x = 46, y = 0.5, label = "potential: interval includes 0", hjust = 0) +
  annotate("segment", x = 68, xend = 71, y = 0.5, yend = 0.5, colour = gold, linewidth = 2, linetype = "22") +
  txt(x = 72, y = 0.5, label = "potential*: learned probability p \u2265 0.72", hjust = 0) +
  coord_cartesian(expand = FALSE) + thv + theme(plot.margin = margin(0, 2, 1, 2, "mm"))
cols <- c(n = 3, turn = 10, R = 46, L = 66, tier = 72)
tab <- recs %>% mutate(row = n + 0.12)   # body rows sit clear of the rule under the header
pGt <- ggplot() + xlim(0, 100) + scale_y_reverse(limits = c(nrow(tab) + 0.85, -1.0)) +
  annotate("segment", x = 0, xend = 100, y = c(-0.75, 0.5, nrow(tab) + 0.65), yend = c(-0.75, 0.5, nrow(tab) + 0.65),
           linewidth = c(0.4, 0.25, 0.4)) +
  annotate("text", x = cols, y = 0, label = c("#", "Turn", "R (ft)", "L (ft)", "Tier"), family = fam,
           fontface = "bold", size = 5.3 / .pt, hjust = c(0.5, 0, 1, 1, 0)) +
  geom_text(data = tab, aes(cols["n"], row, label = n), family = fam, size = 5.3 / .pt) +
  geom_text(data = tab, aes(cols["turn"], row, label = turn), family = fam, size = 5.3 / .pt, hjust = 0) +
  geom_text(data = tab, aes(cols["R"], row, label = format(R, big.mark = ",")), family = fam, size = 5.3 / .pt, hjust = 1) +
  geom_text(data = tab, aes(cols["L"], row, label = format(L, big.mark = ",")), family = fam, size = 5.3 / .pt, hjust = 1) +
  geom_text(data = tab, aes(cols["tier"], row, label = tier_txt, colour = tier), family = fam, size = 5.3 / .pt, hjust = 0) +
  scale_colour_manual(values = c(confirmed = navy, potential = gold, learned = gold)) +
  thv + theme(plot.margin = margin(2, 2, 0, 3, "mm"))
gtop <- pG + pGt + plot_layout(widths = c(2.75, 1.25))
pG <- wrap_elements(full = wrap_plots(wrap_elements(full = gtop), pGkey, ncol = 1, heights = c(1, 0.13)))

## ---------- assemble (180 x 188 mm, leaving room for the caption on the page) ----------
row2 <- wrap_plots(pC, pB, widths = c(2.05, 1))
row3 <- wrap_plots(pD, pE, pF, widths = c(1.15, 1, 0.95))
fig <- wrap_plots(pA, row2, row3, pG, ncol = 1, heights = c(58, 48, 36, 39))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "fig1_method.pdf", 180, 188)
ggsave("fig1_method.png", fig, width = 180, height = 188, units = "mm", dpi = 300, bg = "white")
cat("done\n")
