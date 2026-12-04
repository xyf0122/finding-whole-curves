# Fig. D.1 | Appendix D: marks on road excerpts, grid verdicts and statuses of the US roads.
# Run from this folder with R >= 4.3: Rscript figD1_appendix.R
# Packages: ggplot2 >= 3.4, patchwork >= 1.2, dplyr, tidyr. Pies are drawn as plain polygons (no pie package).
# Inputs:
#   ../data/results/figure_d1_excerpts.csv, figure_d1_excerpt_info.csv     road excerpts (a-d)
#   ../data/results/rounding.csv       grid verdicts on rounded development counties (e)
#   ../data/results/us_road_statuses.csv      status of every US road under the frozen model (f)
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)})
if (.Platform$OS.type == "unix") invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
DATA <- "../data/results/"

## ---------- style (as Figs. 1-4) ----------
navy <- "#3C5488"; rose <- "#D64566"; gold <- "#E6A532"; grey <- "#8C8C8C"
navy_l <- "#9AAAD0"; rose_l <- "#EDA9B8"; navy_t <- "#E2E7F2"
fam <- "Helvetica"
th <- theme_classic(base_size = 7, base_family = fam) +
  theme(axis.text = element_text(colour = "black", size = 6), axis.title = element_text(colour = "black", size = 6.5),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        strip.background = element_blank(), strip.text = element_text(size = 6.5, colour = "black"),
        plot.tag = element_text(face = "bold", size = 9, family = fam), plot.tag.position = c(0, 1),
        legend.position = "none", plot.margin = margin(2, 2, 2, 2, "mm"))
fs <- 5.6 / .pt
stl <- c(IA = "Iowa", KY = "Kentucky", PA = "Pennsylvania")
tierc <- c(curve = navy, potential = gold)

## ---------- a-d: plan views of hand-picked excerpts ----------
ex <- read.csv("../data/results/figure_d1_excerpts.csv", na.strings = "")
inf <- read.csv("../data/results/figure_d1_excerpt_info.csv", na.strings = "")
stopifnot(all(inf$refs_marked == inf$refs), all(inf$marks_on_refs[1:3] == inf$confirmed[1:3] + inf$potential[1:3]),
          inf$frozen[4] == "abstained:material_grid", inf$repaired[4] == "processed_S")
# wmm: panel width in mm, used to place marks a fixed distance outside the bend (confirmed 1.5 mm, potential 2.4 mm)
plan <- function(p, wmm, lab, bar_ft, tag, lab_at = "tl", bar_at = "br") {
  d <- filter(ex, panel == p)
  xr <- range(d$x); yr <- range(d$y); k <- diff(xr) / wmm
  mk <- filter(d, kind == "mark") %>%
    mutate(off = ifelse(tier == "curve", 1.5, 2.4) * k, x = x + off * nx, y = y + off * ny)
  dy0 <- min(yr[1], min(mk$y)); dy1 <- max(yr[2], max(mk$y))
  y0 <- dy0 - 6.5 * k; y1 <- dy1 + 4.5 * k  # room for the scale bar below and the label above
  bx <- if (bar_at == "br") xr[2] - c(bar_ft, 0) else xr[1] + c(0, bar_ft)
  by <- dy0 - 2.5 * k
  lx <- if (lab_at == "tl") xr[1] else xr[2]
  ggplot() +
    geom_path(data = filter(d, kind == "ref"), aes(x, y, group = gid), colour = rose_l, linewidth = 2.5, lineend = "round") +
    geom_path(data = filter(d, kind == "road"), aes(x, y), colour = "grey30", linewidth = 0.3) +
    geom_point(data = filter(d, kind == "vertex"), aes(x, y), size = 0.3, stroke = 0, colour = "black") +
    geom_path(data = mk, aes(x, y, group = interaction(gid, tier), colour = tier), linewidth = 0.8, lineend = "round") +
    annotate("segment", x = bx[1], xend = bx[2], y = by, yend = by, linewidth = 0.5) +
    annotate("text", x = mean(bx), y = by - 1 * k, label = paste(format(bar_ft, big.mark = ","), "ft"), family = fam,
             size = fs, vjust = 1) +
    annotate("text", x = lx, y = y1, label = lab, family = fam, size = 6 / .pt, fontface = "bold",
             hjust = ifelse(lab_at == "tl", 0, 1), vjust = 1) +
    scale_colour_manual(values = tierc) +
    coord_equal(xlim = xr, ylim = c(y0, y1), expand = FALSE, clip = "off") +
    labs(tag = tag) + theme_void(base_family = fam) +
    theme(legend.position = "none", plot.tag = element_text(face = "bold", size = 9, family = fam),
          plot.tag.position = c(0, 1), plot.margin = margin(6, 3, 1, 7, "mm"))
}
pA <- plan("a", 80, "Ringgold County, Iowa", 1000, "a")
pB <- plan("b", 80, "Martin County, Kentucky", 1000, "b")
pC <- plan("c", 60, "Cameron County, Pennsylvania", 500, "c", lab_at = "tr")
pD <- plan("d", 100, "Czech test road", 2000, "d", lab_at = "tr")
key <- ggplot() + xlim(0, 180) + ylim(0, 1) +
  annotate("segment", x = 4, xend = 10, y = 0.5, yend = 0.5, colour = rose_l, linewidth = 2.5, lineend = "round") +
  annotate("segment", x = 46, xend = 52, y = 0.5, yend = 0.5, colour = navy, linewidth = 0.8, lineend = "round") +
  annotate("segment", x = 80, xend = 86, y = 0.5, yend = 0.5, colour = gold, linewidth = 0.8, lineend = "round") +
  annotate("segment", x = 112, xend = 118, y = 0.5, yend = 0.5, colour = "grey30", linewidth = 0.3) +
  annotate("point", x = c(113, 115, 117), y = 0.5, size = 0.6, stroke = 0) +
  annotate("text", x = c(12.5, 54.5, 88.5, 120.5), y = 0.5, hjust = 0, family = fam, size = fs,
           label = c("reference curve", "confirmed mark", "potential mark", "centerline and vertices")) +
  theme_void() + theme(plot.margin = margin(0, 2, 0, 2, "mm"))

## ---------- pie helper (plain ggplot2 polygons; angles in turns, clockwise from 12 o'clock) ----------
wedges <- function(d, x0, y0, r0, r1) {  # d: one row per slice with columns key, share (sums to 1)
  d <- d %>% mutate(a1 = cumsum(share), a0 = a1 - share)
  bind_rows(lapply(seq_len(nrow(d)), function(i) {
    if (d$share[i] <= 0) return(NULL)
    t <- seq(d$a0[i], d$a1[i], length.out = max(3, ceiling(240 * d$share[i]) + 1)); a <- pi / 2 - 2 * pi * t
    xy <- rbind(cbind(r1 * cos(a), r1 * sin(a)), if (r0 > 0) cbind(r0 * cos(rev(a)), r0 * sin(rev(a)))
                else if (d$share[i] < 1) c(0, 0))  # a whole pie is a plain circle, with no seam
    data.frame(x = x0 + xy[, 1], y = y0 + xy[, 2], key = d$key[i], pid = paste(x0, y0, i))
  }))
}

## ---------- e: pie grid (NC pie matrix) -- grid verdicts on rounded development counties ----------
steps <- c("1mm", "1cm", "0.1m", "1m"); slab <- c("1 mm", "1 cm", "0.1 m", "1 m")
rd <- read.csv(paste0(DATA, "rounding.csv"), na.strings = c("", "NA")) %>%
  filter(kind == "county", !grepl("pooled", fixture), version %in% steps) %>%
  transmute(state = sub("^county_([A-Z]{2})_.*$", "\\1", fixture), step = match(version, steps),
            n = routes_with_grid, imm = grid_immaterial, mat = grid_material)
pooled <- rd %>% group_by(step) %>% summarise(i = sum(imm), m = sum(mat), .groups = "drop")
stopifnot(nrow(rd) == 12, all(rd$imm + rd$mat == rd$n), all(pooled$i == c(193, 495, 85, 0)), all(pooled$m == c(0, 0, 446, 521)))
rd <- rd %>% mutate(row = 4 - match(state, names(stl)))
pe <- bind_rows(lapply(seq_len(nrow(rd)), function(k) with(rd[k, ],
  wedges(data.frame(key = c("immaterial", "material"), share = c(imm, mat) / n), step, row, 0, 0.36))))
ecol <- c(immaterial = navy, material = rose)
pE <- ggplot() +
  geom_polygon(data = pe, aes(x, y, group = pid, fill = key), colour = "white", linewidth = 0.25) +
  geom_text(data = rd, aes(step, row - 0.47, label = n), family = fam, size = fs, colour = "grey25") +
  annotate("text", x = 0.45, y = 3:1, label = stl, family = fam, size = 6 / .pt, fontface = "bold", hjust = 1) +
  annotate("text", x = 1:4, y = 0.22, label = slab, family = fam, size = 6 / .pt) +
  annotate("text", x = 2.5, y = -0.06, label = "Coordinates rounded to", family = fam, size = 6.5 / .pt) +
  annotate("tile", x = c(0.95, 2.45), y = -0.42, width = 0.13, height = 0.13, fill = ecol) +
  annotate("text", x = c(1.07, 2.57), y = -0.42, label = c("grid immaterial", "grid material"), family = fam, size = fs, hjust = 0) +
  scale_fill_manual(values = ecol) +
  coord_equal(xlim = c(-0.55, 4.45), ylim = c(-0.55, 3.45), expand = FALSE, clip = "off") +
  labs(tag = "e") + theme_void(base_family = fam) +
  theme(legend.position = "none", plot.tag = element_text(face = "bold", size = 9, family = fam),
        plot.tag.position = c(0, 1), plot.margin = margin(2, 2, 2, 2, "mm"))

## ---------- f: donuts (NC multilayer pie) -- status of every US road under the frozen model ----------
grp <- function(s) ifelse(s == "processed_S", "statistical path", ifelse(s == "processed_empirical", "empirical path",
                          ifelse(grepl("^abstained", s), "not processed", NA)))
glev <- c("empirical path", "not processed", "statistical path")  # small slices start at 12 o'clock
us <- read.csv(paste0(DATA, "us_road_statuses.csv"), na.strings = c("", "NA")) %>% filter(scope %in% c("all", "state"))
tot <- us %>% filter(status == "total") %>% transmute(st = ifelse(scope == "all", "All", stl[state]), total = routes)
F <- us %>% filter(status != "total") %>% mutate(st = ifelse(scope == "all", "All", stl[state]), g = grp(status)) %>%
  group_by(st, g) %>% summarise(roads = sum(routes), .groups = "drop") %>%
  complete(st = c(stl, "All"), g = glev, fill = list(roads = 0)) %>% left_join(tot, by = "st")
chk <- function(g, v) all(F$roads[F$g == g][match(c(stl, "All"), F$st[F$g == g])] == v)
stopifnot(!anyNA(F$g), nrow(F) == 12, all(F %>% group_by(st) %>% summarise(ok = sum(roads) == first(total)) %>% pull(ok)),
          chk("statistical path", c(49895, 6781, 17097, 73773)), chk("empirical path", c(309, 0, 1, 310)),
          chk("not processed", c(16, 0, 2, 18)), tot$total[tot$st == "All"] == 74101)
pos <- data.frame(st = c(stl, "All"), x0 = c(0, 2.55, 0, 2.55), y0 = c(1.2, 1.2, 0, 0))
pf <- bind_rows(lapply(seq_len(nrow(pos)), function(k) {
  d <- F %>% filter(st == pos$st[k]) %>% mutate(key = factor(g, levels = glev)) %>% arrange(key) %>%
    transmute(key = as.character(key), share = roads / total)
  wedges(d, pos$x0[k], pos$y0[k], 0.31, 0.46) }))
fcol <- c(`statistical path` = navy, `empirical path` = gold, `not processed` = rose)
lab <- F %>% left_join(pos, by = "st") %>% mutate(line = match(g, c("statistical path", "empirical path", "not processed")),
  x = x0 + 0.6, y = y0 + 0.12 - 0.19 * (line - 1), txt = paste(format(roads, big.mark = ",", trim = TRUE), g))
ctr <- pos %>% left_join(tot, by = "st")
pF <- ggplot() +
  geom_polygon(data = pf, aes(x, y, group = pid, fill = key), colour = NA) +
  geom_text(data = ctr, aes(x0 + 0.6, y0 + 0.33, label = st), family = fam, size = 6 / .pt, fontface = "bold", hjust = 0) +
  geom_text(data = ctr, aes(x0, y0 + 0.06, label = format(total, big.mark = ",")), family = fam, size = 5.6 / .pt) +
  geom_text(data = ctr, aes(x0, y0 - 0.08, label = "roads"), family = fam, size = 5 / .pt, colour = "grey30") +
  geom_point(data = lab, aes(x, y, colour = g), shape = 15, size = 1.6) +
  geom_text(data = lab, aes(x + 0.08, y, label = txt), family = fam, size = fs, hjust = 0) +
  annotate("text", x = 1.42, y = -0.62, label = "US roads by status", family = fam, size = 6.5 / .pt) +
  scale_fill_manual(values = fcol) + scale_colour_manual(values = fcol) +
  coord_equal(xlim = c(-0.5, 4.35), ylim = c(-0.72, 1.72), expand = FALSE, clip = "off") +
  labs(tag = "f") + theme_void(base_family = fam) +
  theme(legend.position = "none", plot.tag = element_text(face = "bold", size = 9, family = fam),
        plot.tag.position = c(0, 1), plot.margin = margin(2, 2, 2, 2, "mm"))

## ---------- assemble (180 mm wide) ----------
row1 <- wrap_plots(pA, pB, nrow = 1, widths = c(1, 1))
row2 <- wrap_plots(pC, pD, nrow = 1, widths = c(70, 110))
row3 <- wrap_plots(pE, pF, nrow = 1, widths = c(1, 1.1))
fig <- wrap_plots(row1, row2, key, row3, ncol = 1, heights = c(37, 46, 5, 56))
# PDF via svglite + rsvg-convert where available: exact glyph advances (cairo_pdf with Pango rounds
# every glyph position to a whole point, which makes letter spacing uneven at small sizes)
save_pdf <- function(plot, file, width, height) {
  if (nzchar(Sys.which("rsvg-convert")) && requireNamespace("svglite", quietly = TRUE)) {
    svg <- tempfile(fileext = ".svg")
    svglite::svglite(svg, width = width / 25.4, height = height / 25.4, bg = "white", system_fonts = list(sans = fam)); print(plot); invisible(dev.off())
    stopifnot(system2("rsvg-convert", c("-f", "pdf", "-o", shQuote(file), shQuote(svg))) == 0); unlink(svg)
  } else ggsave(file, plot, width = width, height = height, units = "mm", device = cairo_pdf, family = fam)
}
save_pdf(fig, "figD1_appendix.pdf", 180, 144)
ggsave("figD1_appendix.png", fig, width = 180, height = 144, units = "mm", dpi = 300, bg = "white")
cat("done\n")
