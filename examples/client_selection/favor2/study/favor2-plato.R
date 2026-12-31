# Favor 2 in Plato, with Oort, AFL and random selection: five ways of dividing the data for each dataset.
# The lines are the medians of the five; page_numbers.py prints the rounds of each. Run it in this folder: Rscript favor2-plato.R.

source("theme.R")

methods <- c("Favor 2", "Oort", "AFL", "Random")
colours <- c("Favor 2" = GREEN, Oort = BLUE, AFL = GOLD, Random = BROWN)
types <- c("Favor 2" = "solid", Oort = "62", AFL = "22", Random = "7212")
widths <- c("Favor 2" = 1.1, Oort = 0.8, AFL = 0.8, Random = 0.7)
runs <- read.csv("results/favor2-plato.csv")
stopifnot(setequal(unique(runs$method), methods))
runs$method <- factor(runs$method, methods)
medians <- aggregate(accuracy ~ data + method + round, runs, median)

# The part of a line above the start of the axis. It starts on the axis, between the last point below and the first
# above. A run that falls below the axis later is drawn on the axis there.
above <- function(d, floor) {
  d <- d[order(d$round), ]
  k <- which(d$accuracy >= floor)[1]
  if (is.na(k)) return(NULL)
  if (k > 1) {
    s <- (floor - d$accuracy[k - 1]) / (d$accuracy[k] - d$accuracy[k - 1])
    start <- d[k - 1, ]
    start$round <- start$round + s
    start$accuracy <- floor
    d <- rbind(start, d[k:nrow(d), ])
  }
  d$accuracy <- pmax(d$accuracy, floor)
  d
}
titles <- c(mnist = "MNIST", fashion = "Fashion-MNIST")
floors <- c(mnist = 80, fashion = 60)
for (data in names(titles)) {
  floor <- floors[[data]]
  middle <- medians[medians$data == data, ]
  middle <- do.call(rbind, lapply(split(middle, middle$method), above, floor))
  p <- ggplot(middle, aes(round, accuracy, colour = method)) +
    geom_hline(yintercept = c(mnist = 97, fashion = 80)[[data]], linetype = "11", linewidth = 0.5) +
    geom_line(aes(linetype = method, linewidth = method)) +
    scale_colour_manual(values = colours) + scale_linetype_manual(values = types) + scale_linewidth_manual(values = widths) +
    guides(colour = guide_legend(nrow = 2)) +
    scale_x_continuous(limits = c(0, max(middle$round)), breaks = seq(0, 80, 20), expand = expansion(0)) +
    scale_y_continuous(limits = c(floor, c(mnist = 100, fashion = 90)[[data]]), breaks = seq(0, 100, 5), expand = expansion(0)) +
    labs(title = titles[[data]], x = "Round", y = "Accuracy (%)") +
    plot_theme() + theme(plot.margin = margin(2, 14, 2, 2), legend.key.width = unit(28, "pt"))
  save_plot(p, paste0("favor2-plato-", data), 360, 360)
}
