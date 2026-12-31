# The charts of Favor 2 from the study's simulator: 100 devices, 10 in every round, LeNet-5, labels from a Dirichlet
# distribution with parameter 0.1. Run it in this folder: Rscript favor2-results.R. make_csv.py writes the CSV files.

source("theme.R")

methods <- c("Random", "Even mix", "Favor 2")
fills <- c(Random = PURPLE_PALE, "Even mix" = BLUE_PALE, "Favor 2" = GREEN)
patterns <- c(Random = "stripe", "Even mix" = "crosshatch", "Favor 2" = "none")
colours <- c(Random = BROWN, "Even mix" = BLUE, "Favor 2" = GREEN)
types <- c(Random = "7212", "Even mix" = "62", "Favor 2" = "solid")
widths <- c(Random = 0.7, "Even mix" = 0.7, "Favor 2" = 1.1)
titles <- c(mnist = "MNIST", fashion = "Fashion-MNIST")
line_scales <- function(keys)
  list(scale_colour_manual(values = colours, breaks = keys), scale_linetype_manual(values = types, breaks = keys),
       scale_linewidth_manual(values = widths, breaks = keys))
short <- function(x) format(round(x, 1), trim = TRUE, drop0trailing = TRUE)

# The accuracy after each round: the median of the 20 splits.
accuracy <- read.csv("results/favor2-accuracy.csv")
accuracy$method <- factor(accuracy$method, rev(methods))
floors <- c(mnist = 80, fashion = 60)
tops <- c(mnist = 100, fashion = 90)
# The part of a line above the start of the axis. It starts on the axis, between the last point below and the first above.
above <- function(d, floor) {
  k <- which(d$median >= floor)[1]
  if (k == 1) return(d)
  s <- (floor - d$median[k - 1]) / (d$median[k] - d$median[k - 1])
  start <- d[k - 1, ]
  start$round <- start$round + s
  start$median <- floor
  rbind(start, d[k:nrow(d), ])
}
for (data in names(titles)) {
  d <- accuracy[accuracy$data == data, ]
  d <- do.call(rbind, lapply(split(d, d$method), above, floors[[data]]))
  p <- ggplot(d, aes(round, median, colour = method, linetype = method, linewidth = method)) +
    geom_hline(yintercept = c(mnist = 97, fashion = 80)[[data]], linetype = "11", linewidth = 0.5) +
    geom_line() + line_scales(rev(methods)) +
    scale_x_continuous(limits = c(0, max(d$round)), breaks = seq(0, 60, 10), expand = expansion(0)) +
    scale_y_continuous(limits = c(floors[[data]], tops[[data]]), breaks = seq(0, 100, 5), expand = expansion(0)) +
    labs(title = titles[[data]], x = "Round", y = "Accuracy (%)") +
    plot_theme() + theme(plot.margin = margin(2, 14, 2, 2), legend.key.width = unit(26, "pt"))
  save_plot(p, paste0("favor2-accuracy-", data), 360, 330)
}

# The rounds to two targets: the median of the 20 splits, with a line from the lowest to the highest.
rounds <- read.csv("results/favor2-rounds.csv")
rounds$method <- factor(rounds$method, rev(methods))
for (data in names(titles)) {
  d <- rounds[rounds$data == data, ]
  targets <- sort(unique(d$target))
  s <- do.call(rbind, lapply(split(d, list(d$target, d$method)), function(x)
    data.frame(target = x$target[1], method = x$method[1], median = median(x$rounds), low = min(x$rounds), high = max(x$rounds))))
  s$target <- factor(s$target, rev(targets))
  p <- ggplot(s, aes(median, target, fill = method, pattern = method)) +
    bars(position = position_dodge(0.84), width = 0.76, orientation = "y") +
    geom_errorbar(aes(xmin = low, xmax = high), position = position_dodge(0.84), width = 0.22, linewidth = 1.2,
                  colour = CARD, orientation = "y") +
    geom_errorbar(aes(xmin = low, xmax = high), position = position_dodge(0.84), width = 0.22, linewidth = 0.35, orientation = "y") +
    value_boxes(aes(x = high, label = short(median), group = method, pattern = NULL), position = position_dodge(0.84), hjust = -0.15) +
    scale_fill_manual(values = fills, breaks = methods) + scale_pattern_manual(values = patterns, breaks = methods) +
    scale_x_continuous(limits = c(0, 50), expand = expansion(0)) +
    scale_y_discrete(labels = function(x) paste0("To\n", x, "%")) +
    labs(title = titles[[data]], x = "Rounds", y = NULL) +
    plot_theme() + theme(panel.grid.major.y = element_blank(), plot.margin = margin(2, 14, 2, 6))
  save_plot(p, paste0("favor2-rounds-", data), 360, 300)
}

# What the agent needs: how well its scores agree with the rewards, with parts of it left out.
parts <- read.csv("results/favor2-parts.csv")
forms <- c(full = "Complete", "no history" = "Without who\ntrained when", "no global model" = "Without the\nglobal model",
           "no first contact" = "Without the\nfirst contact")
parts$form <- factor(parts$form, rev(names(forms)))
for (data in names(titles)) {
  p <- ggplot(parts[parts$data == data, ], aes(correlation, form)) +
    geom_col(fill = GREEN, colour = "black", linewidth = 0.25, width = 0.7, orientation = "y") +
    value_boxes(aes(label = sprintf("%.2f", correlation)), hjust = -0.15) +
    scale_x_continuous(limits = c(0, 0.8), breaks = seq(0, 0.8, 0.2), expand = expansion(0)) +
    scale_y_discrete(labels = forms) +
    labs(title = titles[[data]], x = "Agreement with the reward", y = NULL) +
    plot_theme() + theme(panel.grid.major.y = element_blank(), plot.margin = margin(2, 14, 2, 6))
  save_plot(p, paste0("favor2-parts-", data), 360, 300)
}

# At once: how far the groups are above random ones within the round. Later: what is left of a choice after round 2.
once <- read.csv("results/favor2-once.csv")
once$method <- factor(once$method, rev(methods))
p <- ggplot(once, aes(round, gain, colour = method, linetype = method, linewidth = method)) +
  geom_line() + geom_point(aes(shape = method), size = 2, fill = CARD, stroke = 0.7) +
  line_scales(methods[3:2]) + scale_shape_manual(values = c("Even mix" = 22, "Favor 2" = 21), breaks = methods[3:2]) +
  scale_x_continuous(limits = c(0, 40), expand = expansion(0)) +
  scale_y_continuous(limits = c(0, 3), expand = expansion(0)) +
  labs(title = "In the same round", x = "Round of the choice", y = "Standard deviations") +
  plot_theme() + theme(plot.margin = margin(2, 14, 2, 2), legend.key.width = unit(30, "pt"))
save_plot(p, "favor2-once", 360, 320)
later <- read.csv("results/favor2-lasting.csv")
later$method <- factor(later$method, methods[3:2])
p <- ggplot(later, aes(rounds_later, points, fill = method, pattern = method)) +
  bars(position = position_dodge(0.8), width = 0.72) +
  scale_fill_manual(values = fills, breaks = methods[3:2]) + scale_pattern_manual(values = patterns, breaks = methods[3:2]) +
  scale_x_continuous(breaks = 1:7) +
  scale_y_continuous(limits = c(0, 1.5), breaks = seq(0, 1.5, 0.5), expand = expansion(0)) +
  labs(title = "In the rounds after it", x = "Rounds after the choice", y = "Percentage points") +
  plot_theme() + theme(panel.grid.major.x = element_blank(), panel.grid.minor.x = element_blank())
save_plot(p, "favor2-lasting", 360, 320)
