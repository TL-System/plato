# The look of the charts. Needs the packages ggplot2 and ggpattern.
suppressPackageStartupMessages({
  library(ggplot2)
  library(ggpattern)
})

FONT <- 14
BLUE <- "#6c8ebf"
BLUE_PALE <- "#aed6f1"
BROWN <- "#642d2b"
PURPLE_PALE <- "#d8bfd8"
GREEN <- "#2c6e35"
GOLD <- "#94650f"
MUTED <- "#6b6b6b"
CARD <- "#ffffff"

plot_theme <- function() {
  grid <- element_line(colour = "black", linewidth = 0.12)
  theme_linedraw() +
    theme(text = element_text(size = FONT, family = "sans"),
          axis.text = element_text(size = FONT, colour = "black"),
          axis.title = element_text(size = 15, face = "bold"),
          plot.title = element_text(size = 15, face = "bold"),
          axis.ticks = grid, panel.grid.major = grid, panel.grid.minor = grid,
          panel.border = element_rect(linewidth = 0.3),
          legend.position = "top", legend.justification = "left", legend.title = element_blank())
}

# Bars with a thin outline and a fine pattern.
bars <- function(...)
  geom_col_pattern(..., colour = "black", linewidth = 0.25, pattern_colour = MUTED, pattern_fill = MUTED,
                   pattern_alpha = 0.5, pattern_density = 0.02, pattern_size = 0.12, pattern_spacing = 0.045)

# White boxes with a thin border for the values.
value_boxes <- function(...)
  geom_label(..., fill = CARD, colour = "black", linewidth = 0.2, label.r = unit(0, "pt"),
             label.padding = unit(c(3, 4, 3, 4), "pt"), size = FONT / .pt, family = "sans")

# Writes runtime/NAME.png. Width and height are in points.
save_plot <- function(plot, name, width, height) {
  dir.create("runtime", showWarnings = FALSE)
  ggsave(file.path("runtime", paste0(name, ".png")), plot, width = width / 72, height = height / 72, dpi = 200)
}
