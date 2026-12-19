# Draw the interaction network with a separate edge for each Bloom's level of the questions answered:
# one combined graph, then one panel per level. Run prep_data.py and prep_blooms.py first

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from network import (
    EDGE_WIDTH, NEUTRAL_NODE_COLOR, caption, draw_edges, draw_nodes, layout, load_graph, save_figure, select_users,
)
from prep_blooms import DATA_DIR, LEVEL_NAMES

# Levels are ordered, so they share one blue ramp from light (Remember) to dark (Create)
LEVEL_COLORS = {0: "#9c9c9c", 1: "#84b9f3", 2: "#519ced", 3: "#257de0", 4: "#1b64be", 5: "#0f4a96", 6: "#0e3d7e"}
LEVEL_ORDER = [1, 2, 3, 4, 5, 6, 0]

CURVE_PER_LEVEL = 0.1  # edges between the same pair bend by level so they don't overlap
PANEL_SCALE = 0.35


def read_edges(graph):
    edges = pd.read_csv(DATA_DIR / "bloom_edges.csv")
    users = list(graph)
    return edges[edges["source"].isin(users) & edges["target"].isin(users)]


def draw_level(graph, positions, ax, level_edges, level, curve, scale=1.0):
    draw_edges(
        graph, positions, ax,
        edgelist=list(zip(level_edges["source"], level_edges["target"])),
        widths=list(EDGE_WIDTH * level_edges["weight"]),
        color=LEVEL_COLORS[level],
        scale=scale,
        connectionstyle=f"arc3,rad={curve}",
    )


def plot_combined(graph, positions, edges):
    fig, ax = plt.subplots(figsize=(14, 10))

    for level, level_edges in edges.groupby("bloom_level"):
        draw_level(graph, positions, ax, level_edges, level, curve=CURVE_PER_LEVEL * (level - 3))
    draw_nodes(graph, positions, ax, color=NEUTRAL_NODE_COLOR)

    present = [level for level in LEVEL_ORDER if level in set(edges["bloom_level"])]
    handles = [Line2D([], [], color=LEVEL_COLORS[level], linewidth=3, label=LEVEL_NAMES[level]) for level in present]
    ax.legend(handles=handles, title="Question level", loc="upper left", frameon=False)

    ax.set_title(f"User interaction network by Bloom's level ({graph.number_of_nodes()} users)", fontsize=14)
    caption(ax, "One edge per Bloom's level for each pair.  Edge width: answers.  Arrow: answerer -> asker.")
    ax.axis("off")
    save_figure(fig, DATA_DIR / "bloom_network.png")


def plot_by_level(graph, positions, edges):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=True, sharey=True)

    for ax, level in zip(axes.flat, LEVEL_ORDER):
        level_edges = edges[edges["bloom_level"] == level]
        draw_level(graph, positions, ax, level_edges, level, curve=CURVE_PER_LEVEL, scale=PANEL_SCALE)
        draw_nodes(graph, positions, ax, scale=PANEL_SCALE, labels=False, color=NEUTRAL_NODE_COLOR)
        answers = level_edges["weight"].sum()
        ax.set_title(f"{LEVEL_NAMES[level]} ({answers} {'answer' if answers == 1 else 'answers'})", fontsize=12)
        ax.axis("off")
    axes.flat[-1].axis("off")

    fig.suptitle("Answers between the same users, split by Bloom's level", fontsize=14)
    save_figure(fig, DATA_DIR / "bloom_network_by_level.png")


def main():
    print("Building graph...")
    graph = select_users(load_graph())
    edges = read_edges(graph)

    print("Answers per level between the selected users:")
    print(edges.groupby("bloom_name")["weight"].sum().sort_values(ascending=False).to_string())

    print("\nDrawing graphs...")
    positions = layout(graph)
    plot_combined(graph, positions, edges)
    plot_by_level(graph, positions, edges)


if __name__ == "__main__":
    main()
