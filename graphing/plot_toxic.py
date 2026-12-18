# Draw the interaction network with each edge colored by the average toxicity of its answers
# Run prep_data.py and prep_toxic.py first

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from pathlib import Path

from network import (
    EDGE_COLOR, EDGE_WIDTH, NEUTRAL_NODE_COLOR, caption, draw_edges, draw_nodes, layout, load_graph, save_figure,
    select_users,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_toxic"

# Almost every score is close to 0, so a log scale is needed to tell edges apart.
# Detoxify never scores below about 0.0005, so the scale starts there.
TOXICITY_NORM = LogNorm(vmin=5e-4, vmax=1, clip=True)
TOXICITY_CMAP = LinearSegmentedColormap.from_list("toxicity", ["#84b9f3", "#257de0", "#0e3d7e"])


def read_edges(graph):
    edges = pd.read_csv(DATA_DIR / "edge_toxicity.csv")
    users = list(graph)
    return edges[edges["source"].isin(users) & edges["target"].isin(users)]


def plot_graph(graph, positions, edges):
    fig, ax = plt.subplots(figsize=(14, 10))

    scored = edges.dropna(subset=["avg_toxicity"])
    unscored = edges[edges["avg_toxicity"].isna()]
    for group, colors, style in [
        (scored, list(TOXICITY_CMAP(TOXICITY_NORM(scored["avg_toxicity"]))), "solid"),
        (unscored, EDGE_COLOR, "dashed"),
    ]:
        draw_edges(
            graph, positions, ax,
            edgelist=list(zip(group["source"], group["target"])),
            widths=list(EDGE_WIDTH * group["weight"]),
            color=colors, style=style, connectionstyle="arc3,rad=0.1",
        )
    draw_nodes(graph, positions, ax, color=NEUTRAL_NODE_COLOR)

    colorbar = fig.colorbar(ScalarMappable(TOXICITY_NORM, TOXICITY_CMAP), ax=ax, shrink=0.6, pad=0.01)
    colorbar.set_label("Average answer toxicity (log scale)")

    ax.set_title(f"User interaction network by answer toxicity ({graph.number_of_nodes()} users)", fontsize=14)
    caption(ax, "Edge color: average toxicity of the answers.  Dashed: code-only answers, not scored.  "
                "Edge width: answers.  Arrow: answerer -> asker.")
    ax.axis("off")
    save_figure(fig, DATA_DIR / "toxicity_network.png")


def main():
    print("Building graph...")
    graph = select_users(load_graph())
    edges = read_edges(graph)

    print("Average toxicity of the edges between the selected users:")
    print(edges["avg_toxicity"].describe().to_string())

    print("\nDrawing graph...")
    plot_graph(graph, layout(graph), edges)


if __name__ == "__main__":
    main()
