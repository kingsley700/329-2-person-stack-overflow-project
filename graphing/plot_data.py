# Draw the user interaction network for the selected users and save their network metrics
# Run prep_data.py and network_metrics.py first

import matplotlib.pyplot as plt
import pandas as pd

from network import (
    BASIC_DIR, EDGE_COLOR, EDGE_WIDTH, caption, draw_edges, draw_nodes, layout, load_graph, save_figure, select_users,
)

METRIC_COLUMNS = ["user_id", "name", "in_degree_centrality", "out_degree_centrality", "hub_value", "authority_value"]


# Metrics come from the full graph, so they describe each user's place in the whole network
def selected_metrics(graph):
    metrics = pd.read_csv(BASIC_DIR / "network_metrics.csv")
    metrics = metrics[metrics["user_id"].isin(list(graph))][METRIC_COLUMNS]
    metrics["activity"] = metrics["user_id"].map(dict(graph.nodes(data="activity")))
    return metrics.sort_values("activity", ascending=False)


def plot_graph(graph, positions):
    fig, ax = plt.subplots(figsize=(14, 10))

    edges = list(graph.edges)
    widths = [EDGE_WIDTH * graph.edges[edge]["weight"] for edge in edges]
    draw_edges(graph, positions, ax, edges, widths, EDGE_COLOR, connectionstyle="arc3,rad=0.1")
    draw_nodes(graph, positions, ax)

    ax.set_title(f"User interaction network ({graph.number_of_nodes()} users)", fontsize=14)
    caption(ax, "Node size: questions asked + answers given.  Edge width: answers.  Arrow: answerer -> asker.")
    ax.axis("off")
    save_figure(fig, BASIC_DIR / "user_interaction_network.png")


def main():
    print("Building graph...")
    graph = select_users(load_graph())
    print("Users:", graph.number_of_nodes(), "Interactions:", graph.number_of_edges())

    metrics = selected_metrics(graph)
    metrics.to_csv(BASIC_DIR / "selected_user_metrics.csv", index=False)
    print("\nSelected users:")
    print(metrics.to_string(index=False))
    print("Saved selected_user_metrics.csv")

    print("\nDrawing graph...")
    plot_graph(graph, layout(graph))


if __name__ == "__main__":
    main()
