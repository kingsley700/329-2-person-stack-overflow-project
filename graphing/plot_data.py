# Create and analyze the user interaction graph

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from network import (
    BASIC_DIR,
    load_graph,
    select_users,
    layout,
    node_sizes,
    draw_nodes,
    draw_edges
)

ARROW_SIZE = 15
BASE_EDGE_WIDTH = 1
EDGE_WIDTH_PER_INTERACTION = 3


# Calculate network measurements
def calculate_metrics(graph):
    in_degree = nx.in_degree_centrality(graph)
    out_degree = nx.out_degree_centrality(graph)

    hubs, authorities = nx.hits(graph, max_iter=5000)

    results = []

    for user in graph.nodes():
        results.append({
            "user_id": user,
            "name": graph.nodes[user]["name"],
            "in_degree_centrality": in_degree[user],
            "out_degree_centrality": out_degree[user],
            "hub_value": hubs[user],
            "authority_value": authorities[user]
        })

    return pd.DataFrame(results)


# Draw the graph
def plot_graph(graph):
    if graph.number_of_nodes() == 0:
        print("No interactions available.")
        return

    positions = layout(graph)

    edge_widths = [
        BASE_EDGE_WIDTH +
        EDGE_WIDTH_PER_INTERACTION * (graph[source][target]["weight"] - 1)
        for source, target in graph.edges()
    ]

    fig, ax = plt.subplots(figsize=(16, 12))

    draw_nodes(
        graph,
        positions,
        ax,
        color="#75AADB"
    )

    # Draw edges, curving opposite directions separately
    for source, target in graph.edges():
        if graph.has_edge(target, source):
            curve = 0.2 if source < target else -0.2
        else:
            curve = 0.0

        draw_edges(
            graph,
            positions,
            ax,
            [(source, target)],
            [
                BASE_EDGE_WIDTH +
                EDGE_WIDTH_PER_INTERACTION *
                (graph[source][target]["weight"] - 1)
            ],
            color="black",
            style="dotted",
            arrows=True,
            arrowsize=ARROW_SIZE,
            connectionstyle=f"arc3,rad={curve}",
            min_source_margin=15,
            min_target_margin=20
        )

    ax.set_title("User Interaction Network", fontsize=16)
    ax.axis("off")
    plt.tight_layout()

    path = BASIC_DIR.parent.parent / "plots" / "user_interaction_network.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Graph saved.")
    print("Users displayed:", graph.number_of_nodes())
    print("Interactions displayed:", graph.number_of_edges())


# Main
def main():
    print("Building graph...")
    graph = load_graph()

    print("\nSelecting connected users...")
    graph = select_users(graph)

    print("Selected users:", graph.number_of_nodes())
    print("Interactions:", graph.number_of_edges())

    print("\nCalculating network measurements...")
    results = calculate_metrics(graph)

    results.to_csv(BASIC_DIR / "network_metrics.csv", index=False)

    print("Saved network_metrics.csv")

    print("\nCreating graph...")
    plot_graph(graph)


if __name__ == "__main__":
    main()
