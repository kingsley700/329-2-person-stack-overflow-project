# Create and analyze the user interaction graph

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_basic"

TARGET_NODES = 20
BASE_SIZE = 500
SIZE_PER_ACTIVITY = 100
EDGE_WIDTH = 1.5


# Read the prepared data and build the graph
def build_graph():
    users = pd.read_csv(DATA_DIR / "users.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")

    graph = nx.DiGraph()

    for _, user in users.iterrows():
        graph.add_node(
            int(user["user_id"]),
            name=user["display_name"]
        )

    for _, edge in edges.iterrows():
        graph.add_edge(
            int(edge["source"]),
            int(edge["target"]),
            weight=int(edge["weight"])
        )

    return graph


# Randomly select connected users
def select_users(graph):
    connected = list(graph.nodes())

    graph.remove_nodes_from(list(nx.isolates(graph)))

    if graph.number_of_nodes() == 0:
        return graph

    selected = {random.choice(list(graph.nodes()))}

    while len(selected) < TARGET_NODES:
        candidates = set()

        for user in selected:
            candidates.update(graph.successors(user))
            candidates.update(graph.predecessors(user))

        candidates -= selected

        if not candidates:
            break

        selected.add(random.choice(list(candidates)))

    graph = graph.subgraph(selected).copy()

    # Calculate activity using only selected users
    for user in graph.nodes():
        graph.nodes[user]["activity"] = graph.degree(
            user, weight="weight"
        )

    return graph


# TODO(Vassilios): graphing/network_metrics.py also writes prepped_data_basic/network_metrics.csv
# (full graph: in/out-degree centrality, hubs, authorities, pagerank, betweenness, closeness),
# so whichever script runs last overwrites the other. Consider removing calculate_metrics and
# reading that file for the selected users instead.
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

    node_sizes = [
        BASE_SIZE + graph.nodes[u]["activity"] * SIZE_PER_ACTIVITY
        for u in graph.nodes()
    ]

    edge_widths = [
        EDGE_WIDTH * graph[u][v]["weight"] ** 0.5
        for u, v in graph.edges()
    ]

    positions = nx.spring_layout(
        graph,
        k=2,
        iterations=100,
        seed=42,
        weight="weight"
    )

    plt.figure(figsize=(16, 12))

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=node_sizes,
        node_color="#75AADB",
        edgecolors="white",
        linewidths=1.5
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        edge_color="#777777",
        alpha=0.65,
        style="dashed",
        arrows=True,
        arrowsize=25,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.12",
        min_source_margin=15,
        min_target_margin=20
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        labels={
            u: graph.nodes[u]["name"]
            for u in graph.nodes()
        },
        font_size=8,
        font_weight="bold"
    )

    plt.title("User Interaction Network", fontsize=16)
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "user_interaction_network.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("Graph saved.")
    print("Users displayed:", graph.number_of_nodes())
    print("Interactions displayed:", graph.number_of_edges())


# Main
def main():
    print("Building graph...")
    graph = build_graph()

    print("\nSelecting connected users...")
    graph = select_users(graph)

    print("Selected users:", graph.number_of_nodes())
    print("Interactions:", graph.number_of_edges())

    print("\nCalculating network measurements...")
    results = calculate_metrics(graph)

    results.to_csv(DATA_DIR / "network_metrics.csv", index=False)

    print("Saved network_metrics.csv")

    print("\nCreating graph...")
    plot_graph(graph)


if __name__ == "__main__":
    main()
