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
SEED_NUM = 42   #usually used seed 42. on our data. you

ARROW_SIZE = 15
BASE_EDGE_WIDTH = 1
EDGE_WIDTH_PER_INTERACTION = 3#nearly always unused even if here. not many repeat interactions would appear in the data.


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
    random.seed(SEED_NUM)#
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
        BASE_EDGE_WIDTH +
        EDGE_WIDTH_PER_INTERACTION * (graph[u][v]["weight"] - 1)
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

    # Draw edges, curving opposite directions separately
    for source, target in graph.edges():
        if graph.has_edge(target, source):
            curve = 0.2 if source < target else -0.2
        else:
            curve = 0.0

        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=[(source, target)],
            width=[
                BASE_EDGE_WIDTH +
                EDGE_WIDTH_PER_INTERACTION *
                (graph[source][target]["weight"] - 1)
            ],
            edge_color="black",
            style="dotted",
            arrows=True,
            arrowsize=ARROW_SIZE,
            arrowstyle="-|>",
            connectionstyle=f"arc3,rad={curve}",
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
         DATA_DIR.parent.parent / "plots" / "user_interaction_network.png",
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
