
# Shared helpers for the user interaction graphs: loading, choosing which users to draw, and drawing them
# Edge direction: answerer (source) -> asker (target)

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import random
from pathlib import Path

BASIC_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_basic"

TARGET_NODES = 20
LAYOUT_SEED = 40 #change if graph clearly includes a root user. 40 and 410 worked fairly well for our data

TEXT_COLOR = "#191919"
CAPTION_COLOR = "#666666"
NODE_COLOR = "#257de0"
NEUTRAL_NODE_COLOR = "#cfcfcf"  # for graphs where edge color carries the meaning
EDGE_COLOR = "#9c9c9c"
BASE_NODE_SIZE = 450
NODE_SIZE_PER_ACTIVITY = 100  # node area grows linearly with activity
EDGE_WIDTH = 1.5  # per answer


def load_graph():
    users = pd.read_csv(BASIC_DIR / "users.csv").fillna({"display_name": ""})
    edges = pd.read_csv(BASIC_DIR / "edges.csv")

    graph = nx.DiGraph()

    for user in users.itertuples():
        graph.add_node(int(user.user_id), name=str(user.display_name))

    for edge in edges.itertuples():
        graph.add_edge(int(edge.source), int(edge.target), weight=int(edge.weight))

    return graph


# Randomly select connected users
def select_users(graph, size=TARGET_NODES):
    random.seed(LAYOUT_SEED)
    graph.remove_nodes_from(list(nx.isolates(graph)))

    if graph.number_of_nodes() == 0:
        return graph

    selected = {random.choice(list(graph.nodes()))}

    while len(selected) < size:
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


def layout(graph):
    return nx.spring_layout(graph, k=2, iterations=100, seed=LAYOUT_SEED, weight="weight")


def node_sizes(graph, scale=1.0):
    return [
        scale * (BASE_NODE_SIZE + NODE_SIZE_PER_ACTIVITY * graph.nodes[user]["activity"])
        for user in graph
    ]


def draw_nodes(graph, positions, ax, scale=1.0, labels=True, color=NODE_COLOR):
    nx.draw_networkx_nodes(
        graph, positions, ax=ax, node_size=node_sizes(graph, scale),
        node_color=color, edgecolors="white", linewidths=1.5,
    )

    if labels:
        names = nx.get_node_attributes(graph, "name")
        nx.draw_networkx_labels(
            graph, positions, labels=names, ax=ax, font_size=8, font_color=TEXT_COLOR,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1},
        )



def draw_edges(graph, positions, ax, edgelist, widths, color, scale=1.0, **style):
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=ax,
        edgelist=edgelist,
        width=widths,
        edge_color=color,
        node_size=node_sizes(graph, scale),
        arrowstyle=style.pop("arrowstyle", "-|>"),
        arrowsize=style.pop("arrowsize", 12),
        **style
    )


def caption(ax, text):
    ax.text(0.5, -0.02, text, transform=ax.transAxes, ha="center", fontsize=9, color=CAPTION_COLOR)


def save_figure(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("Saved", path.name)
