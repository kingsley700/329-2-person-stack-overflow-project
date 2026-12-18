
# Degree and centrality measurements for the user interaction graph
# Edge direction: answerer (source) -> asker (target)

import pandas as pd
import networkx as nx
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_basic"

TOP_N = 10
BETWEENNESS_K = None  # None = exact; set e.g. 2000 to sample if too slow
SEED = 329


def build_graph():
    users = pd.read_csv(DATA_DIR / "users.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")

    graph = nx.DiGraph()
    for _, user in users.iterrows():
        graph.add_node(int(user["user_id"]), name=user["display_name"])
    for _, edge in edges.iterrows():
        graph.add_edge(int(edge["source"]), int(edge["target"]), weight=int(edge["weight"]))

    return graph


def node_metrics(graph):
    print("  degree...")
    in_deg = dict(graph.in_degree())
    out_deg = dict(graph.out_degree())
    in_wt = dict(graph.in_degree(weight="weight"))
    out_wt = dict(graph.out_degree(weight="weight"))
    in_cent = nx.in_degree_centrality(graph)
    out_cent = nx.out_degree_centrality(graph)

    print("  pagerank...")
    # reversed so rank flows from askers to the people who answer them
    pagerank = nx.pagerank(graph.reverse(copy=False), weight="weight")

    print("  hits...")
    hubs, authorities = nx.hits(graph, max_iter=5000)

    print("  betweenness...")
    betweenness = nx.betweenness_centrality(graph, k=BETWEENNESS_K, seed=SEED)

    print("  closeness...")
    closeness = nx.closeness_centrality(graph)

    rows = []
    for user in graph.nodes():
        rows.append({
            "user_id": user,
            "name": graph.nodes[user]["name"],
            "in_degree": in_deg[user],
            "out_degree": out_deg[user],
            "answers_received": in_wt[user],
            "answers_given": out_wt[user],
            "in_degree_centrality": in_cent[user],
            "out_degree_centrality": out_cent[user],
            "pagerank": pagerank[user],
            "hub_value": hubs[user],
            "authority_value": authorities[user],
            "betweenness": betweenness[user],
            "closeness": closeness[user],
        })

    return pd.DataFrame(rows)


def network_summary(graph, metrics):
    undirected = graph.to_undirected()
    weak = list(nx.weakly_connected_components(graph))
    strong = list(nx.strongly_connected_components(graph))
    largest_weak = max(weak, key=len)

    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "total_answers": int(metrics["answers_given"].sum()),
        "density": nx.density(graph),
        "isolated_nodes": nx.number_of_isolates(graph),
        "weak_components": len(weak),
        "largest_weak_component": len(largest_weak),
        "largest_weak_component_pct": len(largest_weak) / graph.number_of_nodes(),
        "strong_components": len(strong),
        "largest_strong_component": len(max(strong, key=len)),
        "reciprocity": nx.reciprocity(graph),
        "avg_in_degree": metrics["in_degree"].mean(),
        "avg_out_degree": metrics["out_degree"].mean(),
        "max_in_degree": metrics["in_degree"].max(),
        "max_out_degree": metrics["out_degree"].max(),
        "users_only_asked": int(((metrics["in_degree"] > 0) & (metrics["out_degree"] == 0)).sum()),
        "users_only_answered": int(((metrics["out_degree"] > 0) & (metrics["in_degree"] == 0)).sum()),
        "users_asked_and_answered": int(((metrics["out_degree"] > 0) & (metrics["in_degree"] > 0)).sum()),
        "avg_clustering": nx.average_clustering(undirected),
        "degree_assortativity": nx.degree_assortativity_coefficient(graph),
    }

    return pd.DataFrame(summary.items(), columns=["metric", "value"])


def top_users(metrics):
    columns = [
        "in_degree", "out_degree", "answers_received", "answers_given",
        "pagerank", "hub_value", "authority_value", "betweenness", "closeness",
    ]

    rows = []
    for col in columns:
        top = metrics.nlargest(TOP_N, col)
        for rank, (_, user) in enumerate(top.iterrows(), start=1):
            rows.append({
                "metric": col,
                "rank": rank,
                "user_id": user["user_id"],
                "name": user["name"],
                "value": user[col],
            })

    return pd.DataFrame(rows)


def main():
    print("Building graph...")
    graph = build_graph()
    print("Users:", graph.number_of_nodes())
    print("Interactions:", graph.number_of_edges())

    print("\nCalculating node metrics...")
    metrics = node_metrics(graph)

    print("Calculating network summary...")
    summary = network_summary(graph, metrics)
    top = top_users(metrics)

    metrics.to_csv(DATA_DIR / "network_metrics.csv", index=False)
    summary.to_csv(DATA_DIR / "network_summary.csv", index=False)
    top.to_csv(DATA_DIR / "top_users.csv", index=False)

    print("\nNetwork summary:")
    print(summary.to_string(index=False))

    print(f"\nTop {TOP_N} by answers given:")
    print(top[top["metric"] == "answers_given"][["rank", "name", "value"]].to_string(index=False))
    print(f"\nTop {TOP_N} by pagerank:")
    print(top[top["metric"] == "pagerank"][["rank", "name", "value"]].to_string(index=False))

    print("\nSaved network_metrics.csv, network_summary.csv, top_users.csv")


if __name__ == "__main__":
    main()
