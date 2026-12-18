import networkx as nx

from network import select_users


def make_graph():
    graph = nx.DiGraph()
    for user, activity in {1: 50, 2: 10, 3: 5, 4: 1, 5: 40, 6: 2}.items():
        graph.add_node(user, name=str(user), activity=activity)
    graph.add_edges_from([(2, 1), (3, 1), (3, 2), (4, 2), (5, 6)], weight=1)
    return graph


def test_selection_starts_at_most_active_user_and_prefers_well_linked_neighbours():
    selected = select_users(make_graph(), size=3)
    assert set(selected) == {1, 2, 3}


def test_selection_stays_connected_and_stops_when_component_runs_out():
    selected = select_users(make_graph(), size=10)

    assert set(selected) == {1, 2, 3, 4}
    assert nx.is_weakly_connected(selected)
