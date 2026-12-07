from itertools import combinations

from matplotlib import pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, average_precision_score, roc_auc_score

from .shared import BLUE, GREEN, ORANGE, chart_style, dataset

METHODS = ("Common neighbors", "Jaccard", "Adamic–Adar", "Degree product")


def load():
    departments = dict(np.loadtxt(dataset("email-Eu-core-department-labels.txt.gz"), dtype=int))
    directed = np.loadtxt(dataset("email-Eu-core.txt.gz"), dtype=int)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(departments))
    graph.add_edges_from((int(a), int(b)) for a, b in directed if a != b)
    assert len(departments) == 1005 and len(directed) == 25571
    return graph, departments, len(directed)


def community_diagnostics(graph, departments):
    nodes = list(graph)
    observed = [departments[node] for node in nodes]
    rng = np.random.default_rng(711)
    diagnostics = []
    for resolution in (0.5, 1, 1.5, 2):
        for seed in range(8):
            partition = nx.community.louvain_communities(graph, resolution=resolution, seed=seed)
            assignment = {node: group for group, members in enumerate(partition) for node in members}
            predicted = [assignment[node] for node in nodes]
            diagnostics.append({
                "Resolution": resolution, "Communities": len(partition),
                "Modularity (resolution 1)": nx.community.modularity(graph, partition),
                "Department AMI": adjusted_mutual_info_score(observed, predicted),
                "Permuted-label AMI": adjusted_mutual_info_score(rng.permutation(observed), predicted),
            })
    return pd.DataFrame(diagnostics)


def uniform_nonedges(graph, count, rng):
    nodes = np.array(list(graph))
    pairs = set()
    while len(pairs) < count:
        for first, second in rng.choice(nodes, size=(count, 2)):
            pair = tuple(sorted((first, second)))
            if first != second and not graph.has_edge(*pair):
                pairs.add(pair)
                if len(pairs) == count:
                    break
    return sorted(pairs)


def two_hop_nonedges(training, full_graph):
    pairs = set()
    for node in training:
        for first, second in combinations(sorted(training[node]), 2):
            if not full_graph.has_edge(first, second):
                pairs.add((first, second))
    return sorted(pairs)


def scores(graph, pairs):
    neighbors = {node: set(graph[node]) for node in graph}
    degree = {node: len(links) for node, links in neighbors.items()}
    log_degree = {node: 1 / np.log(value) for node, value in degree.items() if value > 1}
    records = []
    for first, second in pairs:
        common = neighbors[first] & neighbors[second]
        union_size = degree[first] + degree[second] - len(common)
        records.append((len(common), len(common) / union_size if union_size else 0,
                        sum(log_degree[node] for node in common), degree[first] * degree[second]))
    return np.array(records)


def link_diagnostics(graph):
    edges = sorted(tuple(sorted(pair)) for pair in graph.edges)
    size = len(edges) // 5
    records = []
    for seed in range(6):
        rng = np.random.default_rng(500 + seed)
        positions = rng.permutation(len(edges))
        positives = [edges[index] for index in positions[:size]]
        training = nx.Graph()
        training.add_nodes_from(graph)
        training.add_edges_from(edges[index] for index in positions[size:])
        candidates = two_hop_nonedges(training, graph)
        hard = [candidates[index] for index in rng.choice(len(candidates), size=size, replace=False)]
        uniform = uniform_nonedges(graph, size, rng)
        positive_scores = scores(training, positives)
        target = np.repeat([1, 0], size)
        for label, negative in [("Uniform nonedges", uniform), ("Two-hop nonedges", hard)]:
            assert not any(graph.has_edge(*pair) for pair in negative)
            estimates = np.vstack((positive_scores, scores(training, negative)))
            for column, method in enumerate(METHODS):
                records.append({"Negatives": label, "Method": method, "Split": seed,
                                "Average precision": average_precision_score(target, estimates[:, column]),
                                "ROC AUC": roc_auc_score(target, estimates[:, column])})
    return pd.DataFrame(records), size


def analyze():
    graph, departments, directed = load()
    community = community_diagnostics(graph, departments)
    link, size = link_diagnostics(graph)
    community_table = community.groupby("Resolution", as_index=False).median()
    links = link.groupby(["Negatives", "Method"], sort=False, as_index=False).agg(
        **{"Mean AP": ("Average precision", "mean"), "SD of AP": ("Average precision", "std"),
           "Mean ROC AUC": ("ROC AUC", "mean")}
    )
    summary = {"nodes": len(graph), "edges": graph.number_of_edges(), "directed": directed,
               "departments": len(set(departments.values())), "pairs": size}
    return community_table, links, community, summary


def plot_links(links):
    chart_style()
    figure, axis = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    y = np.arange(len(METHODS))
    for label, offset, color, marker in (("Uniform nonedges", -0.12, BLUE, "o"),
                                        ("Two-hop nonedges", 0.12, ORANGE, "s")):
        frame = links[links["Negatives"].eq(label)].set_index("Method").loc[list(METHODS)]
        axis.errorbar(frame["Mean AP"], y + offset, xerr=frame["SD of AP"], color=color,
                      fmt=marker, capsize=4, label=label)
    axis.axvline(0.5, ls="--", color="#526174", label="Random ranking")
    axis.set(xlabel="Average precision (mean ± one split SD)", xlim=(0.35, 1), yticks=y, yticklabels=METHODS)
    axis.invert_yaxis()
    axis.legend(fontsize=8, loc="lower right")
    axis.grid(axis="x")
    return figure


def plot_communities(community):
    chart_style()
    figure, axis = plt.subplots(figsize=(6.9, 3.5), layout="constrained")
    grouped = community.groupby("Resolution")
    x = list(grouped.groups)
    for metric, color, marker in (("Department AMI", BLUE, "o"), ("Permuted-label AMI", GREEN, "s")):
        medians, lows, highs = (grouped[metric].agg(stat) for stat in ("median", "min", "max"))
        axis.errorbar(x, medians, yerr=[medians - lows, highs - medians], fmt=marker + "-",
                      color=color, capsize=4, label=metric)
    axis.set(xlabel="Louvain resolution", ylabel="Adjusted mutual information", xticks=x)
    axis.grid(axis="y")
    axis.legend(loc="center right", fontsize=8)
    return figure
