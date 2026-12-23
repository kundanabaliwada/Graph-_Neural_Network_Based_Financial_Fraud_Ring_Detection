"""Suspicious-network grouping. Connectivity alone is not a fraud finding."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from app.ml.explain import connected_rings


def _cycle_count(transactions: pd.DataFrame, members: set[str]) -> int:
    graph = nx.DiGraph()
    scoped = transactions[
        transactions["source_account"].isin(members) & transactions["destination_account"].isin(members)
    ]
    for row in scoped.itertuples(index=False):
        if row.source_account != row.destination_account:
            graph.add_edge(row.source_account, row.destination_account)
    if graph.number_of_nodes() < 3:
        return 0
    try:
        return sum(1 for cycle in nx.simple_cycles(graph) if len(cycle) >= 3)
    except nx.NetworkXNoCycle:
        return 0


def describe_rings(projection: nx.Graph, flagged: set[str], transactions: pd.DataFrame) -> list[dict]:
    mapping = connected_rings(projection, flagged)
    rings = []
    for ring_id in sorted(set(mapping.values())):
        members = sorted(account for account, value in mapping.items() if value == ring_id)
        member_set = set(members)
        subgraph = projection.subgraph(members)
        inside = transactions[
            transactions["source_account"].isin(member_set) & transactions["destination_account"].isin(member_set)
        ]
        shared_devices = 0
        device_users = inside.groupby("device_id")["source_account"].nunique() if not inside.empty else pd.Series(dtype=int)
        if not device_users.empty:
            shared_devices = int((device_users > 1).sum())
        shared_beneficiaries = 0
        if not inside.empty:
            ben_users = inside.groupby("beneficiary_id")["source_account"].nunique()
            shared_beneficiaries = int((ben_users > 1).sum())
        repeated = 0
        if not inside.empty:
            pair_counts = inside.groupby(["source_account", "destination_account"]).size()
            repeated = int((pair_counts > 1).sum())
        cycles = _cycle_count(transactions, member_set)
        density = float(nx.density(subgraph)) if len(members) > 1 else 0.0
        communities = 1
        if len(members) >= 3 and subgraph.number_of_edges() > 0:
            communities = len(nx.community.louvain_communities(subgraph, seed=42))
        factors = {
            "flagged_accounts": len(members),
            "shared_devices": shared_devices,
            "shared_beneficiaries": shared_beneficiaries,
            "repeated_relationships": repeated,
            "cycles": min(cycles, 20),
            "density": round(density, 4),
            "louvain_communities": communities,
        }
        score = min(
            1.0,
            0.18 * min(len(members) / 8, 1)
            + 0.18 * min(shared_devices / 2, 1)
            + 0.14 * min(shared_beneficiaries / 2, 1)
            + 0.16 * min(repeated / 4, 1)
            + 0.16 * min(cycles / 2, 1)
            + 0.18 * density,
        )
        classification = "suspicious_network" if score >= 0.45 and len(members) >= 2 else "connected_community"
        rings.append(
            {
                "ring_id": ring_id,
                "accounts": members,
                "size": len(members),
                "risk_score": round(float(score), 4),
                "classification": classification,
                "factors": factors,
                "finding": (
                    "This group is a connected set of accounts above the review threshold. "
                    "The classification is an investigative lead, not a confirmed fraud ring."
                ),
            }
        )
    return rings
