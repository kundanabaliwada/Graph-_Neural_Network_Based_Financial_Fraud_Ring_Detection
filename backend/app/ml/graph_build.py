"""Heterogeneous payment graph and the account projection used by GraphSAGE."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import pandas as pd


def build_heterogeneous_graph(transactions: pd.DataFrame) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for row in transactions.itertuples(index=False):
        src = f"account:{row.source_account}"
        dst = f"account:{row.destination_account}"
        device = f"device:{row.device_id}"
        beneficiary = f"beneficiary:{row.beneficiary_id}"
        txn = f"transaction:{row.transaction_id}"
        graph.add_node(src, node_type="account", entity_id=row.source_account)
        graph.add_node(dst, node_type="account", entity_id=row.destination_account)
        graph.add_node(device, node_type="device", entity_id=row.device_id)
        graph.add_node(beneficiary, node_type="beneficiary", entity_id=row.beneficiary_id)
        graph.add_node(
            txn,
            node_type="transaction",
            entity_id=row.transaction_id,
            amount=float(row.amount),
            timestamp=str(row.timestamp),
            channel=str(row.channel),
        )
        evidence = {
            "transaction_id": row.transaction_id,
            "amount": float(row.amount),
            "timestamp": str(row.timestamp),
        }
        graph.add_edge(src, txn, edge_type="SENT", **evidence)
        graph.add_edge(txn, dst, edge_type="RECEIVED", **evidence)
        graph.add_edge(src, device, edge_type="USED_DEVICE", **evidence)
        graph.add_edge(src, beneficiary, edge_type="LINKED_BENEFICIARY", **evidence)
        graph.add_edge(src, dst, edge_type="PARTICIPATED_IN", **evidence)
    return graph


def build_account_projection(transactions: pd.DataFrame) -> nx.Graph:
    """Homogeneous account graph for GraphSAGE message passing.

    Accounts are linked when they transact with each other or when they use the
    same device. Transaction, device, and beneficiary nodes stay in the
    heterogeneous evidence graph. Labels are never stored on this projection.
    """
    graph = nx.Graph()
    accounts = set(transactions["source_account"]).union(set(transactions["destination_account"]))
    graph.add_nodes_from(sorted(accounts))

    device_users: dict[str, set[str]] = defaultdict(set)
    for row in transactions.itertuples(index=False):
        src = row.source_account
        dst = row.destination_account
        if src != dst:
            if graph.has_edge(src, dst):
                graph[src][dst]["transfer_count"] += 1
                graph[src][dst]["transfer_amount"] += float(row.amount)
                graph[src][dst]["relations"].add("TRANSFER")
            else:
                graph.add_edge(
                    src,
                    dst,
                    transfer_count=1,
                    transfer_amount=float(row.amount),
                    relations={"TRANSFER"},
                    shared_device_count=0,
                )
        device_users[row.device_id].add(src)

    for device, users in device_users.items():
        members = sorted(users)
        if len(members) < 2 or len(members) > 25:
            # Very large device fan-out is treated as a hub and not fully meshed.
            continue
        for i, left in enumerate(members):
            for right in members[i + 1 :]:
                if graph.has_edge(left, right):
                    graph[left][right]["shared_device_count"] = graph[left][right].get("shared_device_count", 0) + 1
                    graph[left][right]["relations"].add("SHARED_DEVICE")
                else:
                    graph.add_edge(
                        left,
                        right,
                        transfer_count=0,
                        transfer_amount=0.0,
                        relations={"SHARED_DEVICE"},
                        shared_device_count=1,
                    )
                graph[left][right].setdefault("devices", set()).add(device)
    return graph


def projection_edge_index(graph: nx.Graph, account_ids: list[str]) -> list[list[int]]:
    index = {acc: i for i, acc in enumerate(account_ids)}
    sources: list[int] = []
    targets: list[int] = []
    for left, right in graph.edges():
        if left not in index or right not in index:
            continue
        i, j = index[left], index[right]
        sources.extend([i, j])
        targets.extend([j, i])
    if not sources:
        # Self-loops keep isolated accounts valid for message passing.
        sources = list(range(len(account_ids)))
        targets = list(range(len(account_ids)))
    return [sources, targets]
