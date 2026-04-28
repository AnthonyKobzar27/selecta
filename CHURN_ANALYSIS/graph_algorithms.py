"""
graph_algorithms.py
-------------------
Simple graph traversal and analysis algorithms.
Module for general-purpose use — feel free to append anything for future use.
"""
from __future__ import annotations
import heapq
from collections import deque
from typing import Any


def bfs(graph: dict, start: Any) -> list[Any]:
    visited = {start}
    queue = deque([start])
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph.get(node, {}):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return order


def bfs_shortest_path(graph: dict, start: Any, end: Any) -> list[Any] | None:
    if start == end:
        return [start]
    visited = {start}
    queue = deque([[start]])
    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbor in graph.get(node, {}):
            if neighbor not in visited:
                new_path = path + [neighbor]
                if neighbor == end:
                    return new_path
                visited.add(neighbor)
                queue.append(new_path)
    return None


def dfs(graph: dict, start: Any) -> list[Any]:
    visited = set()
    stack = [start]
    order = []
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for neighbor in reversed(list(graph.get(node, {}))):
            if neighbor not in visited:
                stack.append(neighbor)
    return order


def dfs_recursive(graph: dict, start: Any, visited: set | None = None) -> list[Any]:
    if visited is None:
        visited = set()
    visited.add(start)
    order = [start]
    for neighbor in graph.get(start, {}):
        if neighbor not in visited:
            order.extend(dfs_recursive(graph, neighbor, visited))
    return order


def dfs_path(graph: dict, start: Any, end: Any) -> list[Any] | None:
    stack = [[start]]
    visited = set()
    while stack:
        path = stack.pop()
        node = path[-1]
        if node == end:
            return path
        if node in visited:
            continue
        visited.add(node)
        for neighbor in graph.get(node, {}):
            if neighbor not in visited:
                stack.append(path + [neighbor])
    return None


def prims_mst(graph: dict) -> tuple[list[tuple[Any, Any, float]], float]:
    if not graph:
        raise ValueError("Graph is empty.")
    start = next(iter(graph))
    visited = {start}
    mst_edges = []
    total_weight = 0.0
    heap = [(w, start, nbr) for nbr, w in graph[start].items()]
    heapq.heapify(heap)
    while heap:
        weight, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v, weight))
        total_weight += weight
        for neighbor, w in graph.get(v, {}).items():
            if neighbor not in visited:
                heapq.heappush(heap, (w, v, neighbor))
    if len(visited) != len(graph):
        raise ValueError(
            f"Graph is disconnected — MST covers {len(visited)}/{len(graph)} nodes. "
            "Run prims_mst on each connected component separately."
        )
    return mst_edges, total_weight


def mst_to_adjacency(mst_edges: list[tuple[Any, Any, float]]) -> dict:
    adj: dict = {}
    for u, v, w in mst_edges:
        adj.setdefault(u, {})[v] = w
        adj.setdefault(v, {})[u] = w
    return adj


def connected_components(graph: dict) -> list[list[Any]]:
    unvisited = set(graph.keys())
    components = []
    while unvisited:
        start = next(iter(unvisited))
        component = bfs(graph, start)
        components.append(component)
        unvisited -= set(component)
    return components


def prims_mst_forest(graph: dict) -> tuple[list[tuple[Any, Any, float]], float]:
    all_edges: list[tuple[Any, Any, float]] = []
    total = 0.0
    for component in connected_components(graph):
        subgraph = {n: {nb: w for nb, w in graph[n].items() if nb in component}
                    for n in component}
        if len(subgraph) == 1:
            continue
        edges, w = prims_mst(subgraph)
        all_edges.extend(edges)
        total += w
    return all_edges, total
