"""
Analyze 141-node network topology
"""
import pandas as pd
import numpy as np
from collections import defaultdict, deque

# Load branch data
df = pd.read_csv('data/scalability_data/branch.csv')

# Build adjacency list
adj = defaultdict(list)
for _, row in df.iterrows():
    n1, n2 = int(row['line1']), int(row['line2'])
    adj[n1].append(n2)
    adj[n2].append(n1)

# Find all nodes
all_nodes = set(adj.keys())
print(f'Total nodes: {len(all_nodes)}')
print(f'Total branches: {len(df)}')

# Find root (assume node 1)
root = 1

# BFS to find tree structure
visited = {root}
queue = deque([root])
parent = {root: None}
depth = {root: 0}
children = defaultdict(list)

while queue:
    node = queue.popleft()
    for neighbor in adj[node]:
        if neighbor not in visited:
            visited.add(neighbor)
            queue.append(neighbor)
            parent[neighbor] = node
            depth[neighbor] = depth[node] + 1
            children[node].append(neighbor)

# Find nodes with multiple children (branch points)
branch_points = [(n, len(children[n])) for n in all_nodes if len(children[n]) > 1]
branch_points.sort(key=lambda x: -x[1])

print(f'\n=== Branch Points (nodes with multiple children) ===')
for node, num_children in branch_points[:15]:
    child_list = children[node]
    if num_children > 5:
        print(f'  Node {node}: {num_children} children -> {child_list[:5]}...')
    else:
        print(f'  Node {node}: {num_children} children -> {child_list}')

# Find main feeders from root
print(f'\n=== Root Structure ===')
print(f'Root node {root} children: {children[root]}')

# Count nodes in each subtree from node 2's children
def count_subtree(node):
    count = 1
    for child in children[node]:
        count += count_subtree(child)
    return count

if 2 in children:
    print(f'\nSubtrees from node 2:')
    for child in children[2]:
        size = count_subtree(child)
        print(f'  Subtree from node {child}: {size} nodes')

# Generator locations
gen_nodes = [11, 14, 32, 52, 68, 95, 130]
print(f'\n=== Generator Locations ===')
for g in gen_nodes:
    d = depth.get(g, -1)
    p = parent.get(g, -1)
    print(f'  Generator at node {g}: depth={d}, parent={p}')

# Check max depth
max_depth = max(depth.values())
print(f'\n=== Network Depth ===')
print(f'Max network depth: {max_depth}')
deepest = [n for n, d in depth.items() if d == max_depth]
print(f'Deepest nodes: {deepest}')

# Analyze branch index vs topology
print(f'\n=== Branch Index Analysis ===')
print('Branch index vs. (from_node -> to_node):')
for i, (_, row) in enumerate(df.iterrows()):
    n1, n2 = int(row['line1']), int(row['line2'])
    d1, d2 = depth.get(n1, -1), depth.get(n2, -1)
    if i < 10 or i > 135:
        print(f'  Branch {i}: {n1} (depth {d1}) -> {n2} (depth {d2})')
    elif i == 10:
        print('  ...')

# Check if branch indices follow topological order
print(f'\n=== Key Branches ===')
# Find which branches have high power flow (connected to shallow nodes)
shallow_branches = []
for i, (_, row) in enumerate(df.iterrows()):
    n1, n2 = int(row['line1']), int(row['line2'])
    min_depth = min(depth.get(n1, 99), depth.get(n2, 99))
    if min_depth <= 3:
        shallow_branches.append((i, n1, n2, min_depth))

print('Branches connected to shallow nodes (depth <= 3):')
for branch_idx, n1, n2, d in shallow_branches[:20]:
    print(f'  Branch {branch_idx}: {n1} -> {n2}, min_depth={d}')
