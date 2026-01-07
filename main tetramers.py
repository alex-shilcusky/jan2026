import numpy as np
import netket as nk
import json
import matplotlib.pyplot as plt
import time

print('NetKet version:', nk.__version__)
print('Working')

# Build a custom square lattice
Lx = 4  # width
Ly = 4  # height

# Create square lattice graph
g = nk.graph.Square(length=Lx, pbc=True)  # periodic boundary conditions

# Get node positions for plotting
positions = np.array([[i % Lx, i // Lx] for i in range(g.n_nodes)])

# print('positions:', positions)  
# print('lattice edges:', list(g.edges()))

# print(g.edge_colors)
# print(g.n_edges)
# g.draw()

########
# Create custom edge list - only vertical nearest neighbors
edges = []
for x in range(Lx):
    for y in range(Ly):
        i = y * Lx + x
        # Vertical edge: connect to site above (with PBC)
        j = ((y + 1) % Ly) * Lx + x
        edges.append([i, j])

# Build custom graph from edge list
g = nk.graph.Graph(edges=edges)

# Get node positions for plotting
positions = np.array([[i % Lx, i // Lx] for i in range(g.n_nodes)])

print('Number of edges:', g.n_edges)
print('Edges:', list(g.edges()))

# Visualize
plt.figure(figsize=(6, 6))
plt.scatter(positions[:, 0], positions[:, 1], s=200, c='blue', zorder=3)

# Draw edges
for edge in g.edges():
    i, j = edge
    pos_i = positions[i]
    pos_j = positions[j]
    dx = pos_j[0] - pos_i[0]
    dy = pos_j[1] - pos_i[1]
    if abs(dy) < Ly - 1:  # don't draw wraparound edges for clarity
        plt.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], 'k-', linewidth=2, zorder=1)

# Label nodes
for i, pos in enumerate(positions):
    plt.text(pos[0], pos[1], str(i), ha='center', va='center', 
             fontsize=10, color='white', weight='bold')

plt.xlabel('x')
plt.ylabel('y')
plt.title(f'Custom Lattice: Vertical Edges Only ({Lx}x{Ly})')
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.tight_layout()
plt.show()