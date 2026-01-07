import numpy as np
from netket.graph import Lattice
import netket as nk

import matplotlib.pyplot as plt

import jax
print(jax.devices())

if 1: # 1 = create lattice, 0 = ignore
    basis = np.array([
        [4.0, 0.0],
        [0.0, 2.0],
    ])
    a1 = basis[0]
    a2 = basis[1]

    cell = np.array([
    [0,0], a1/4, a1/2, a1*3/4,  # four sites in first row
    a2/2, a2/2+a1/4, a2/2+a1/2, a2/2+a1*3/4  # four sites in second row
])
    
    edges = []
    edges += [(0,5, np.asarray([1.0,-1.0]) , 1)]
    edges += [(1,2, np.asarray([1,0]), 2)]
    edges += [(5,6,np.asarray([1,0]), 2)]
    edges += [(0,3, [-1,0], 2)]
    edges += [(4,7, [-1,0], 2)]

    edges += [(2,7,np.asarray([1,1]), 1)]
    edges += [(6,2,np.asarray([0,-1]), 0)]
    edges += [(7,3,np.asarray([0,-1]), 0)]
    edges += [(4,0,np.asarray([0,1]), 0)] 
    edges += [(5,1,np.asarray([0,1]), 0)]

    g = Lattice(basis_vectors=basis, site_offsets=cell, extent=[1,2], custom_edges=edges, pbc=False)
    # g.draw()

if 1:   # 1 = plot lattice, 0 = ignore
    positions = g.positions

    # Color mapping
    color_map = {
        0: 'purple',
        1: 'black',
        2: 'red'
    }

    node_colors = []
    pattern = ['blue', 'blue', 'red', 'red', 'red', 'red', 'blue', 'blue']
    for i in range(len(positions)):
        node_colors.append(pattern[i % 8])


    plt.figure(figsize=(10, 6))
    plt.scatter(positions[:, 0], positions[:, 1], s=300, c=node_colors, zorder=3, 
                edgecolors='black', linewidths=3.5)

    # Plot edges with colors
    for edge_data in g.edges(color=True):
        if len(edge_data) == 3:
            i, j, color_idx = edge_data
        else:
            i, j = edge_data[:2]
            color_idx = 0  # default color
        
        pos_i = positions[i]
        pos_j = positions[j]

        if i == 0 or j == 0:
            print(f'Plotting edge: {i} - {j} with color index {color_idx}')
        
        
        # Style based on color
        if color_idx == 0:  # purple - thick
            linestyle = '-'
            linewidth = 15
            alpha = 0.8
        elif color_idx == 1:  # black - thick
            linestyle = '-'
            linewidth = 15
            alpha = 0.8
        elif color_idx == 2:  # red - dotted, thin
            linestyle = 'dotted'
            linewidth = 3
            alpha = 1
        else:
            linestyle = '-'
            linewidth = 2
            alpha = 0.7

        # if color_
        
        plt.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], 
                color=color_map.get(color_idx, 'gray'),
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                zorder=1)
        
    # Label nodes
    for i, pos in enumerate(positions):
        plt.text(pos[0], pos[1], str(i), ha='center', va='center', 
                fontsize=8, color='white', weight='bold')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Custom Tetramer Lattice: Purple=0 (thick), Black=1 (thick), Red=2 (dotted)')
    plt.axis('equal')
    # plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.show()
# couplings for J9 (bond 0), J12 (bond 1), J6 (bond 2)
# J9 = purple vertical
# J4 = black slanted
# J6 = red dotted 

# bonds = ['J9', 'J4', 'J6']
# bond_colors = [0,1,2]
J = [0.357143, 1, 1/6]

# J9 = 0.357143
# J4 = 1.0
# J6 = 1/6

# J = [J9, J4, J6]


if 1:
    sigmaz = [[1, 0], [0, -1]]
    mszsz = np.kron(sigmaz, sigmaz)
    # Exchange interactions
    exchange = np.asarray([[0, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0]])
    hij = mszsz + exchange

    bond_operator = [(J[0] * hij).tolist(),
                     (J[1] * hij).tolist(),
                     (J[2] * hij).tolist(),
                    ]
    bond_color = [0, 1, 2]
    
    hi = nk.hilbert.Spin(s=0.5, total_sz=0.0, N=g.n_nodes)

    op = nk.operator.GraphOperator(
    hi, graph=g, bond_ops=bond_operator, bond_ops_colors=bond_color
)
    
alpha = 2
hilbert = hi
lattice = g
hamiltonian = op

print('Number of sites = ', g.n_nodes)

#######
evals = nk.exact.lanczos_ed(hamiltonian, compute_eigenvectors=False)
exact_gs_energy = evals[0]

print('The exact ground-state energy is E0 = ', exact_gs_energy)
print('The exact ground-state energy is E0/4 = ', exact_gs_energy/4)
print('Ground state energy per site = ',exact_gs_energy/g.n_nodes/4 )
#######

if 0: # 1 = optimize, 0 = ignore
    lr = 0.005
    diag_shift = 1e-5
    Nmc = 1024


    wf = nk.models.RBM(alpha = alpha)

    sampler = nk.sampler.MetropolisExchange(hilbert=hilbert, graph=lattice)
    vstate = nk.vqs.MCState(sampler=sampler, model=wf, n_samples=Nmc)
    optimizer = nk.optimizer.Sgd(learning_rate= lr)
    sr = nk.optimizer.SR(diag_shift=diag_shift) 

    vmc = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, preconditioner=sr, 
                variational_state=vstate)

    print('Number of parameters = ', nk.jax.tree_size(vstate.parameters))


    vmc.run(out = 'tetramer_rbm', n_iter=1000)

    import json
    data = json.load(open("tetramer_rbm.log"))

    iters = data["Energy"]["iters"]
    energy = data["Energy"]["Mean"]

    plt.figure()
    plt.plot(iters, energy, label='RBM')
    plt.ylim(-20, 10)
    plt.xlabel('Iterations')
    plt.ylabel('Energy')
    plt.title('VMC Energy Convergence for Tetramer Lattice')   
    plt.show()





#####
