import netket as nk
import time
import json
import os
import numpy as np
import matplotlib.pyplot as pl

L = 16
J2 = 0.3
# E0 =  -28.56918544246714 # L=16, J2 = 0
# E0 =  -27.408672117094298 # L=16, J2 = 0.1
# E0 =  -26.308481295953527 # L=16, J2 = 0.2
# E0 =  -25.295097079505776 # L=16, J2 = 0.3
# E0 =  -23.999999999999964 # L=16, J2 = 0.5

# E0 =  -35.61754611950574 # L=20, J2 = 0
# E0 =  -31.556523523963588 # L=20, J2 = 0.3

def get_rel_E(EE, E0):
    EE = np.array(EE)
    return (EE - E0) / abs(E0)

def get_vmc_rbm(alpha,L, J2, Nmc, lr, diag_shift):
    if J2 == 0:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=1)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, sign_rule=[False]) 
    else:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=2)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, J = [1.0, J2], 
                                             sign_rule=[False, False]) 

    wf = nk.models.RBM(alpha = alpha)

    sampler = nk.sampler.MetropolisExchange(hilbert=hilbert, graph=lattice)
    vstate = nk.vqs.MCState(sampler=sampler, model=wf, n_samples=Nmc)
    optimizer = nk.optimizer.Sgd(learning_rate= lr)
    sr = nk.optimizer.SR(diag_shift=diag_shift) 

    vmc = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, preconditioner=sr, 
                variational_state=vstate)
    print('Number of parameters = ', nk.jax.tree_size(vstate.parameters))

    return vmc

def get_vmc_rbm_symm(alpha,L, J2, Nmc, lr, diag_shift):
    if J2 == 0:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=1)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, sign_rule=[False]) 
    else:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=2)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, J = [1.0, J2], 
                                             sign_rule=[False, False]) 

    # wf = nk.models.RBM(alpha = alpha)
    wf = nk.models.RBMSymm(alpha=alpha, symmetries = lattice.translation_group())


    sampler = nk.sampler.MetropolisExchange(hilbert=hilbert, graph=lattice)
    vstate = nk.vqs.MCState(sampler=sampler, model=wf, n_samples=Nmc)
    optimizer = nk.optimizer.Sgd(learning_rate= lr)
    sr = nk.optimizer.SR(diag_shift=diag_shift) 

    vmc = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, preconditioner=sr, 
                variational_state=vstate)
    print('Number of parameters = ', nk.jax.tree_size(vstate.parameters))

    return vmc

def create_fpath(L, J2, Nmc, lr, diag_shift, prename):
    base_dir = os.path.join(os.getcwd(), "data")
    dir = os.path.join(base_dir, f"L={L}")
    dir = os.path.join(dir, f"J2={J2}")
    # dir = os.path.join(dir, f"L={L}")

    os.makedirs(dir, exist_ok=True)
    base_fname = f"{prename}, Nmc={Nmc}, lr={lr}, diag_shift={diag_shift}"
    
    name, ext = os.path.splitext(base_fname)
    fname = base_fname
    filepath = os.path.join(dir, fname)
    counter = 1
    while os.path.exists(filepath+'.log'):
        print('PATH EXISTS')
        fname = f"{name}{ext}({counter})"
        filepath = os.path.join(dir, fname)
        counter += 1

    return filepath

# if J2 == 0:
#     lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=1)
#     hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
#     hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, sign_rule=[False]) 
# else:
#     lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=2)
#     hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
#     hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, J = [1.0, J2], sign_rule=[False, False]) 
# if (L <= 20):
#     print('\n GS Energy not stored - calculating ED \n')
#     evals = nk.exact.lanczos_ed(hamiltonian, compute_eigenvectors=False)
#     exact_gs_energy = evals[0]
# else:
#     # exact_gs_energy = -0.4438 * L * 4 # thermodynamic limit
#     print('\n NO GS ENERGY SPECIFIFIED (AND SYSTEM TOO LARGE)\n')

# print('The exact ground-state energy is E0 = ', exact_gs_energy)
# print('Ground state energy per site = ',exact_gs_energy/L/4 )


from typing import Any

import numpy as np

import jax
from jax import numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal

from netket.utils import HashableArray
from netket.utils.types import NNInitFunc
from netket.utils.group import PermutationGroup
from netket import nn as nknn

default_kernel_init = normal(stddev=0.01)


class RBMModPhase(nn.Module):
    r"""
    A fully connected Restricted Boltzmann Machine (RBM) with real-valued parameters.

    In this case, two RBMs are taken to parametrize, respectively, the real
    and imaginary part of the log-wave-function, as introduced in Torlai et al.,
    Nature Physics 14, 447–450(2018).

    This type of RBM has spin 1/2 hidden units and is defined by:

    .. math::

        \Psi(s_1,\dots s_N) = e^{\sum_i^N a_i s_i} \times \Pi_{j=1}^M
            \cosh \left(\sum_i^N W_{ij} s_i + b_j \right)

    for arbitrary local quantum numbers :math:`s_i`.
    """

    param_dtype: Any = np.float64
    """The dtype of the weights."""
    activation: Any = nknn.activation.log_cosh
    """The nonlinear activation function."""
    alpha: float | int = 1
    """feature density. Number of features equal to alpha * input.shape[-1]"""
    use_hidden_bias: bool = True
    """if True uses a bias in the dense layer (hidden layer bias)."""
    precision: Any = None
    """Numerical precision of the computation see :class:`jax.lax.Precision` for details."""

    kernel_init: NNInitFunc = default_kernel_init
    """Initializer for the Dense layer matrix."""
    hidden_bias_init: NNInitFunc = default_kernel_init
    """Initializer for the hidden bias."""

    @nn.compact
    def __call__(self, x):
        re = nn.Dense(
            features=int(self.alpha * x.shape[-1]),
            param_dtype=self.param_dtype,
            use_bias=self.use_hidden_bias,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
        )(x)
        re = self.activation(re)
        re = jnp.sum(re, axis=-1)

        im = nn.Dense(
            features=int(self.alpha * x.shape[-1]),
            param_dtype=self.param_dtype,
            use_bias=self.use_hidden_bias,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
        )(x)
        im = self.activation(im)
        im = jnp.sum(im, axis=-1)

        return re + 1j * im
    
class RBMModPhase_symm(nn.Module):
    r"""
    A fully connected RBM parametrizing real and imaginary parts of the log-wavefunction.
    If symmetrize=True the module returns
        y(sig) = sum_{R=0}^{N-1} psi( T_R sig )
    where T_R is the translation by R sites.
    """

    param_dtype: Any = np.float64
    activation: Any = nknn.activation.log_cosh
    alpha: float | int = 1
    use_hidden_bias: bool = True
    precision: Any = None
    kernel_init: NNInitFunc = default_kernel_init
    hidden_bias_init: NNInitFunc = default_kernel_init
    symmetrize: bool = False

    @nn.compact
    def __call__(self, x):
        x_in = jnp.asarray(x, dtype=self.param_dtype)
        n_sites = x_in.shape[-1]
        features = int(self.alpha * n_sites)

        # define shared dense layers for real and imag parts
        re_dense = nn.Dense(
            features=features,
            param_dtype=self.param_dtype,
            use_bias=self.use_hidden_bias,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
            name="re_dense",
        )
        im_dense = nn.Dense(
            features=features,
            param_dtype=self.param_dtype,
            use_bias=self.use_hidden_bias,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
            name="im_dense",
        )

        def psi_single(inp):
            r = re_dense(inp)
            r = self.activation(r)
            r = jnp.sum(r, axis=-1)

            im = im_dense(inp)
            im = self.activation(im)
            im = jnp.sum(im, axis=-1)

            return r + 1j * im

        if not self.symmetrize:
            return psi_single(x_in)

        # build rolled translations and sum psi over them
        rolled = jnp.stack([jnp.roll(x_in, -shift, axis=-1) for shift in range(n_sites)], axis=0)
        psi_shifts = jax.vmap(lambda arr: psi_single(arr), in_axes=0)(rolled)  # (n_sites, ...)
        y = jnp.sum(psi_shifts, axis=0)  # sum over R
        return y



def get_vmc_rbm_pm(alpha, L, J2, Nmc, lr, diag_shift):
    if J2 == 0:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=1)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, sign_rule=[False]) 
    else:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=2)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, J = [1.0, J2], 
                                             sign_rule=[False, False]) 

    # enable translational symmetrization by passing symmetrize=True
    wf = RBMModPhase(alpha=alpha)

    sampler = nk.sampler.MetropolisExchange(hilbert=hilbert, graph=lattice)
    vstate = nk.vqs.MCState(sampler=sampler, model=wf, n_samples=Nmc)
    optimizer = nk.optimizer.Sgd(learning_rate= lr)
    sr = nk.optimizer.SR(diag_shift=diag_shift) 

    vmc = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, preconditioner=sr, 
                variational_state=vstate)
    print('Number of parameters = ', nk.jax.tree_size(vstate.parameters))
    Mc = alpha*L
    print('Mc x (N+1) = ', Mc * (L + 1))

    return vmc

def get_vmc_rbm_pm_symm(alpha, L, J2, Nmc, lr, diag_shift):
    if J2 == 0:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=1)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, sign_rule=[False]) 
    else:
        lattice = nk.graph.Chain(length=L, pbc=True, max_neighbor_order=2)
        hilbert = nk.hilbert.Spin(s=1/2, N=lattice.n_nodes, total_sz=0)
        hamiltonian = nk.operator.Heisenberg(hilbert=hilbert, graph=lattice, J = [1.0, J2], 
                                             sign_rule=[False, False]) 

    # enable translational symmetrization by passing symmetrize=True
    wf = RBMModPhase_symm(alpha=alpha, symmetrize=True)

    sampler = nk.sampler.MetropolisExchange(hilbert=hilbert, graph=lattice)
    vstate = nk.vqs.MCState(sampler=sampler, model=wf, n_samples=Nmc)
    optimizer = nk.optimizer.Sgd(learning_rate= lr)
    sr = nk.optimizer.SR(diag_shift=diag_shift) 

    vmc = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, preconditioner=sr, 
                variational_state=vstate)
    print('Number of parameters = ', nk.jax.tree_size(vstate.parameters))
    Mc = alpha*L
    print('Mc x (N+1) = ', Mc * (L + 1))

    return vmc

###############
Nmc = int(1008*1)
lr = 0.01
diag_shift = 1e-4 

if 1:
    for alpha in [1]:
        for J2 in [0.0, 0.3]:
            for i in range(10):
                # Regular RBMpm
                prename = f'RBMpm_alpha={alpha}'
                filepath = create_fpath(L, J2, Nmc, lr, diag_shift, prename)
                vmc = get_vmc_rbm_pm(alpha, L, J2, Nmc, lr, diag_shift)

                # Symmetric RBMpm
                # prename = f'RBMpm_symm_alpha={alpha}'
                # filepath = create_fpath(L, J2, Nmc, lr, diag_shift, prename)
                # vmc = get_vmc_rbm_pm_symm(alpha, L, J2, Nmc, lr, diag_shift)

                vmc.run(out = filepath, n_iter=1000)




# E0 =  -28.56918544246714 # L=16, J2 = 0
# E0 =  -27.408672117094298 # L=16, J2 = 0.1
# E0 =  -26.308481295953527 # L=16, J2 = 0.2
# E0 =  -25.295097079505776 # L=16, J2 = 0.3

# folder = 'data//L=16//J2=0.5'
# files = sorted(
#         os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.log'))
# if not files:
#     print(f"No '{'.log'}' files found in {folder}")
#     # return


# pl.figure(figsize=(8,6))
# for fp in files:
#     data = json.load(open(fp))
#     data = json.load(open(fp))
#     EE = data["Energy"]["Mean"]["real"]
#     iters = data["Energy"]["iters"]
#     if any(x is None for x in EE):
#         print(f"Skipping {fp}: energy data contains None values")
#         continue

#     # print(EE)
#     pl.plot(iters, EE, label=fp[-8:])
#     # print(fp)
# pl.hlines(E0, 0, 1000, color='black', linestyle='--', label='Exact')
# pl.grid()
# pl.legend()
# pl.ylim(-30, 10)
# pl.show()

    