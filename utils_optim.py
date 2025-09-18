import torch
import matplotlib.pyplot as plt
from utils_eval import *
from graph_distances import *
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D plot)
from tqdm import tqdm

def stlb_loss(M_target, heights, Ms):
    sgw = 0.
    dim = M_target.shape[0]
    dev = M_target.device
    g0 = [M_target, torch.ones(dim).to(dev)/dim, torch.zeros((dim, 1)).to(dev)]
    for height, M in zip(heights, Ms):
        g1 = [M, height, torch.zeros((dim, 1)).to(dev)]
        sgw += calc_SFTLB(g0, g1, alpha=0., subsample_num=1, n_projections=500)
    return sgw

def tlb_loss(M_target, heights, Ms):
    sgw = 0.
    dim = M_target.shape[0]
    dev = M_target.device
    g0 = [M_target, torch.ones(dim).to(dev)/dim, torch.zeros((dim, 1)).to(dev)]
    for height, M in zip(heights, Ms):
        g1 = [M, height, torch.zeros((dim, 1)).to(dev)]
        sgw += calc_FTLB(g0, g1, alpha=0.)
    return sgw

def energy_loss(M_target, heights, Ms):
    sgw = 0.
    dim = M_target.shape[0]
    dev = M_target.device
    g0 = [M_target, torch.ones(dim).to(dev)/dim, torch.zeros((dim, 1)).to(dev)]
    for height, M in zip(heights, Ms):
        g1 = [M, height, torch.zeros((dim, 1)).to(dev)]
        sgw += calc_EnergyLB(g0, g1, alpha=0.)
    return sgw
    
def plot_point_cloud(X, labels=None, figsize=(6, 6), savepath=None):
    """
    Plot a 2D point cloud with optional labels.
    """
    X = X.detach().cpu().numpy()
    plt.figure(figsize=figsize)
    if labels is not None:
        labels = torch.as_tensor(labels).cpu().numpy()
        for label in sorted(set(labels)):
            idx = labels == label
            plt.scatter(X[idx, 0], X[idx, 1], label=str(label), alpha=0.8)
        plt.legend()
    else:
        plt.scatter(X[:, 0], X[:, 1], alpha=0.8)
        
    plt.axis('equal')        # Equal aspect ratio
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.show()

def plot_point_cloud_3d(X, labels=None, figsize=(6, 6), elev=30, azim=45, savepath=None, alpha=0.8):
    """
    Plot a 3D point cloud with optional labels and adjustable view angle.

    Parameters:
        X : torch.Tensor or np.ndarray of shape (N, 3)
        labels : optional, iterable of length N
        figsize : tuple, figure size
        elev : elevation angle in the z plane (degrees)
        azim : azimuthal angle in the x,y plane (degrees)
        savepath : optional, if given, saves the figure to this path
    """
    X = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else X

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    if labels is not None:
        labels = torch.as_tensor(labels).cpu().numpy()
        for label in sorted(set(labels)):
            idx = labels == label
            ax.scatter(X[idx, 0], X[idx, 1], X[idx, 2], label=str(label), alpha=alpha)
        ax.legend()
    else:
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], alpha=0.8)
    plt.axis('equal')
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300)
    plt.show()


def optimize_point_cloud(N, d, loss_fn, lr=1e-2, n_steps=100, verbose=False, plot_result=True, trial_num=3,
                        savepath=None, p=1.0):
    """
    Optimize a point cloud to minimize a loss on the pairwise distance matrix.

    Returns:
        X : (N, d) final point cloud
        D : (N, N) final distance matrix
        losses : list of loss values
    """
    temp_loss = 1e8
    for repeat in tqdm(range(trial_num)):
        X = torch.randn(N, d, requires_grad=True, device="cuda") #.cuda()
        X.data *= .1 #rescale to approx fit input clouds
        optimizer = torch.optim.Adam([X], lr=lr)
        losses = []
    
        for step in range(n_steps):
            optimizer.zero_grad()
            D = torch.cdist(X, X, p=p)
            loss = loss_fn(D)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if np.mean(losses[-100:]) < temp_loss:
            X_temp, D_temp, losses_temp = X.detach().clone(), D.detach().clone(), losses
            temp_loss = np.mean(losses[-100:])
    if plot_result and d == 2:
        plot_point_cloud(X_temp, savepath=savepath)

    return X_temp.detach(), D_temp.detach(), losses_temp