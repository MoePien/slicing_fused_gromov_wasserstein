# Copied from: https://github.com/Gorgotha/LGW/tree/master

import numpy as np #numpy==1.21.4
from sklearn.manifold import MDS #scipy==1.7.2
import cv2
import matplotlib.pyplot as plt
import ot
from ot.gromov import gwloss,init_matrix, gwggrad
from ot.optim import cg
from tqdm.notebook import trange,tqdm
from PIL import Image
from importlib import reload
import networkx as nx
import time
from utils import *
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.colorbar
import sklearn
from scipy.spatial import cKDTree



def posns_n_nis_d(posns, heights):
    '''
    Given a positions and heights array, figure out (and make security checks for) the number of measures, number
    of support points array and dimension. Also modify posns to array, if given only one array for all measures.
    '''
    # if given a list, we assume that we are given multiple measures and the length of the list is
    # the number of measures
    if isinstance(posns, list):
        n = len(posns)
        assert len(heights) == n, "heights needs have same length as pos (equal number of measures)"
    # if given a 2d-array and a list of of height arrays, we assume that we are given a number of measures,
    # which are all supported on the same posns-array, so the number of measures n is len(heights)
    elif isinstance(posns, np.ndarray) and posns.ndim == 2 and (isinstance(heights, list) \
                                                                or (isinstance(heights,
                                                                               np.ndarray) and heights.ndim == 2)):
        n = len(heights)
        posns = [posns] * n
    # if given a 2d-array and a 1d-array of heights, assume that we are given only one measure
    elif isinstance(posns, np.ndarray) and posns.ndim == 2 and isinstance(heights, np.ndarray) and heights.ndim == 1:
        n = 1
        posns = [posns]
        heights = heights[None, :]
    else:
        raise ValueError("cannot see what the number of measures is")
    assert n >= 1, "at least one measure needs to be given"
    assert all([pos.ndim == 2 for pos in posns]), "position arrays need to be two-dimenional"
    nis = np.array([pos.shape[0] for pos in posns])  # number of support points for all measures
    d = posns[0].shape[1]
    return posns, heights, n, nis, d
    
def scatter_atomic(posns, heights, n_plots_per_col=2, scale=5, invert=False, disk_size=6000 / 5, xmarkers=True,
                   xmarker_posns=None, axis_off=False, margin_fac=0.2, savepath=None, cmaps=None):
    '''
    Produce scatter plots for given

    posns: list of length n of position-arrays of shape (n_i, d), where n_i is the number of atoms in measure i
    heights: array of shape (n, n_i), where n is the total number of measures
    '''
    posns, heights, n, nis, d = posns_n_nis_d(posns, heights)
    n_plots = n
    n_rows = np.ceil(n_plots / n_plots_per_col).astype(int)
    n_cols = min(n_plots_per_col, n_plots)
    figsize = (scale * n_cols, scale * n_rows)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)

    xmin, xmax, ymin, ymax = min([pos[:, 0].min() for pos in posns]), max([pos[:, 0].max() for pos in posns]), min(
        [pos[:, 1].min() for pos in posns]), max([pos[:, 1].max() for pos in posns])

    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_plots_per_col + j
            if idx >= n_plots or axis_off:
                ax[i, j].axis('off')
                if idx >= n_plots:
                    continue
            pos = posns[idx]
            height = heights[idx]

            # set plot dimensions
            xmargin = margin_fac * (xmax - xmin)
            ymargin = margin_fac * (ymax - ymin)
            ax[i, j].set_xlim([xmin - xmargin, xmax + xmargin])
            ax[i, j].set_ylim([ymin - ymargin, ymax + ymargin])
            ax[i, j].set_aspect('equal')

            # plot
            if xmarkers:
                ax[i, j].scatter(pos[:, 0], pos[:, 1], marker='x', c='red')
            if xmarker_posns is not None:
                ax[i, j].scatter(xmarker_posns[:, 0], xmarker_posns[:, 1], marker='x', c='red')

            if cmaps == None:
                cmap = ['gray'] * len(pos)
            else:
                cmap = cmaps[idx]
            ax[i, j].scatter(pos[:, 0], pos[:, 1], marker='o', s=height * disk_size * scale, c=cmap, alpha=0.5)
            if invert:
                ax[i, j].set_ylim(ax[i, j].get_ylim()[::-1])

    if savepath is not None and len(posns) == 1:
        plt.savefig(savepath, dpi=300) 
    elif savepath is not None:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')

def img2atomic(img):
    #Creates a discrete measure from an image.
    assert img.ndim == 2, "img needs to be 2d array"
    x, y = img.shape
    pts = np.stack([grid.flatten() for grid in np.meshgrid(np.arange(x), y-np.arange(y))], axis=1)
    return pts[img.flatten() > 0], img.flatten()[img.flatten() > 0]

