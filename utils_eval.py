import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
import sklearn

def knn_accuracy_from_distance_matrix(D, labels, k=3, n_splits=10, test_size=0.3, random_state=42):
    """
    Evaluate k-NN classification accuracy using a precomputed distance matrix.

    Parameters
    ----------
    D : (N, N) ndarray
        Precomputed pairwise distance matrix.
    labels : (N,) iterable
        Class labels for each data point.
    k : int, optional
        Number of neighbors for k-NN.
    n_splits : int, optional
        Number of random train/test splits.
    test_size : float, optional
        Fraction of data to use for testing.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    mean_acc : float
        Mean accuracy over splits.
    std_acc : float
        Standard deviation of accuracy over splits.
    """

    labels = np.asarray(labels)
    assert D.shape[0] == D.shape[1] == labels.shape[0], "Mismatched dimensions."

    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    accuracies = []

    for train_idx, test_idx in sss.split(D, labels):
        D_train = D[np.ix_(train_idx, train_idx)]
        D_test = D[np.ix_(test_idx, train_idx)]

        y_train = labels[train_idx]
        y_test = labels[test_idx]

        clf = KNeighborsClassifier(n_neighbors=k, metric='precomputed')
        clf.fit(D_train, y_train)
        y_pred = clf.predict(D_test)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)

    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)

    print(f"Mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    return mean_acc, std_acc



def plot_sklearn_mds_embedding(D, labels=None, title="2D MDS Embedding (sklearn)", figsize=(6, 6), random_state=42):
    """
    Embed a distance matrix into 2D using sklearn's MDS and plot the embedding.

    Parameters
    ----------
    D : torch.Tensor or np.ndarray, shape (N, N)
        Distance matrix (can be on CPU or GPU).
    labels : iterable of length N, optional
        Labels for coloring the points.
    title : str
        Title for the plot.
    figsize : tuple
        Size of the matplotlib figure.
    random_state : int
        Random seed for sklearn's MDS initialization.
    """

    # Convert to NumPy if needed
    if isinstance(D, torch.Tensor):
        D = D.detach().cpu().numpy()

    # Run sklearn MDS
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=random_state)
    X_2d = mds.fit_transform(D)

    # Plot
    plt.figure(figsize=figsize)
    if labels is not None:
        labels = np.asarray(labels)
        for label in np.unique(labels):
            idx = labels == label
            plt.scatter(X_2d[idx, 0], X_2d[idx, 1], label=str(label), alpha=0.8)
        plt.legend()
    else:
        plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.8)

    plt.title(title)
    plt.xlabel("MDS Dimension 1")
    plt.ylabel("MDS Dimension 2")
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()




def conf_mat(dists,X,y,n_its = 10000):
    N = len(y)
    classes = np.array(np.unique(y),dtype=int)
    x_pred = []
    x_true = []
    for j in range(n_its):
        l = []
        for i in classes:
            l.append([np.random.choice(X[y == i]),i])
        l = np.array(l)
        for i in range(N):
            tmp1 = np.argmin(dists[i][l[:,0]])
            x_true.append(y[i])
            x_pred.append(tmp1)
    
    conf = sklearn.metrics.confusion_matrix(x_true, x_pred)
    return conf
