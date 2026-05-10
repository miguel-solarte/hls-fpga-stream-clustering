import numpy as np
from scipy.spatial.distance import cdist

def init_greedy_kmeans(ftrs, n_cent):
        
    rng = np.random.default_rng()
    samples = ftrs.shape[0]
    centers = [ftrs[rng.integers(samples)]]
        
    for _ in range(1, n_cent):
            
        dist_sq = np.min([np.sum((ftrs - c) ** 2, axis=1) for c in centers], axis=0)
        probs = dist_sq / np.sum(dist_sq)
        idx = np.random.choice(len(probs), size=10, replace=False, p=probs)
        possible = ftrs[idx]
        dists = (cdist(ftrs, possible, metric="euclidean")) ** 2
        sums = [np.sum(np.minimum(dist_sq, dists[:, i])) for i in range(10)]
        centers.append(possible[np.argmin(sums)])
        
    return np.array(centers)


def assign_labels(features, centroids):
    dists = cdist(features, centroids, metric="euclidean")
    return np.argmin(dists, axis=1)

def update_centroids(features, labels, k):
    n_features = features.shape[1]
    centroids = np.zeros((k, n_features))

    for i in range(k):
        pts = features[labels == i]
        if len(pts) > 0:
            centroids[i] = np.mean(pts, axis=0)

    return centroids

def kmeans_numpy(features, k, max_iter=50, tol=1e-4):

    centroids = init_greedy_kmeans(features, k)

    for _ in range(max_iter):

        labels = assign_labels(features, centroids)
        new_centroids = update_centroids(features, labels, k)

        if np.linalg.norm(new_centroids - centroids) < tol:
            break

        centroids = new_centroids

    return labels, centroids