import numpy as np
from scipy.spatial.distance import cdist

def DBI(snapshot_t, dim):
    
    active_mask =  np.any(snapshot_t != 0, axis=1)
    microclusters = snapshot_t[active_mask]
    
    cf2_x = microclusters[:, 0:dim]
    cf1_x = microclusters[:, dim:dim*2]

    n = microclusters[:,-1].reshape(-1, 1)

    centros = cf1_x / n
    varianzas = (cf2_x / n) - (centros ** 2)

    dispersiones = np.sqrt(np.sum(varianzas, axis=1)) # S_i
    
    
    dist_matrix = cdist(centros, centros, metric='euclidean')

    max_R_i = []

    num_clusters = len(dispersiones)

    for i in range(num_clusters):
        R_i_neighbors = []
        for j in range(num_clusters):
            if i != j:

                if dist_matrix[i, j] == 0:
                    continue 


                R_ij = (dispersiones[i] + dispersiones[j]) / dist_matrix[i, j]
                R_i_neighbors.append(R_ij)


        if R_i_neighbors:
            max_R_i.append(max(R_i_neighbors))
        else:
            max_R_i.append(0)

    dbi_score = np.mean(max_R_i)

    return dbi_score