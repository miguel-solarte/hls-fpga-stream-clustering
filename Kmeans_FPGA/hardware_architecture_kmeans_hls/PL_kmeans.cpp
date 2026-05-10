#include "kmeans.h"

void PL_kmeans(float *features_ps, float *centroids_position_ps, int *labels_ps){
    
    #pragma HLS INTERFACE mode=m_axi port=features_ps           bundle=gmem_0
    #pragma HLS INTERFACE mode=m_axi port=centroids_position_ps bundle=gmem_1 
    #pragma HLS INTERFACE mode=m_axi port=labels_ps             bundle=gmem_2 

    #pragma HLS INTERFACE mode=s_axilite port=return bundle=control

    static int K_ff = CENT_KM; // Number of centroids will be storaged in a flipflop

    Kmeans kmeans(K_ff, features_ps, centroids_position_ps);

    kmeans.euclidean_distances_array();

    Number_iterations: for(int iter = 0; iter < 10; iter++){

        #pragma HLS PIPELINE off
        
        kmeans.update_centroids();
        kmeans.euclidean_distances_array();

    }

    return_labels_ps: for(int i = 0; i < M_DATA_KM; i++){

        labels_ps[i] = kmeans.labels[i];

    }
}