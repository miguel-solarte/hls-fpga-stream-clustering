#include "setting_kmeans.h"
#include "kmeans.h"


Kmeans::Kmeans(int K_ff, float features_ps[FTR_KM], float centroids_position_ps[CENT]){
    
  
    K = K_ff;

    init_ftr: for(int i = 0; i < FTR_KM; i++){
        #pragma HLS PIPELINE II=1 
        
        features_Kmeans[i] = features_ps[i];

    }

    init_cent: for(int i = 0; i < CENT; i++){
        #pragma HLS PIPELINE II=1 
        
        centroids_position[i] = centroids_position_ps[i];

    }

    init_dist: for(int i = 0; i < DIST; i++){
        #pragma HLS PIPELINE II=1 
        
        distances_array[i] = 0.0;

    }

    init_labels: for(int i = 0; i < M_DATA_KM; i++){
        #pragma HLS PIPELINE II=1 
        
        labels[i] = 0;

    }



}


void Kmeans::euclidean_distances_array(){

    #pragma HLS BIND_STORAGE variable=centroids_position type=ram_2p
    #pragma HLS BIND_STORAGE variable=distances_array    type=ram_1p
    #pragma HLS BIND_STORAGE variable=features_Kmeans    type=ram_1p
    
    #pragma HLS ARRAY_PARTITION variable=distances_array    dim=1 factor=CENT_KM type=block
    #pragma HLS ARRAY_PARTITION variable=centroids_position dim=1 factor=N_FTS_KM type=cyclic
    #pragma HLS ARRAY_PARTITION variable=features_Kmeans    dim=1 factor=N_FTS_KM type=block

    float partial_sums[N_FTS_KM];
    #pragma HLS ARRAY_PARTITION variable=partial_sums complete

    for(int i = 0; i < M_DATA_KM; i++){ 
        for(int j = 0; j < CENT_KM; j++){ 
            for(int k = 0; k < N_FTS_KM; k++){ 
                partial_sums[k] = (centroids_position[k + (N_FTS_KM * j)] 
                                - features_Kmeans[i + (M_DATA_KM * k)]) 
                                * (centroids_position[k + (N_FTS_KM * j)] 
                                - features_Kmeans[i + (M_DATA_KM * k)]);
            }
            // reduce the partial sums
            float sum_dimensions = 0.0f;
            for(int k = 0; k < N_FTS_KM; k++){
                sum_dimensions += partial_sums[k];
            }
            distances_array[i + (M_DATA_KM * j)] = sqrtf(sum_dimensions);
        }
    }
}




void Kmeans::update_centroids(){

    int argmin;
    float min_distance;

    // --- Asignar clusters y acumular ---
    Choose_data: for(int i = 0; i < M_DATA_KM; i++){
        #pragma HLS PIPELINE II=17
        
        argmin = 0;
        min_distance = distances_array[i];

        Choose_cent: for(int j = 1; j < CENT_KM; j++){
            if(distances_array[i + (M_DATA_KM * j)] < min_distance){
                argmin = j;
                min_distance = distances_array[i + (M_DATA_KM * j)];
            }
        }

        Update_cent: for(int k = 0; k < N_FTS_KM; k++){
            #pragma HLS UNROLL factor=N_FTS_KM
            centroids_position[k + (N_FTS_KM * argmin)] += features_Kmeans[i + (M_DATA_KM * k)];
        }

        labels[i] = argmin;
    }


    int cont[CENT_KM];
    #pragma HLS ARRAY_PARTITION variable=cont complete dim=1

    Init_cont: for(int i = 0; i < CENT_KM; i++){
        cont[i] = 0;
    }


    Count_index: for(int i = 0; i < M_DATA_KM; i++){
        #pragma HLS PIPELINE II=1
        cont[labels[i]] = cont[labels[i]] + 1;
    }

    Average_each_cent: for(int i = 0; i < CENT_KM; i++){
        Average_each_ftr: for(int k = 0; k < N_FTS_KM; k++){
            if(cont[i] > 0){
                centroids_position[k + (N_FTS_KM * i)] /= cont[i];
            }
        }
    }
}
