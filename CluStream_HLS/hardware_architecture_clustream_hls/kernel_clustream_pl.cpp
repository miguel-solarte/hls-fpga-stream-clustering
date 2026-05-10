#include "setting_clustream_pl.h"
#include "clustream_pl.h"
#include "hls_directio.h"
#include <iostream>

// float sigma = 1;
// float delta = 7;
// float tau   = 1.5;

CluStream clustream;//clustream(sigma, delta, tau);

void kernel_clustream_pl(float *flat_streams, 
                         int *labels_ps, 
                         float *features, 
                         float *micro_cluster_ps, 
                         float t[1],
                         hls::ap_none<float> &sigma_pl,
                         hls::ap_none<int> &delta_pl,
                         hls::ap_none<float> &tau_pl){

    #pragma HLS INTERFACE mode=m_axi     port=flat_streams     bundle=gmem0
    #pragma HLS INTERFACE mode=m_axi     port=labels_ps        bundle=gmem1
    #pragma HLS INTERFACE mode=m_axi     port=features         bundle=gmem2
    #pragma HLS INTERFACE mode=m_axi     port=micro_cluster_ps bundle=gmem3

    #pragma HLS INTERFACE mode=m_axi     port=t                bundle=gmem4 depth=1

    #pragma HLS INTERFACE mode=s_axilite port=return           bundle=control

    static bool flag = true;


    if(flag){

        float flat_streams_pl[FLAT_MTRX_FTRS];

        for(int i = 0; i < FLAT_MTRX_FTRS; i++){

            flat_streams_pl[i] = flat_streams[i];

        }

        float t_reg = t[0];

        clustream.stard_micro_clust_kmeans(flat_streams_pl, labels_ps, t_reg);

        flag = false;

        

    }else{

        float features_pl[FTRS];
        float t_reg = t[0];

        for(int i = 0; i < FTRS; i++){

            #pragma HLS PIPELINE II=1

            features_pl[i] = features[i];

        }

        float sigma = sigma_pl.read();
        int delta = delta_pl.read();
        float tau = tau_pl.read();

        clustream.add_micro_clust(features_pl, t_reg, sigma);
        clustream.delete_mic_clust(t_reg, delta);
        clustream.merge_mic_clust(tau);

    }   

    for(int i = 0; i < ALLOC_MEMORY_MC; i++){

        micro_cluster_ps[i] = clustream.micro_cluster[i];

    }

}