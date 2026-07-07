#include "clustream_pl.h"
#include "setting_clustream_pl.h"

#include <math.h>
#include <iostream>

CluStream::CluStream()//CluStream(float sigma_ps, float delta_ps, float tau_ps)
    // :
    //   // hyperparameter
    //   sigma(sigma_ps),
    //   delta(delta_ps),
    //   tau(tau_ps)
{

    #pragma HLS ARRAY_PARTITION variable=micro_cluster  dim=1 type=complete
    #pragma HLS ARRAY_PARTITION variable=c_memory      dim=1 type=complete
    #pragma HLS ARRAY_PARTITION variable=timestamp      dim=1 type=complete


    cf2x = 0.0;
    cf1x = 0.0;
    cf2t = 0.0;
    cf1t = 0.0;

    // Inicializar arrays para evitar basura
    init_mem:for(int i = 0; i < ALLOC_MEMORY; ++i){

        #pragma HLS UNROLL factor=ALLOC_MEMORY

        //memory_ids[i] = 0;
        timestamp[i] = 0.0f;
        
    }

    init_mic:for(int i = 0; i < ALLOC_MEMORY_MC; ++i){

        #pragma HLS UNROLL factor=ALLOC_MEMORY_MC

        micro_cluster[i] = 0.0f;

    }

    // ========= memory control ========================
    init_mem_addrs:for(int init_addr = 1; init_addr < ALLOC_MEMORY; init_addr++){

        #pragma HLS UNROLL factor=ALLOC_MEMORY

        if(init_addr <= N_IDS){

            c_memory[init_addr - 1] = 0;

        }else{

            c_memory[init_addr - 1] = init_addr;

        }
    }

    c_memory[ALLOC_MEMORY - 1] = ALLOC_MEMORY;

    //address = N_IDS;

    //=====================================================
    //id_generator = N_IDS;


    //==============preload division====================

    // #pragma HLS BIND_STORAGE variable=load_division_ram type=ram_1p

    // load_division_ram[0] = 1;

    // for(int i = 1; i < 2000; i++){

    //     load_division_ram[i] = 1.0 / i;

    // } 

    
}

void CluStream::stard_micro_clust_kmeans(float features[FLAT_MTRX_FTRS], int kmeans_labels[N_DATA], float arriv_time){

    #pragma HLS ARRAY_PARTITION variable=features dim=1 factor=N_DATA type=block

    float micro_cluster_flag[ALLOC_MEMORY_MC];
    #pragma HLS ARRAY_PARTITION variable=micro_cluster_flag dim=1 type=complete

    cloning_mc:for(int i = 0; i < ALLOC_MEMORY_MC; i++){

        #pragma HLS UNROLL factor=ALLOC_MEMORY_MC

        micro_cluster_flag[i] = 0.0;
    }
    

    int kmeans_label;
    int n = 0;

    // cf1t = arriv_time;
    // cf2t = arriv_time * cf1t;

    start_mc_1:for(int i = 0; i < N_DATA; i++){

        #pragma HLS PIPELINE off

        kmeans_label = kmeans_labels[i];

        start_mc_1p1:for(int ftr = 0; ftr < FTRS; ftr++){

            #pragma HLS PIPELINE II = FTRS //

            //#pragma HLS UNROLL factor=FTRS // 3, 4, 5, 6, 7, 8, 9
            cf1x = features[n + (ftr * N_DATA)];
            cf2x = features[n + (ftr * N_DATA)] * cf1x;
            

            int a = ftr + (kmeans_label * N_FTRS_MC);
            int b = (ftr + FTRS) + (kmeans_label * N_FTRS_MC);

            micro_cluster[a] = micro_cluster_flag[a] + cf2x;
            micro_cluster[b] = micro_cluster_flag[b] + cf1x;

        }

        for(int ftr = 0; ftr < FTRS; ftr++){

            #pragma HLS UNROLL factor=FTRS
            
            int c = ftr + (kmeans_label * N_FTRS_MC);
            int d = (ftr + FTRS) + (kmeans_label * N_FTRS_MC);

            micro_cluster_flag[c] = micro_cluster[c];
            micro_cluster_flag[d] = micro_cluster[d];

        }



        n++;
    }  

    cf1t = arriv_time;
    cf2t = arriv_time * cf1t;

    start_mc_1_:for(int i = 0; i < N_DATA; i++){

        #pragma HLS PIPELINE II = FTRS

        kmeans_label = kmeans_labels[i];

        int base = (kmeans_label * N_FTRS_MC);

        micro_cluster[base + (N_FTRS_MC - 3)] = cf2t;
        micro_cluster[base + (N_FTRS_MC - 2)] = cf1t;
        micro_cluster[base + (N_FTRS_MC - 1)] += 1.0f;

    } 

    start_mc_2:for(int i = 0; i < ALLOC_MEMORY; i++){

        #pragma HLS PIPELINE off
        #pragma HLS UNROLL factor=ALLOC_MEMORY

        int addr = c_memory[i];
        
        if(addr == 0){

            timestamp[i] = arriv_time;

        }
    }
}

void CluStream::add_micro_clust(float features[FTRS], float arriv_time, float sigma){

    float dist2_array[FTRS];
    #pragma HLS ARRAY_PARTITION variable=dist2_array dim=1 type=complete
    #pragma HLS ARRAY_PARTITION variable=features dim=1 type=complete
    
    
    float boundary_local = 0.0f;

    int posit = 0;
    int address_chosen = 0;
    float old_dist = 1e20f;

//==========================================================================================

    float micro_cluster_flag[ALLOC_MEMORY_MC];

    #pragma HLS ARRAY_PARTITION variable=micro_cluster_flag dim=1 type=complete

    cloning_mc:for(int i = 0; i < ALLOC_MEMORY_MC; i++){

        #pragma HLS UNROLL factor=ALLOC_MEMORY_MC

        micro_cluster_flag[i] = micro_cluster[i];
    }


//==========================================================================================

    add_mc_1:for(int i = 0; i < ALLOC_MEMORY; i++){

        #pragma HLS PIPELINE off

        int addr = c_memory[i];
        

        if(addr == 0){

            float mean_ftr_inv = 1 / micro_cluster_flag[(i * N_FTRS_MC) + (N_FTRS_MC - 1)]; 

            float dist2 = 0.0;

            add_mc_1p1:for(int ftr = 0; ftr < FTRS; ftr++){

                #pragma HLS PIPELINE II=FTRS 

                float mean_ftr = micro_cluster[(ftr + FTRS) + (i * N_FTRS_MC)] * mean_ftr_inv;

                float diff_ftr = (features[ftr] - mean_ftr);

                dist2 += diff_ftr * diff_ftr;
            }

            if(dist2 < old_dist * old_dist){

                address_chosen = i;
                old_dist = dist2;

            }
        }
    }

    int n = micro_cluster[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 1)];

    float inv_n = 1.0 / n;

    float rmsd = 0.0;
    
    add_mc_2:for(int ftr = 0; ftr < FTRS; ftr++){

        #pragma HLS PIPELINE II=FTRS 
        cf2x = micro_cluster[ftr + (address_chosen * N_FTRS_MC)];
        cf1x = micro_cluster_flag[(ftr + FTRS) + (address_chosen * N_FTRS_MC)];

        float mean = cf1x * inv_n;
        float tmp  = cf2x * inv_n;
        float mean2 = mean * mean;
        float var   = tmp - mean2;

        rmsd += var;
    }

    boundary_local = rmsd * sigma * sigma; 

    bool assigned = false;
    float dist2 = 0.0;

    add_mc_3:for(int ftr = 0; ftr < FTRS; ftr++){

        #pragma HLS PIPELINE II=FTRS 

        float mean_ftr = micro_cluster[(ftr + FTRS) + (address_chosen * N_FTRS_MC)] * inv_n;

        float diff_ftr = (features[ftr] - mean_ftr);

        dist2 += diff_ftr * diff_ftr;
    }


    float cf1x_array[FTRS];
    float cf2x_array[FTRS];
    #pragma HLS ARRAY_PARTITION variable=cf1x_array dim=1 type=complete
    #pragma HLS ARRAY_PARTITION variable=cf2x_array dim=1 type=complete
    for(int ftr = 0; ftr < FTRS; ftr++){
        #pragma HLS UNROLL factor=FTRS 
        cf1x_array[ftr] = features[ftr];
        cf2x_array[ftr] = features[ftr] * features[ftr];

    }

    cf1t = arriv_time;
    cf2t = arriv_time * cf1t;

    if(dist2 < boundary_local){


        add_mc_4:for(int ftr = 0; ftr < FTRS; ftr++){

            #pragma HLS UNROLL factor=FTRS

            micro_cluster[ftr + (address_chosen * N_FTRS_MC)] = micro_cluster_flag[ftr + (address_chosen * N_FTRS_MC)] + cf2x_array[ftr];
            micro_cluster[(ftr + FTRS) + (address_chosen * N_FTRS_MC)] = micro_cluster_flag[(ftr + FTRS) + (address_chosen * N_FTRS_MC)] + cf1x_array[ftr];
        }

        micro_cluster[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 3)] = micro_cluster_flag[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 3)] + cf2t;
        micro_cluster[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 2)] = micro_cluster_flag[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 2)] + cf1t;
        micro_cluster[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 1)] = micro_cluster_flag[(address_chosen * N_FTRS_MC) + (N_FTRS_MC - 1)] + 1.0;

        timestamp[address_chosen] = arriv_time;

        assigned = true;
    }

    if(!assigned){

        int address_selected; 

        for(int i = 0; i < ALLOC_MEMORY; i++){
            
            #pragma HLS UNROLL factor=ALLOC_MEMORY 
    
            int addr = c_memory[i];

            if(addr != 0){

                address_selected = i;   
                
                break;
            }
        }

        add_mc_5:for(int ftr = 0; ftr < FTRS; ftr++){

            #pragma HLS UNROLL factor=FTRS

            micro_cluster[ftr + (address_selected * N_FTRS_MC)]          = cf2x_array[ftr];
            micro_cluster[(ftr + FTRS) + (address_selected * N_FTRS_MC)] = cf1x_array[ftr];
        }

        micro_cluster[(address_selected * N_FTRS_MC) + (N_FTRS_MC - 3)] = cf2t;
        micro_cluster[(address_selected * N_FTRS_MC) + (N_FTRS_MC - 2)] = cf1t;
        micro_cluster[(address_selected * N_FTRS_MC) + (N_FTRS_MC - 1)] = 1.0;

        timestamp[address_selected] = arriv_time;

        c_memory[address_selected] = 0;
    }
}




void CluStream::delete_mic_clust(float arriv_time, int delta){

    del_mc_1:for(int i = 0; i < ALLOC_MEMORY; i++){

        #pragma HLS PIPELINE II = 1

        int addr = c_memory[i];

        if(addr == 0){

            float T    = arriv_time;
            float RS_m = timestamp[i];

            if(RS_m < T - delta){

                del_mc_1p1:for(int ftr = 0; ftr < FTRS; ftr++){

                    #pragma HLS UNROLL factor=FTRS

                    #pragma HLS PIPELINE off

                    micro_cluster[ftr  + (i * N_FTRS_MC)] = 0.0f;
                    micro_cluster[(ftr + FTRS)  + (i * N_FTRS_MC)] = 0.0f;
                }

                micro_cluster[(i * N_FTRS_MC) + (N_FTRS_MC - 3)] = 0.0f;
                micro_cluster[(i * N_FTRS_MC) + (N_FTRS_MC - 2)] = 0.0f;
                micro_cluster[(i * N_FTRS_MC) + (N_FTRS_MC - 1)] = 0.0f;

                c_memory[i] = i + 1;

                timestamp[i] = 0;

            }
        }
    }
}




void CluStream::merge_mic_clust(float tau) {


    float micro_cluster_flag[ALLOC_MEMORY_MC];

    #pragma HLS ARRAY_PARTITION variable=micro_cluster_flag dim=1 type=complete

    cloning_mc:for(int i = 0; i < ALLOC_MEMORY_MC; i++){

        #pragma HLS UNROLL factor=ALLOC_MEMORY_MC

        micro_cluster_flag[i] = micro_cluster[i];
    }

    int c = ALLOC_MEMORY * ALLOC_MEMORY;

    merge_mc_1:for(int k = 0; k < c; k++){

        #pragma HLS PIPELINE off

        int i = k / ALLOC_MEMORY;
        int j = k % ALLOC_MEMORY;
                
        int addr_0 = c_memory[i];

        if(addr_0 == 0){

            int addr_1 = c_memory[j];
            float dist_cents_array[FTRS];
            #pragma HLS ARRAY_PARTITION variable=dist_cents_array dim=1 type=complete

            if(addr_1 == 0 && i != j){

                float cent_ftr1_inv = 1.0 / micro_cluster_flag[(i * N_FTRS_MC) + (N_FTRS_MC - 1)];

                        
                float cent_ftr2_inv = 1.0 / micro_cluster[(j * N_FTRS_MC) + (N_FTRS_MC - 1)];

                float dist_cents = 0.0;
                       
                merge_mc_1p1_1:for(int ftr = 0; ftr < FTRS; ftr++){

                    #pragma HLS PIPELINE II=FTRS

                    float cent_ftr1 = micro_cluster[(ftr + FTRS) + (i * N_FTRS_MC)] * cent_ftr1_inv;

                    //#pragma HLS BIND_OP variable=cent_ftr1 op=fdiv

                    float cent_ftr2 = micro_cluster_flag[(ftr + FTRS) + (j * N_FTRS_MC)] * cent_ftr2_inv;

                    //#pragma HLS BIND_OP variable=cent_ftr2 op=fdiv

                    float diff = (cent_ftr1 - cent_ftr2);

                    dist_cents += diff * diff;

                }


                if(dist_cents < tau * tau){

                    merge_mc_1p1_3:for(int ftr = 0; ftr < FTRS; ftr++){

                        #pragma HLS PIPELINE II=1

                        micro_cluster[ftr + (i * N_FTRS_MC)] = micro_cluster_flag[ftr + (i * N_FTRS_MC)] + 
                                                               micro_cluster_flag[ftr + (j * N_FTRS_MC)];

                        micro_cluster[(ftr + FTRS) + (i * N_FTRS_MC)] = micro_cluster_flag[(ftr + FTRS) + (i * N_FTRS_MC)] + 
                                                                        micro_cluster_flag[(ftr + FTRS) + (j * N_FTRS_MC)];

                    }

                    merge_mc_1p1_4:for(int ftr = 0; ftr < FTRS; ftr++){

                        #pragma HLS UNROLL factor=FTRS

                        micro_cluster[ftr + (j * N_FTRS_MC)] = 0.0;
                        micro_cluster[(ftr + FTRS) + (j * N_FTRS_MC)] = 0.0;
                                
                    }

                    micro_cluster[(j * N_FTRS_MC) + (N_FTRS_MC - 3)] = 0.0;
                    micro_cluster[(j * N_FTRS_MC) + (N_FTRS_MC - 2)] = 0.0;
                    micro_cluster[(i * N_FTRS_MC) + (N_FTRS_MC - 1)] = micro_cluster_flag[(i * N_FTRS_MC) + (N_FTRS_MC - 1)] + 
                                                                       micro_cluster_flag[(j * N_FTRS_MC) + (N_FTRS_MC - 1)];
                    micro_cluster[(j * N_FTRS_MC) + (N_FTRS_MC - 1)] = 0.0f;

                    for(int i = 0; i < ALLOC_MEMORY_MC; i++){

                        #pragma HLS UNROLL factor=ALLOC_MEMORY_MC

                        micro_cluster_flag[i] = micro_cluster[i];
                        
                    }

                    c_memory[j]  = j + 1;

                    timestamp[j] = 0;
                }
            }
        }
    }
}