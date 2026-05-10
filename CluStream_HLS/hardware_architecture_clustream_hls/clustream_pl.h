#ifndef CLUSTREAM_PL_H
#define CLUSTREAM_PL_H

#include "setting_clustream_pl.h"

class CluStream{

    // float sigma;
    // float delta;
    // float tau;

    float cf2x;
    float cf1x;
    float cf2t;
    float cf1t;

    int address;
    int id_generator;

    

    // Arrays que reemplazan los hls::vector
    int memory_ids[ALLOC_MEMORY];

    int c_memory[ALLOC_MEMORY]; //control memory

    float boundary[ALLOC_MEMORY];
    float snapshots[ALLOC_MEMORY];

    float timestamp[ALLOC_MEMORY]; // antes: hls::vector<hls::vector<float, ALLOC_MEMORY>, ALLOC_MEMORY>

    //float load_division_ram[2000];

public:
    float micro_cluster[ALLOC_MEMORY_MC]; // antes: hls::vector<float, ALLOC_MEMORY_MC>

    CluStream();//CluStream(float sigma_, float delta_, float tau_);

    void stard_micro_clust_kmeans(float flat_streams[FLAT_MTRX_FTRS], int labels[N_DATA], float t);
    void add_micro_clust(float features[FTRS], float t, float sigma);
    void delete_mic_clust(float t, int delta);
    void merge_mic_clust(float tau);

private:
    // Ejemplo de función auxiliar
    // float mean(float *arr, int len);
};

#endif // CLUSTREAM_PL_H