#ifndef SETTINGS_CLSTM_PL_H
#define SETTINGS_CLSTM_PL_H

//#include <vector>

//#include <hls_vector.h>

#define N_DATA             300
#define FTRS               3
#define FLAT_MTRX_FTRS     (N_DATA * FTRS) // Matrix features R^n to vector 1D

#define N_IDS              2

#define N_FTRS_MC          ((2 * FTRS) + 3) //Number of features of the microcluster according to dimension

#define ALLOC_MEMORY       15 //Allocate_memory

#define ALLOC_MEMORY_MC    (ALLOC_MEMORY * N_FTRS_MC) //Allocate memory micro cluster

#endif // SETTINGS_CLSTM_PL_H