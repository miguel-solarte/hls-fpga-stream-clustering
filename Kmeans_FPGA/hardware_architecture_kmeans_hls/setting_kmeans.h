#ifndef SETTINGS_KMEAN_H
#define SETTINGS_KMEAN_H

//#include <algorithm>
//#include <vector>
//#include <iostream>
//#include <random>
#include <math.h>

// Parámetros principales
#define M_DATA_KM   300  // Número de datos
#define N_FTS_KM    3    // Características para K-means
#define CENT_KM     2    // Número de centroides

// Parámetros para K-means

#define FTR_KM      (M_DATA_KM  * N_FTS_KM)        // Características 1D K-means
#define CENT        (CENT_KM * N_FTS_KM)      // Centroides 1D
#define DIST        (M_DATA_KM  * CENT_KM)       // Distancias

#endif // SETTINGS_KMEAN_H