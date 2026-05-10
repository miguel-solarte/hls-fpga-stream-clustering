#ifndef KMEANS_H
#define KMEANS_H

#include "setting_kmeans.h"
// #include <hls_math.h>


// #include "ap_int.h" 

class Kmeans{

    int K;                        // number of centroids 
    float features_Kmeans[FTR_KM];   // Features of Kmeans-algorithm
    float centroids_position[CENT]; 
    float distances_array[DIST];
    
    
    public:

        int labels[M_DATA_KM];
    
        Kmeans(int, float [FTR_KM], float [CENT]);



    /* 
    The following method generates the edges in order to create centroids between them. The method 
    selects the minimum and maximum values across all dimensions of the data to generate the edges.
    */   

        //void random_centroids_positions(float [MINMAX], float [CENT]);



    /* 
    The following method generates the edges in order to create centroids between them. The method 
    selects the minimum and maximum values across all dimensions of the data to generate the edges.
    */

        // void generate_edges(float [CENT]);
        

    /*
    "euclidean_distances_array" measures the Euclidean distance between the centroids and each data point 
    in the dataset. This method stores the Euclidean distances in an array with a row size equal to the number 
    of data points and a column size equal to the number of dimensions.
    */

        void euclidean_distances_array();

    /*
    
    */    

        void update_centroids();
        

};

#endif //KMEANS_H