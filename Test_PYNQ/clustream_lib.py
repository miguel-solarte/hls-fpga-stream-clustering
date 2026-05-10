from kmeans_numpy import kmeans_numpy
import numpy as np

class CluStream():
    def __init__(self, ftrs, n_ids, n_data, sigma, delta, tau, alloc_memory):

        self.ftrs   = ftrs
        self.n_data = n_data
        self.n_ids  = n_ids
        self.alloc_memory = alloc_memory

        self.memory_ids = np.zeros(self.alloc_memory, int) #Save the previous and futures ids 

        #============memory control =================================

        self.c_memory = np.zeros(self.alloc_memory, int)
        

        for init_addr in range(1, self.alloc_memory):
            
            if init_addr <= self.n_ids:

                self.memory_ids[init_addr - 1] = init_addr 

                self.c_memory[init_addr - 1] = 0 #control memory save the memory adderss wich are avilable
            else:

                self.c_memory[init_addr - 1] = init_addr


        self.c_memory[self.alloc_memory - 1] = self.alloc_memory

        #print(self.c_memory)

        #============================================================

        self.sigma = sigma
        self.delta = delta
        self.tau   = tau

        self.micro_cluster = np.zeros((self.alloc_memory, 2 * ftrs + 3)) #(CF2X, CF1X, CF2T, CF1T, n)
        self.timestamp     = np.zeros(self.alloc_memory, int) #[[0 for _ in range(self.alloc_memory)] for _ in range(self.alloc_memory)]
        self.snapshots     = [] 

        self._id_generator = self.n_ids

        self.address_chosen = 0
        
#===============================================================================
    def stard_micro_clust_kmeans(self, features, n_mic_clust, arriv_time):

        kmeans_labels, _ = kmeans_numpy(features, n_mic_clust)
        
        for n, kmeans_label in enumerate(kmeans_labels):
            for ftr in range(self.ftrs):

                cf2x = features[n, ftr] * features[n, ftr]
                cf1x = features[n, ftr]

                self.micro_cluster[kmeans_label, ftr]             += cf2x
                self.micro_cluster[kmeans_label, ftr + self.ftrs] += cf1x
                
                
            cf2t = arriv_time * arriv_time
            cf1t = arriv_time 
            
            self.micro_cluster[kmeans_label, -3] += cf1t
            self.micro_cluster[kmeans_label, -2] += cf2t
            self.micro_cluster[kmeans_label, -1] += 1

        for i in range(self.alloc_memory):

            address = self.c_memory[i]

            if address == 0:

                self.timestamp[i]  = arriv_time
                
#===============================================================================

    def add_micro_clust(self, features, arriv_time):

        rmsd     = 0
        boundary = 0

        old_dist = 1e20

        for i in range(self.alloc_memory):

            address = self.c_memory[i]

            if address == 0:
        
                dist2 = 0

                for ftr in range(self.ftrs):

                    diff_ftr = (features[ftr] - (self.micro_cluster[i, ftr + self.ftrs] / self.micro_cluster[i, -1]))

                    dist2 += diff_ftr * diff_ftr

                dist = np.sqrt(dist2)

                if dist < old_dist:
                
                    self.address_chosen = i

                    old_dist = dist



#==========================================================================================
                
        for ftr in range(self.ftrs):
                    
            cf2x = self.micro_cluster[self.address_chosen, ftr]
            cf1x = self.micro_cluster[self.address_chosen, ftr + self.ftrs]
            n    = self.micro_cluster[self.address_chosen, -1]

            mean = cf1x / n
            var  = (cf2x / n) - (mean ** 2)
                
            rmsd += var

        boundary = np.sqrt(rmsd) * self.sigma

#==========================================================================================

        assigned = False
        
        dist = 0

        for ftr in range(self.ftrs):

            diff_ftr = (features[ftr] - (self.micro_cluster[self.address_chosen, ftr + self.ftrs] / self.micro_cluster[self.address_chosen, -1]))

            dist += diff_ftr * diff_ftr


        if np.sqrt(dist) < boundary:

            for frt in range(self.ftrs):

                cf2x = features[frt] * features[frt]
                cf1x = features[frt]
                    
                self.micro_cluster[self.address_chosen, frt]             += cf2x
                self.micro_cluster[self.address_chosen, frt + self.ftrs] += cf1x

            cf2t = arriv_time * arriv_time
            cf1t = arriv_time

            self.micro_cluster[self.address_chosen, -3] += cf2t
            self.micro_cluster[self.address_chosen, -2] += cf1t
                            
            self.micro_cluster[self.address_chosen, -1] += 1

            self.timestamp[self.address_chosen] = arriv_time
                                    
            assigned = True

            
        if not assigned:

            self._id_generator += 1
            new_id = self._id_generator

#================================================================

#if there is a memory address different to zero in the array c_memory it will be selected as an address available

            for i in range(self.alloc_memory):

                address = self.c_memory[i]

                if address != 0:

                    address_selected = i

                    break       

#================================================================  
                
            #print(f"New micro-cluster -> {new_id} saved in address {address_selected + 1}")

            self.memory_ids[address_selected] = new_id
                
            for ftr in range(self.ftrs):

                cf2x = features[ftr] * features[ftr]
                cf1x = features[ftr]
                cf2t = arriv_time * arriv_time
                cf1t = arriv_time # tiempo de llegada

                self.micro_cluster[address_selected, ftr]             = cf2x
                self.micro_cluster[address_selected, ftr + self.ftrs] = cf1x

            self.micro_cluster[address_selected, -3] = cf2t
            self.micro_cluster[address_selected, -2] = cf1t
            self.micro_cluster[address_selected, -1] += 1

            self.timestamp[address_selected] = arriv_time 

            self.c_memory[address_selected] = 0 #the memory address already no available



    def delete_mic_clust(self, arriv_time):

        for i in range(self.alloc_memory):

            address = self.c_memory[i]

            if address == 0:
                n_points = self.micro_cluster[i, -1]

                T    = arriv_time 
                RS_m = self.timestamp[i]

                if RS_m < T - self.delta:

                    #print("borrar")

                    for l in range(self.ftrs):

                        self.micro_cluster[i, l]             = 0
                        self.micro_cluster[i, l + self.ftrs] = 0
                        self.micro_cluster[i, -3]            = 0
                        self.micro_cluster[i, -2]            = 0

                    self.micro_cluster[i, -1] = 0

                    self.c_memory[i] = i + 1 

                    self.timestamp[i] = 0

                 
                    

    def merge_mic_clust(self, arriv_time):

        
        for i in range(self.alloc_memory):

            address_0 = self.c_memory[i]

            if address_0 == 0:

                for j in range(self.alloc_memory):

                    address_1 = self.c_memory[j]
                    dist_cents = 0

                    if address_1 == 0:

                        if i != j:

                            for ftr in range(self.ftrs):

                                #print(f"i: {self.micro_cluster[i, -1]}")
                                #print(f"j: {self.micro_cluster[j, -1]}")
                                

                                cent_ftr1 = self.micro_cluster[i, ftr + self.ftrs] / self.micro_cluster[i, -1]
                                cent_ftr2 = self.micro_cluster[j, ftr + self.ftrs] / self.micro_cluster[j, -1]

                                dist_cents += (cent_ftr1 - cent_ftr2) * (cent_ftr1 - cent_ftr2)
                        

                            if np.sqrt(dist_cents) < self.tau:

                                for ftr in range(self.ftrs):

                                    self.micro_cluster[i, ftr]             += self.micro_cluster[j, ftr]
                                    self.micro_cluster[i, ftr + self.ftrs] += self.micro_cluster[j, ftr + self.ftrs]
                                    
                                #==================================================================
                                # The micro-cluster that was merged based on the tau criterion is deleted

                                    self.micro_cluster[j, ftr]             = 0 
                                    self.micro_cluster[j, ftr + self.ftrs] = 0
                                    self.micro_cluster[j, -3]              = 0 
                                    self.micro_cluster[j, -2]              = 0 

                                #==================================================================

                                self.micro_cluster[i, -1] += self.micro_cluster[j, -1]
                                self.micro_cluster[j, -1]  = 0 # Esto tambien se elimina papa!

                                #print(f"Merging point {self.memory_ids[j]} to micro-cluster {self.memory_ids[i]}")

                                self.c_memory[j] = j + 1 
                                self.timestamp[j] = 0
         
        
        


    def save_snapshots(self, arriv_time, mc_model=None, real_mc_l0=None, real_mc_l1=None):

        print(f"\nSaving snapshots at arrival time {arriv_time}")

        dict_snapshot = {
            "iteration": arriv_time,
            "micro_cluster": self.micro_cluster.copy(),
            "timestamps_list": self.timestamp,
            "ids": list(self.memory_ids),
            "mc_model": None,
            "real_mc_l0": None,
            "real_mc_l1": None
        }

        if mc_model is not None:
            dict_snapshot["mc_model"] = mc_model.copy()

        if real_mc_l0 is not None:
            dict_snapshot["real_mc_l0"] = real_mc_l0.copy()

        if real_mc_l1 is not None:
            dict_snapshot["real_mc_l1"] = real_mc_l1.copy()

        self.snapshots.append(dict_snapshot)

        
    def get_macro_cluster(self, horizon):

        current_snapshot = self.snapshots[-1]           
        past_snapshot = self.snapshots[-horizon] if len(self.snapshots) >= horizon else self.snapshots[0] 


        N_t_h = current_snapshot["micro_cluster"] - past_snapshot["micro_cluster"]# N(T,h)  

        return N_t_h
    


    def evolution_analysis_clusters(self, horizon):

        current_snapshot = self.snapshots[-1]           
        past_snapshot = self.snapshots[-horizon] if len(self.snapshots) >= horizon else self.snapshots[0]

        M_added    = [i for i in current_snapshot["ids"] if not(i in past_snapshot["ids"])]
        print(f"M-added: {M_added}")

        M_deleted  = [i for i in past_snapshot["ids"] if not(i in current_snapshot["ids"])]
        print(f"M-deleted: {M_deleted}")

        M_retained = [i for i in current_snapshot["ids"] if i in past_snapshot["ids"]]
        print(f"M-retained: {M_retained}")



    def __str__(self):
        col_width = 32 
        headers = ["CF2X", "CF1X", "CF2T", "CF1T", "n"]

       
        header_line = "| " + " | ".join(f"{h:^{col_width}}" for h in headers) + " |"
        separator = "+" + "+".join(["-" * (col_width + 2)] * len(headers)) + "+"

        print(separator)
        print(header_line)
        print(separator)

        last_snapshot = self.snapshots[-1]
        array_mic_clust = last_snapshot["micro_cluster"]

        for n,id in enumerate(last_snapshot["ids"]):
            row = array_mic_clust[n, :]

            
            cf2x_vals = row[0:self.ftrs]
            cf1x_vals = row[self.ftrs:2*self.ftrs]
            cf2t      = row[-3]
            cf1t      = row[-2]
            n         = row[-1]

            
            cf2x_str = ", ".join(f"{v:.2f}" for v in cf2x_vals)
            cf1x_str = ", ".join(f"{v:.2f}" for v in cf1x_vals)

            row_str = [
                cf2x_str,
                cf1x_str,
                f"{cf2t:.2f}",
                f"{cf1t:.2f}",
                f"{n:.2f}"
            ]

            print("| " + " | ".join(f"{cell:^{col_width}}" for cell in row_str) + " |")

        print(separator)
        return ""