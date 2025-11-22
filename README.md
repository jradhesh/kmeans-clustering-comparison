# K-Means Clustering Implementation

This repository contains a custom implementation of the K-Means clustering algorithm using NumPy, applied to a synthetic dataset. The project compares the performance of the custom implementation with scikit-learn's KMeans class.

        
1. Generate a synthetic dataset using `make_blobs` from scikit-learn.
2. Implement the core K-Means clustering algorithm from scratch using NumPy.
3. Scale the generated dataset using `StandardScaler` from scikit-learn.
4. Evaluate the clustering results using Silhouette Score and Calinski-Harabasz Index.
5. Create a scatter plot visualization of the clusters.

                 
* `kmeans_clustering_implementation.py`: The main Python script containing the custom K-Means implementation and comparison with scikit-learn's KMeans.

## Usage
1. Clone the repository: `git clone https:                                                                
2. Install required libraries: `pip install numpy scikit-learn matplotlib`
3. Run the script: `python kmeans_clustering_implementation.py`

          
The script will print the Silhouette Score and Calinski-Harabasz Index for both the custom K-Means implementation and scikit-learn's KMeans on the original and scaled datasets. It will also display a scatter plot visualization of the clusters.

        
* The custom K-Means implementation uses random initialization of centroids.
* The scikit-learn KMeans class is used with default parameters.
* The synthetic dataset is generated using `make_blobs` with 500 samples, 4 centers, and a standard deviation of 1.0.
