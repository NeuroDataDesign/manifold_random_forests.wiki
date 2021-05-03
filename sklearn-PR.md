The [sklearn_splitter](https://github.com/NeuroDataDesign/manifold_random_forests/tree/sklearn_splitter) branch of the repository is an under-construction implementation of SPORF and MORF building off sklearn's existing code base. As it stands, the current implementation of SPORF and MORF in the main branch are slow, likely owing to the fact that most of the code is in python, not cython. Furthermore, we hope to eventually PR SPORF into scikit-learn to allow others to build oblique forests. Therefore, the next step with this repository is to leverage the existing code in sklearn to build SPORF and MORF in a highly optimized manner. The changes required to modify the sklearn codebase to implement SPORF are listed below.

### General Notes
- [Cython's documentation](https://cython.readthedocs.io/en/latest/) is a great resource for beginners to learn cython.
- Sklearn's implementation of decision trees is done almost entirely in cython, and more specifically, a no-gil context. To learn more about python's gil, visit this [link](https://realpython.com/python-gil/). This implementation leverages tons of parallelism and C-level speed to build forests quickly, but is difficult to work with. No python objects may be used in no-gil blocks, which means no numpy or python libraries! Arrays are all C-style, and need to be malloc'd and freed. 
--- If you hit any "no-gil" errors in compile time, generally it means you are trying to use a python object in a no-gil block where it is not allowed.

### Oblique Splitter
Sklearn's splitter class must be modified in order to perform oblique splits. These modifications live in [_oblique_splitter.pyx](https://github.com/NeuroDataDesign/manifold_random_forests/blob/sklearn_splitter/oblique_forests/tree/_oblique_splitter.pyx). 

##### Changes required
1. Modify splitRecord struct in [_oblique_splitter.pxd] to hold a projection vector (DTYPE_t*). The projection vector is the best linear combination of features to split on, and needs to be returned to the tree.
2. Add a sample_proj_mat function to the splitter. This function will sample the projection matrix for any tree that applies a transformation to the data at each node, such as SPORF, MORF, etc. This function needs to be written in a no-gil context, so no external python libraries can be used.
3. Modify 


### Oblique Builder

### Oblique Tree

### Current Issues