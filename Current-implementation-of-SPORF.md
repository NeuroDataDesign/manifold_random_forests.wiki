The current implementation of SPORF is located on the **main** branch of the repository.

### USAGE
The usage of SPORF is the same as scikit-learn's Random Forest algorithm, but with two extra parameters. These parameters are implemented in the same way as [RerF](https://sporf.neurodata.io/reference.html)
1. **max_features** is a float (0.0, 1.0) that controls the output dimension of SPORF after applying the projection matrix. Specifically, the output dimension is equal to int(max_features * n_features), where n_features is the number of features of the data.
2. **feature_combinations** is a float (0.0, n_features) that controls the average number of features to consider at a split. 

To build and run SPORF, simply use the following commands:
> from oblique_forests.sporf import ObliqueForestClassifier

> clf = ObliqueForestClassifier(**params)

> clf.fit(X_train, y_train)

> y_predict = clf.predict(X_test)

For speed, I highly recommend setting the parameter n_jobs=-1 to use all available threads. 

### IMPLEMENTATION
There are four components that make up SPORF: a splitter, builder, tree, and forest. Each component's current implementation on the main branch is detailed below. Many of these will change when developing a sklearn PR ready SPORF. 

##### Oblique Splitter
The oblique splitter is a class that selects the next best oblique split of the data when building the tree. Located in [oblique_tree.py](https://github.com/NeuroDataDesign/manifold_random_forests/blob/master/oblique_forests/tree/oblique_tree.py), the oblique splitter has three functions: *sample_proj_mat*, *leaf_label_proba*, and *split*. *sample_proj_mat* is a function called at the beginning of each split to sample a new projection matrix. 

##### Oblique Builder

##### Oblique Tree

##### Forest Algorithm



