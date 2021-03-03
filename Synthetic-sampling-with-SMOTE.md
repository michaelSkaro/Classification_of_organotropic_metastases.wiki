# Using Synthetic minority over sampling technique:
 ## The SMOTE algorithm.
    The maths 🔢 
    ### Synthetic Minority Oversampling Technique: A library for solving imbalanced data representation
      



      ```python
      sudo pip install imbalanced-learn
      ```
      
      ### Read in the data to fit

      ```python
      X = pd.read_csv("RNAExpression_6_cancer_types_TCGA.csv")
      ```
      
      ###Trace clustering in multidimensional space
      ```python
      time_start = time.time()
      tsne = TSNE(n_components=2, verbose=1, perplexity=40, n_iter=300)
      tsne_results = tsne.fit_transform(X)
      print("t-SNE done! Time elapsed: {} seconds".format(time.time() - time_start))

      sns.set_context("paper")
      sns.set(rc={"figure.figsize": (11.7, 8.27)})
      palette = sns.color_palette("bright", 6)
      sns.set_style("ticks")


      sns_plt = sns.scatterplot(
        tsne_results[:, 0],
        tsne_results[:, 1],
        hue=y,
        legend="full",
        palette=palette,
        alpha=1.0,
        )
        ```
        ![Unbalanced Bladder tumors metastasizing to lung vs. Bladder tumors metastasizing to lungs](https://https://github.com/michaelSkaro/Classification_of_organotropic_metastases/blob/master/imgaes/TSNE_BLCA_unbalanced.pdf)



 ## Look at the shape of the data to construct the input layer.
 print("We have {} instances of data with {} variables".format(*X.shape))
      
    ### SMOTE for Balancing Data


 ## Flavors of SMOTE for RNA transcript profiling data.
 ## Troubleshooting sample bridges.
 ## How much is too much?

