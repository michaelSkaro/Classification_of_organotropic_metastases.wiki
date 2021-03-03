# Using Synthetic minority over sampling technique:
 ## The SMOTE algorithm.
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
        ![Unbalanced](https://github.com/michaelSkaro/Classification_of_organotropic_metastases/blob/master/imgaes/TSNE_BLCA_unbalanced.pdf)

### Balance Data set
```python
        def label_sample (row):
   if row['labels'] == "Bladder":
      return 'Negative'
   if row['labels'] == "Bone":
      return 'Negative'
   if row['labels'] == "Prostate":
      return 'Negative'
   if row['labels'] == "Lymph Node":
      return 'Negative'
   if row['labels'] == "Liver":
      return 'Negative'
   if row['labels'] == "Lung":
      return 'Positive'
   if row['labels'] == "Pelvis":
      return 'Negative'
   return 'Other'

X['pos_neg'] = X.apply (lambda row: label_sample(row), axis=1)

# Look at the shape of the data to construct the input layer.
print("We have {} instances of data with {} variables".format(*X.shape))


organs = np.array(X.pop("labels"))
y = np.array(X.pop("pos_neg"))
samples = np.array(X.pop("barcode"))

#summarize class distribution
counter = Counter(y)
print(counter)
# define pipeline
# transform the dataset
oversample = SMOTE()
X, y = oversample.fit_resample(X, y)
```

![Balanced](https://github.com/michaelSkaro/Classification_of_organotropic_metastases/blob/master/imgaes/TSNE_BLCA_Lung_No_feature.pdf)

 ## Look at the shape of the data to construct the input layer.
 print("We have {} instances of data with {} variables".format(*X.shape))
      
    ### SMOTE for Balancing Data


 ## Flavors of SMOTE for RNA transcript profiling data.
 ## Troubleshooting sample bridges.
 ## How much is too much?

