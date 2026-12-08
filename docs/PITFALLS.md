# Pitfall: chained duplicate clusters can distort a cluster-aware split

Near-duplicate clusters are built from pairwise links (perceptual hash, Hamming distance <= 6) and then taken as
connected components. Chaining can merge many similar but distinct images into one giant cluster. In PlantVillage the
Soybean healthy class (5,090 images) produced a single cluster of 3,483 images (68% of the class); the five largest
clusters hold 4,601 images (8.5% of the data).

**What went wrong in the first version.** Clusters were assigned first-fit to the test set until its quota was filled.
The 3,483-image cluster landed entirely in the test set in all three splits, so the test set had 13,914 images (25.6%
instead of 20%) and 29% of them were soybean images (soybean is 9.4% of the dataset). Headline accuracy was therefore
weighted towards one class, and the "split variance" study was biased because all splits shared that cluster.

**Fix used for all reported results.** A cluster larger than its class's validation quota is always assigned to
training; test and validation are filled from the remaining (smaller) clusters in random order, accepting an overshoot of
at most 15% (test) or 30% (validation) of the quota. Result: 37,965 / 5,450 / 10,890 images (69.9 / 10.0 / 20.1%), every
class has 20.0-21.0% of its images in test, no cluster spans two partitions.

| Test accuracy (%) | MobileNetV3 | ResNet-50 | ConvNeXt-Tiny | ViT-S |
| --- | --- | --- | --- | --- |
| first-fit split (discarded) | 99.53 | 99.61 | 99.77 | 99.81 |
| corrected split (reported) | 99.49 | 99.47 | 99.72 | 99.79 |

The legacy rule remains available (`make_split(..., rule="first_fit")`) so that the discarded splits can be regenerated;
`tests/test_reproduce_splits.py` checks the corrected splits.

**Recommendation.** Always inspect the cluster-size distribution and the per-class test share of a cluster-aware split,
and keep very large clusters out of the test set.
