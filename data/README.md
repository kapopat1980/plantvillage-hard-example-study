# Data

The PlantVillage images are **not redistributed** in this repository. Download them from the original source and
check its licence terms:

* Kaggle copy used in the paper: `abdallahalidev/plantvillage-dataset` (use the **`color`** folder)
* Original release: Hughes & Salathé (2015), arXiv:1511.08060

Expected layout: one sub-folder per class (38 folders, e.g. `Apple___Apple_scab`), 54,305 images in total.

`results/splits/image_index.csv.gz` lists every image (file name relative to the class folder, class, crop, duplicate
cluster id) together with its assignment in the three splits (0 = train, 1 = validation, 2 = test). With the
original images and this index, all splits can be reproduced exactly.
