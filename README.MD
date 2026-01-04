# Deep Learning Project: AI-Powered Image Similarity Search and Recommendation System 

A brief description of what this project does

This project implements an similar image retrieval system using deep learning.
A convolutional neural network is trained on the CIFAR-10 dataset using triplet loss
to learn similarity between images, enabling efficient image retrieval using
cosine similarity.

The entire pipeline is implemented and demonstrated in a single Jupyter Notebook.

---

## Project Overview

Traditional text based image searching is not optimized for similarity-based image retrieval tasks. This project addresses that limitation by learning an embedding space where visually similar images are closer together and dissimilar images are farther apart.

The system supports:
- Image retrieval within the CIFAR-10 dataset
- Class-based query image selection
- External image search (images outside CIFAR-10)
- Top-K similarity search using cosine similarity
- Retrieval evaluation using Recall@K metrics

---

## Dataset

- **CIFAR-10 Dataset**
  - 10 object classes
  - Total 60,000 (32x32) colour images, with 6,000 images per class
  - Used for training, testing, gallery, and query splits
- **External Images**
  - Any external image can be used as a query after resizing and normalization

Note: The CIFAR-10 dataset is not included in this repository and is downloaded
automatically using TensorFlow utilities.

---

## Methodology

1. A convolutional neural network is trained using **triplet loss** to learn
   similarity-aware image embeddings.
2. Each image is mapped to a **128-dimensional L2-normalized embedding vector**.
3. Gallery image embeddings are precomputed and indexed.
4. Query images retrieve the most similar images using **cosine similarity**.
5. Retrieval performance is evaluated using **Recall@1 and Recall@5**.

---

## Features

- Triplet-loss-based deep metric learning
- CNN-based embedding model
- Cosine similarity search
- Class-based query image selection
- External image similarity search
- Recall@K evaluation
- End-to-end implementation in Jupyter Notebook

---

## How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Open the Notebook

```bash
jupyter notebook similar-image-retrival-with-triplet-model.ipynb
```

### 3. Run all cells sequentially
The notebook is logically organized and should be executed from top to bottom.

### 4. External Image Search
The project supports querying images outside the CIFAR-10 daataset. External images are resized and normalized to match the training input format before embedding. Teh same trained model is used to generate embedding and perform similarity search against the CIFAR-10 gallery.

### 5. Results

The model achieves strong retrieval performance on CIFAR-10
Recall@1 and Recall@5 metrics demonstrate effective similarity learning
External image queries retrieve visually similar gallery images when domain
similarity exists


## Limitations and Future Work

The current system is trained on the CIFAR-10 dataset, which consists of
low-resolution (32×32) images. Although images are resized during preprocessing,
the limited visual detail restricts the model’s ability to learn fine-grained
semantic features, particularly for visually complex classes such as *cat*.
This results in comparatively lower Recall@K performance for certain classes.

Additionally, the model was trained under limited computational resources,
which constrained the depth of the network, batch size, and training duration.
These factors can affect convergence quality and overall retrieval performance.

Future improvements include training on higher-resolution and more diverse
datasets, applying stronger data augmentation and hard-negative mining strategies,
and leveraging more powerful GPU resources to enable deeper architectures and
longer training schedules. These enhancements are expected to improve embedding
discriminability and class-wise retrieval performance, especially for challenging
categories.