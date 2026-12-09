# [Advanced ML Tutorial](https://github.com/123bruke/Advanced_ML_tutorial)

Learn essential machine-learning concepts through simple, runnable Python and Jupyter Notebook examples.

---

# [**Machine Learning Fundamentals**](https://github.com/123bruke/Advanced_ML_tutorial)

This repository contains small Python examples for exploring machine-learning concepts, including image compression with singular value decomposition (SVD), principal component analysis (PCA), softmax, gradient checking, and neural-network training.

## [**Summary**](https://github.com/123bruke/Advanced_ML_tutorial)

This project is a compact learning repository for understanding foundational machine-learning ideas through practical examples.

The examples cover:

- Image compression using SVD
- Dimensionality reduction using PCA
- Softmax and cross-entropy
- Analytical and numerical gradients
- Forward propagation and backpropagation

The examples are easy to follow and are suitable for students and beginners who want hands-on experience with classic ML techniques.

---

# [**File Project Guide**](https://github.com/123bruke/Advanced_ML_tutorial)

## [**Notebook Projects**](https://github.com/123bruke/Advanced_ML_tutorial)

### Recent Additions

<details>
<summary><a href="https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Quantizations.ipynb">Quantizations.ipynb</a></summary>

Demonstrates model quantization concepts, including symmetric INT8/INT4 quantization and dequantization, quantization-error visualization, and PyTorch dynamic quantization and quantization-aware training examples.

</details>

<details>
<summary><a href="https://github.com/123bruke/Advanced_ML_tutorial/blob/main/mlflow.ipynb">mlflow.ipynb</a></summary>

Builds a football match outcome prediction workflow: collects historical match data, creates form-based features, trains and evaluates XGBoost models, and uses MLflow to track experiments, metrics, and model artifacts.

</details>

### [Image Generation Testing](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Image_generation_test.ipynb)

Explores image-generation workflows and notebook-based visual experiments.

### [Image Generation Testing — Copy](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Image_generation_test%20%281%29.ipynb)

A second version of the image-generation notebook with additional experiments or revised output.

### [Gene Machine Learning Task](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Gene_ML_Task.ipynb)

A machine-learning exercise involving gene-related data and practical model-development tasks.

### [Untitled Notebook 2](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Untitled2.ipynb)

An exploratory notebook containing experimental machine-learning code.

### [Untitled Notebook 3](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Untitled3.ipynb)

A second general experimentation notebook for developing or testing tutorial ideas.

### [Untitled Notebook 4](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Untitled4%20%281%29.ipynb)

A saved copy of an Untitled machine-learning notebook containing additional work.

### [Untitled Notebook 13](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/Copy_of_Untitled13.ipynb)

A notebook copy focused on image compression and matrix decomposition experiments.

---

## [**Python Projects**](https://github.com/123bruke/Advanced_ML_tutorial)

### [SVD and PCA Examples](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/copy_of_untitled13.py)

Uses **Singular Value Decomposition** to compress RGB images and reduce datasets.

Key topics include:

- Loading images from the internet or locally
- Processing the red, green, and blue color channels
- Reconstructing images using selected singular values
- Measuring reconstruction error
- Applying PCA to the Iris dataset
- Visualizing reduced-dimensional data
- Comparing explained variance

### [Day One Tutorial](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/day1.py)

Introduces the basic concepts used in neural-network classification:

- **Softmax** probability conversion
- **Cross-entropy** loss
- **One-hot labels**
- **Analytical gradients**
- **Numerical gradient checking**

It compares calculated gradients with finite-difference approximations.

### [Gradient Implementation](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/imp.py)

Demonstrates that an analytical gradient can be verified numerically.

The script calculates:

- Stable softmax probabilities
- Cross-entropy loss
- The analytical gradient `p - y`
- The numerical gradient using small changes in logits
- The maximum difference between both results

### [Backpropagation Example](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/back.py)

Demonstrates a complete two-layer neural-network calculation.

It includes:

- Forward propagation
- ReLU activation
- Stable softmax
- Cross-entropy loss
- Manual backpropagation
- Weight and bias gradients
- Numerical gradient checking

---

## [**Concept Notes**](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/concept-notes.md)

### [Softmax and Cross-Entropy](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/concept-notes.md#day1py--softmax-cross-entropy-and-gradient-checking)

Explains logits, probability conversion, one-hot labels, loss calculation, and gradient comparison.

### [Analytical Versus Numerical Gradients](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/concept-notes.md#imppy--analytical-versus-numerical-gradients)

Explains how to verify mathematical derivatives using finite-difference calculations.

### [Forward and Backward Propagation](https://github.com/123bruke/Advanced_ML_tutorial/blob/main/concept-notes.md#backpy--forward-propagation-and-backpropagation)

Explains neural-network layers, the ReLU activation function, softmax loss, and the chain rule used in backpropagation.

---

# [**Technologies Used**](https://github.com/123bruke/Advanced_ML_tutorial)

- [NumPy](https://numpy.org/) — arrays and matrix calculations
- [Matplotlib](https://matplotlib.org/) — graphs and image visualization
- [Pillow](https://python-pillow.org/) — loading and saving images
- [Scikit-learn](https://scikit-learn.org/) — Iris dataset and machine-learning utilities
- [Jupyter Notebook](https://jupyter.org/) — interactive notebook experiments

---

# [**Requirements**](https://github.com/123bruke/Advanced_ML_tutorial)

Install the required Python packages:

```bash
python -m pip install numpy matplotlib pillow scikit-learn
```

The image-compression examples may download an image from the internet. An internet connection is needed unless the code is changed to use a local image.

---

# [**Project Repository**](https://github.com/123bruke/Advanced_ML_tutorial)

View the complete source code, notebooks, tutorials, and concept explanations in the repository.
