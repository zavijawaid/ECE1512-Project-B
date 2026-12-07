# ECE1512 Project B – Image Restoration & DNN-Based Image Compression

This repository contains the implementation and evaluation of deep neural networks for JPEG image restoration and learned image compression. The project investigates the use of a residual convolutional neural network (CNN) to reduce JPEG compression artifacts and a learned image compression model based on Differentiable Vector Quantization for Rate-Distortion Optimization (RDVQ).

## 1. Project Overview

JPEG compression reduces image file size by discarding information during quantization. At lower quality factors, this process introduces visible compression artifacts, including blocking, blurring, and ringing. The first part of this project implements a residual CNN to improve the quality of JPEG-decoded images without increasing the original compressed bitrate. The second part investigates learned image compression using a neural encoder, a learned codebook, entropy coding, and a neural decoder. The learned compression model is compared against conventional JPEG compression, and ablation experiments are conducted to investigate the effects of codebook size and rate multiplier on rate-distortion performance.

## 2. Repository Structure

```text
ECE1512-Project-B/
│
├── jpeg_restoration_notebook/
│   ├── JPEG_Restoration_Student.ipynb
│   │   └── Residual CNN image restoration implementation
│   ├── Supporting Python files
│   ├── requirements.txt
│   └── runs/
│       ├── spatial_only/
│       │   └── Model checkpoints and training history
│       └── results/
│           └── Evaluation metrics and reconstruction figures
│
├── dnn_compression_notebook/
│   ├── DNN_Compression_Student.ipynb
│   │   └── Learned image compression implementation
│   ├── Supporting Python files
│   ├── requirements.txt
│   └── Experimental results
│
└── README.md
```

## 3. Installation and Setup

Download the datasets provided with the ECE1512 Project B starter code.

**Dataset download:** [https://huggingface.co/datasets/LeonYe/ADPPatches]

Extract the datasets and configure the dataset directory paths in the corresponding notebooks.

Install the required Python dependencies using the `requirements.txt` file provided in each experiment directory:

```bash
pip install -r requirements.txt
```

The experiments can be executed locally or through Google Colab. GPU acceleration is recommended for model training.

## 4. Running the Experiments

### 4.1 DNN-Based Image Restoration

Open:

```text
jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb
```

This notebook implements a residual CNN that learns to reduce compression artifacts introduced by JPEG compression.

To reproduce the restoration experiment:

1. Install the required dependencies.
2. Configure the project and dataset directory paths using `PROJECT_DIR` and `DATA_ROOT`.
3. Set the experiment mode to `full`.
4. Configure the training and testing JPEG quality factors.
5. Run the implementation correctness checks.
6. Train the residual CNN for three epochs.
7. Select the best checkpoint using validation PSNR.
8. Evaluate the selected checkpoint on the held-out test set.
9. Generate quantitative evaluation results and qualitative reconstruction examples.

The following configuration is used:

```python
MODE = "full"
TRAIN_MODELS = True
SEED = 42

TRAIN_QUALITIES = [10, 15, 20, 25, 30]
TEST_QUALITIES = [10, 15, 20, 25, 30, 40, 50]
```

To evaluate the existing trained model without retraining, set:

```python
TRAIN_MODELS = False
```

Ensure that the saved model checkpoint and configuration files are available in `runs/spatial_only/`.

#### Training Configuration

| Parameter | Value |
|---|---|
| Training images | 12,616 |
| Validation images | 1,576 |
| Test images | 1,576 |
| Patch size | 256 × 256 |
| Batch size | 16 |
| Convolutional layers | 5 |
| Intermediate feature channels | 32 |
| Trainable parameters | 29,507 |
| Training epochs | 3 |
| Optimizer | AdamW |
| Initial learning rate | 2e-4 |
| Weight decay | 1e-4 |
| Learning rate scheduler | Cosine annealing |
| Loss function | L1 |
| Training JPEG qualities | 10, 15, 20, 25, 30 |
| Testing JPEG qualities | 10, 15, 20, 25, 30, 40, 50 |
| JPEG chroma sampling | 4:4:4 |
| Random seed | 42 |
| Checkpoint selection | Validation PSNR |

The best-performing checkpoint is selected based on validation PSNR rather than simply using the model from the final training epoch.

### 4.2 DNN-Based Image Compression

Open:

```text
dnn_compression_notebook/DNN_Compression_Student.ipynb
```

This notebook implements a learned image compression model based on RDVQ.

The model consists of a neural encoder, a learned vector quantization codebook, an entropy model, and a neural decoder. The encoder transforms input images into latent representations, which are quantized into discrete codebook indices and entropy-coded to generate a compressed bitstream.

To reproduce the learned compression experiments:

1. Install the required dependencies.
2. Configure the project and dataset directory paths.
3. Initialize the learned image compression model.
4. Configure the codebook size and rate multiplier.
5. Train the model using the rate-distortion objective.
6. Evaluate the trained model using hard codebook assignments.
7. Encode and decode the compressed bitstreams.
8. Compare the learned compression model against JPEG using the same test images.
9. Conduct the ablation experiments and generate rate-distortion curves and reconstruction examples.

#### Experimental Configuration

The learned compression model is evaluated on 256 held-out RGB test images of size 64 × 64.

Two controlled ablation experiments are conducted:

- **Codebook size:** Investigates how the number of available codebook vectors affects reconstruction quality and compressed bitrate.
- **Rate multiplier:** Investigates how the weighting of the rate term in the training objective affects the rate-distortion trade-off.

The baseline and ablation configurations are defined in the notebook.

## 5. Model Evaluation

Both the image restoration and learned image compression models are evaluated using the following metrics:

- **Peak Signal-to-Noise Ratio (PSNR):** Measures reconstruction quality based on the pixel-wise error between the original and reconstructed images.
- **Structural Similarity Index Measure (SSIM):** Measures structural similarity between the original and reconstructed images.
- **Bits per pixel (BPP):** Measures the number of bits required to represent each pixel of the compressed image.

### Image Restoration

The residual CNN is compared against JPEG-decoded images at quality factors of 10, 15, 20, 25, 30, 40, and 50. Quality factors of 40 and 50 are not encountered during training and are used to evaluate the generalization capabilities of the restoration model.The JPEG bitrate remains unchanged because the residual CNN operates on the decoded image rather than modifying the compressed JPEG bitstream.

### Learned Image Compression

The learned compression model and its ablation configurations are compared against conventional JPEG compression using the same held-out test images. The bitrate is calculated from the generated compressed bitstream rather than relying solely on the estimated bitrate used during training. Rate-distortion curves and qualitative reconstruction examples are used to evaluate the trade-off between reconstruction quality and compressed bitrate.

## 6. Saved Results

### 6.1 Image Restoration Results

The restoration results are stored in:

```text
jpeg_restoration_notebook/runs/
```

The trained model checkpoints and training history are stored in:

```text
runs/spatial_only/
├── best.pt
├── last.pt
├── config.json
└── history.json
```

The quantitative and qualitative evaluation results are stored in:

```text
runs/results/
├── metrics_long.csv
├── metrics_table.csv
├── gains_over_jpeg.csv
├── quality_curves.png
└── Qualitative reconstruction figures
```

The saved results include:

- Training loss and validation metrics.
- JPEG and CNN-restored PSNR and SSIM values.
- JPEG bitrate measurements.
- PSNR and SSIM improvements over JPEG.
- Performance comparisons across JPEG quality factors.
- Qualitative reconstruction examples for test image samples 000, 010, and 050 at quality factors of 10, 20, and 30.

The saved checkpoints allow the restoration model to be evaluated without retraining.

### 6.2 Learned Image Compression Results

The learned image compression results include:

- Quantitative comparisons against JPEG compression.
- PSNR, SSIM, and bitrate measurements.
- Codebook size ablation results.
- Rate multiplier ablation results.
- Rate-distortion curves.
- Qualitative reconstruction examples.

These results are used to evaluate the performance of the learned compression model and investigate the effects of different model configurations.

## 7. Code Reproducibility Checklist

This repository and the project report are separate artifacts. Following the Machine Learning Reproducibility Checklist guidelines, the following materials and experimental details are provided:

- [x] **Training code:** The residual CNN and learned image compression implementations are provided in their respective Jupyter notebooks.
- [x] **Evaluation code:** Evaluation procedures for PSNR, SSIM, and BPP are included.
- [x] **Dependencies:** Required Python packages are listed in the corresponding `requirements.txt` files.
- [x] **Reproduction instructions:** Instructions for configuring dataset paths and running the experiments are provided in this README.
- [x] **Dataset splits:** Training, validation, and test dataset configurations are documented.
- [x] **Training configuration:** Model architectures, hyperparameters, image sizes, and training settings are documented.
- [x] **Random seeds:** Random seed settings are specified in the notebooks.
- [x] **JPEG settings:** JPEG quality factors and chroma sampling settings are documented.
- [x] **Model selection:** The restoration checkpoint is selected based on validation PSNR.
- [x] **Codebook settings:** Codebook configurations and rate multipliers are specified in the learned compression notebook.
- [x] **Rate accounting:** Bitrate is calculated using the compressed bitstreams during evaluation.
- [ ] **Index-decoding checks:** Confirm that the bitstream encoding and decoding correctness checks are included.
- [x] **Experimental results:** Quantitative evaluation results, performance plots, and qualitative reconstruction examples are provided.

## 8. Notes

- The datasets must be downloaded separately and configured before running the notebooks.
- A GPU is recommended to accelerate model training.
- The completed Jupyter notebooks are the primary entry points for reproducing the experiments.
- The JPEG restoration model improves decoded image quality without increasing the original compressed bitrate.
- The learned compression model generates compressed bitstreams using quantized codebook indices.
- All learned compression configurations and JPEG should be evaluated using the same test images to ensure a fair comparison.
- Additional implementation details, experimental analysis, and limitations are discussed in the accompanying project report.

## 9. References

**[1]** J. Ballé, V. Laparra, and E. P. Simoncelli, "End-to-end Optimized Image Compression," arXiv:1611.01704, 2016.

**[2]** D. Minnen, J. Ballé, and G. D. Toderici, "Joint Autoregressive and Hierarchical Priors for Learned Image Compression," *Advances in Neural Information Processing Systems*, vol. 31, 2018.

**[3]** D. He et al., "ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.

**[4]** S. Jiang, W. Long, M. Han, Z. Chen, C. Zhu, and S. Gu, "Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 14440–14450, 2026.

**[5]** University of Toronto, "ECE1512 Project B: Starter Code," ECE1512 course materials, University of Toronto, Toronto, ON, Canada, 2026. [Jupyter Notebook].
