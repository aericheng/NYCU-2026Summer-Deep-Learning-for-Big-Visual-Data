# Deep Learning for Big Visual Data — NYCU, Summer 2026

國立陽明交通大學「視覺大數據的深度學習」課程作業集

## Course Info ｜ 課程資訊

- **Institution:** National Yang Ming Chiao Tung University (NYCU 國立陽明交通大學)
- **Semester:** Summer 2026（114學年度暑期）
- **Course:** Deep Learning for Big Visual Data 視覺大數據的深度學習, Institute of Artificial Intelligence Innovation, 3 credits
- **Instructors:** 黃正能 Jenq-Neng Hwang · 廖元甫 Yuan-Fu Liao
- **Field:** Deep learning / computer vision

## Overview

This repository collects four homework assignments from the NYCU EE443 Deep
Learning for Big Visual Data summer course, spanning the deep learning
workflow end to end: fundamentals and GPU tooling (NVIDIA DLI hands-on units
plus a from-scratch comparison of local and remote GPU execution
environments), convolutional and residual-network image classification
together with audio classification and Detectron2 object detection, U-Net
semantic segmentation and DCGAN image generation, and diffusion models
(DDPM/DDIM, latent DiT) alongside Vision Transformer fine-tuning. Each
assignment is implemented and run end-to-end in PyTorch, with written reports
documenting methodology, ablations, and results.
本作業集涵蓋深度學習基礎與 GPU 環境建置、CNN／ResNet 影像分類與物件偵測、語意分割與生成式對抗網路、擴散模型與 Vision Transformer 微調等主題，皆以 PyTorch 實作並完整執行。

## Contents ｜ 內容

| Folder | Topic | Summary |
|--------|-------|---------|
| [HW1](HW1/) | NVIDIA DLI Fundamentals of Deep Learning & GPU Environment Setup（NVIDIA DLI 深度學習基礎與 GPU 環境建置） | Written report and execution logs/figures documenting the NVIDIA DLI Fundamentals of Deep Learning course units (MNIST MLP, ASL image classification with CNN and data augmentation, VGG16 transfer learning for dog recognition and a six-class fruit-freshness assessment, BERT masked-LM/QA demos), plus a self-directed comparison of four GPU execution environments — a local RTX 5070 Ti workstation, Google Colab, a remote course GPU server over SSH with port forwarding, and notebook-to-script background execution — with full benchmark results and a written analysis report. |
| [HW2](HW2/) | CNN/ResNet, Audio Classification & Object Detection（CNN／ResNet、聲音分類與物件偵測） | From-scratch ResNet-18 on CIFAR-10 (94.03% test accuracy after an ablation-driven architecture/schedule search), animal-sound classification with SVM/MLP on MFCC features (5-fold CV, an extended pipeline reaching over 0.81 accuracy), a PyTorch MLP on MNIST, and Faster R-CNN object detection with Detectron2 (R50-FPN vs. R101-FPN comparison). |
| [HW3](HW3/) | U-Net Segmentation & DCGAN（U-Net 語意分割與 DCGAN） | A 3-level U-Net with Dice loss for face-parsing semantic segmentation on Mini CelebA Mask (AP 0.9344), DCGAN face generation on mini-CelebA, plus standalone batch-size ablation and a DCGAN trained on a self-chosen dataset (CIFAR-10); includes a written problem set on RoIAlign / instance segmentation. |
| [HW4](HW4/) | Diffusion Models & Vision Transformer Fine-tuning（擴散模型與 Vision Transformer 微調） | A diffusion-model suite spanning a toy 2D DDPM/DDIM, a pixel-space UNet DDPM on CIFAR-10, and a latent diffusion transformer (DiT) with classifier-free guidance; ViT fine-tuning on Food-101 image classification (93.3% validation accuracy); written problems on Transformers and LLM prompt engineering. |

## Notes

Each `HW*/` folder is self-contained and keeps its own original README —
please refer to the subfolder README before running any code. Commit history
for each assignment has been preserved from its original individual
repository. HW1's NVIDIA DLI course notebooks (the proprietary *Fundamentals
of Deep Learning* teaching material) are not included in this public
repository; HW1 retains only original work — the GPU-environment
implementation, scripts, benchmark figures, logs, and written reports (in
Markdown). HW2–HW4 each ship a full written-answer report (`hw*_ans.pdf`)
alongside the assignment notebooks and, where applicable, standalone
experiment scripts and results for instructor-invited accuracy-improvement
follow-ups (HW2, HW3) — see each subfolder for details.
