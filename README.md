# EE443 Spring 2026 — Homework 4

Student ID: [REDACTED]

## Deliverables
- `hw4_diffusion_30percent.ipynb` — Problem 1: Diffusion models
  (Q1 toy 2D DDPM/DDIM; Q2 pixel-space UNet on CIFAR-10; Q3 latent DiT with
  classifier-free guidance). Q2 and Q3(b) are trained for 60 epochs per the
  notebook's bonus instructions (final test losses 0.0615 and 0.3638).
- `hw4_image_classification_30percent_student.ipynb` — Problem 2: ViT
  fine-tuning on Food-101 (final validation accuracy 0.933).
- `hw4_ans.pdf` — Written answers for all problems (P1, P2, P3 Transformer,
  P4 prompt engineering with Google Gemini experiments), including figures,
  tables, and the full chatbot conversation screenshots for P4.

## Environment notes
Run locally on Windows 11 (Python 3.11, PyTorch 2.7.1+cu118) with an NVIDIA
GeForce RTX 5070 Ti. Three environment-specific adjustments were needed and
are safe to drop on other machines (e.g. Colab):
- `attn_implementation="eager"` when loading the ViT (this GPU's fused SDPA
  kernels are incompatible with sm_120 and flood the log with FATAL lines);
  the diffusion notebook likewise uses a plain matmul attention implementation.
- `transformers` pinned to 4.57.6: transformers 5.x silently re-initializes the
  entire ViT backbone for `google/vit-base-patch16-224-in21k` (legacy weight
  names have no conversion mapping), which turns "fine-tuning" into training
  from scratch without any error.
- Dataset loaded as `ethz/food101` (newer `huggingface_hub` requires the
  namespaced dataset id).

The diffusion notebook depends on the course-provided `deepul` package
(https://github.com/rll/deepul), installed separately; it is not committed here.
