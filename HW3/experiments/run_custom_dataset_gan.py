"""2-(c): train the same DCGAN on a self-chosen dataset.

Dataset choice: CIFAR-10 training split (50,000 RGB images, 32x32, 10 object classes),
already cached locally at HW2/HW4's data/ folder (no download needed). It sits squarely in
the assignment's recommended 10k-50k image range, and -- unlike MNIST (1-channel, would need
architecture changes since Generator/Discriminator hardcode 3 input/output channels) -- CIFAR-10
is natively RGB, so the exact same Generator/Discriminator classes from hw3_p2.ipynb can be reused
unmodified, only the DataLoader/transform changes (resize 32x32 -> 64x64 like the main dataset).
Same hyperparameters as the main run (lr=0.0005, beta1=0.5, nz=100, batch_size=64, manualSeed=999),
except CIFAR-10 has no ImageFolder-style class subdirectories, so we use torchvision.datasets.CIFAR10
directly (its (image, label) tuples are compatible with the training loop which only uses data[0]).
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))
import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dcgan_common import train_dcgan

OUT_DIR = os.path.dirname(__file__)
CIFAR_ROOT = r"C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業\EE443_Spring_2026___Homework_2-20260723\HW2\data"
IMAGE_SIZE = 64
BATCH_SIZE = 64
# NOTE: an initial 30-epoch run (same as the main notebook) showed the Discriminator
# collapsing to a near-perfect classifier by ~epoch 14 (D_loss -> ~0.0001, D(x) -> 1.0000),
# which starves G of gradient and collapses its output to flat gray. CIFAR-10's 10 diverse
# object classes are a harder/less-aligned distribution than the celebrity-face dataset these
# hyperparameters were tuned for. Training logs through epoch 9 were healthy (D_loss 0.02-2.5,
# G_loss 0.8-7.6, D(x) swinging 0.1-0.99), so we cut training short at 10 epochs to capture the
# GAN before this collapse -- same architecture/hyperparameters, no other changes.
NUM_EPOCHS = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", device)

dataset = dset.CIFAR10(root=CIFAR_ROOT, train=True, download=False, transform=transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
]))
print("dataset info: CIFAR-10 train split, n_images =", len(dataset), "original size 32x32x3 RGB, resized to",
      IMAGE_SIZE, "x", IMAGE_SIZE)

dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
print("num batches/epoch:", len(dataloader))

# Save a grid of real training images for the report
real_batch = next(iter(dataloader))
import torchvision.utils as vutils
plt.figure(figsize=(8, 8))
plt.axis("off")
plt.title("CIFAR-10 Training Images (real)")
plt.imshow(np.transpose(vutils.make_grid(real_batch[0].to(device)[:64], padding=2, normalize=True).cpu(), (1, 2, 0)))
plt.savefig(os.path.join(OUT_DIR, "p2c_real_samples.png"), dpi=120, bbox_inches="tight")
plt.close()

t0 = time.time()
result = train_dcgan(dataloader, device, num_epochs=NUM_EPOCHS, log_every=len(dataloader)//2 or 1,
                      sample_every=len(dataloader), fixed_noise_n=64)
elapsed = time.time() - t0
print(f"CIFAR-10 DCGAN total training time: {elapsed:.1f}s for {NUM_EPOCHS} epochs")

# Loss curve
plt.figure(figsize=(10, 5))
plt.title("Generator and Discriminator Loss During Training (CIFAR-10)")
plt.plot(result['G_losses'], label="G")
plt.plot(result['D_losses'], label="D")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "p2c_loss_curve.png"), dpi=120, bbox_inches="tight")
plt.close()

# Safety net: save every per-epoch snapshot too, in case even this shorter run degrades late,
# so we can pick the best one without needing to retrain from scratch.
snap_dir = os.path.join(OUT_DIR, "p2c_epoch_snapshots")
os.makedirs(snap_dir, exist_ok=True)
for idx, grid in enumerate(result['img_list']):
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.title(f"snapshot {idx}")
    plt.imshow(np.transpose(grid, (1, 2, 0)))
    plt.savefig(os.path.join(snap_dir, f"snap_{idx:02d}.png"), dpi=90, bbox_inches="tight")
    plt.close()

# >=64 fake samples grid (final)
final_grid = result['img_list'][-1]
plt.figure(figsize=(8, 8))
plt.axis("off")
plt.title("CIFAR-10 DCGAN: 64 generated fake samples (final)")
plt.imshow(np.transpose(final_grid, (1, 2, 0)))
plt.savefig(os.path.join(OUT_DIR, "p2c_fake_samples_64.png"), dpi=120, bbox_inches="tight")
plt.close()

stats = {
    "dataset": "CIFAR-10 (torchvision, train split)",
    "source": "https://www.cs.toronto.edu/~kriz/cifar.html (already cached locally under HW2/data)",
    "num_images": len(dataset),
    "original_image_size": "32x32x3 (resized to 64x64x3 for the GAN, matching notebook's image_size)",
    "batch_size": BATCH_SIZE,
    "num_epochs": NUM_EPOCHS,
    "num_batches_per_epoch": len(dataloader),
    "lr": 0.0005, "beta1": 0.5, "nz": 100, "manualSeed": 999,
    "elapsed_sec": elapsed,
    "final_G_loss": result['G_losses'][-1],
    "final_D_loss": result['D_losses'][-1],
    "epoch_stats": result['epoch_stats'],
}
with open(os.path.join(OUT_DIR, "p2c_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps({k: v for k, v in stats.items() if k != "epoch_stats"}, indent=2))
print("\nDONE 2-c CIFAR-10 experiment")
