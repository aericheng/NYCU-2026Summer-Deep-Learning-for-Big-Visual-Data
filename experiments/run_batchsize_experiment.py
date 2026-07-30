"""2-(b): batch size 4 vs 256 comparison, same DCGAN architecture/hyperparams as hw3_p2.ipynb
(lr=0.0005, beta1=0.5, nz=100, manualSeed=999), only batch_size differs from the main run (64).
Saves loss curves + fake-sample grids per batch size, plus a JSON of per-epoch stats.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dcgan_common import train_dcgan

OUT_DIR = os.path.dirname(__file__)
DATAROOT = r"C:\Users\user\.cache\kagglehub\datasets\chengyenchrisyang\mini-celeba-for-gan\versions\2\mini-CelebA-HQ-img-for-GAN"
IMAGE_SIZE = 64

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", device)


def make_loader(batch_size):
    dataset = dset.ImageFolder(root=DATAROOT, transform=transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)


def run_one(batch_size, num_epochs):
    print(f"\n===== batch_size={batch_size}, num_epochs={num_epochs} =====")
    dataloader = make_loader(batch_size)
    print("num batches/epoch:", len(dataloader))
    t0 = time.time()
    result = train_dcgan(dataloader, device, num_epochs=num_epochs, log_every=max(1, len(dataloader)//4),
                          sample_every=max(1, len(dataloader)))
    elapsed = time.time() - t0
    print(f"batch_size={batch_size} total training time: {elapsed:.1f}s")

    # Loss curve
    plt.figure(figsize=(10, 5))
    plt.title(f"G/D Loss During Training (batch_size={batch_size})")
    plt.plot(result['G_losses'], label="G", alpha=0.8)
    plt.plot(result['D_losses'], label="D", alpha=0.8)
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    loss_path = os.path.join(OUT_DIR, f"p2b_loss_bs{batch_size}.png")
    plt.savefig(loss_path, dpi=120, bbox_inches="tight")
    plt.close()

    # Fake sample grid (final)
    final_grid = result['img_list'][-1]
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title(f"Fake samples (batch_size={batch_size}, final)")
    plt.imshow(np.transpose(final_grid, (1, 2, 0)))
    grid_path = os.path.join(OUT_DIR, f"p2b_fake_samples_bs{batch_size}.png")
    plt.savefig(grid_path, dpi=120, bbox_inches="tight")
    plt.close()

    stats = {
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "num_batches_per_epoch": len(dataloader),
        "total_iters": len(result['G_losses']),
        "elapsed_sec": elapsed,
        "final_G_loss": result['G_losses'][-1],
        "final_D_loss": result['D_losses'][-1],
        "G_loss_mean_last20pct": float(np.mean(result['G_losses'][-max(1, len(result['G_losses'])//5):])),
        "D_loss_mean_last20pct": float(np.mean(result['D_losses'][-max(1, len(result['D_losses'])//5):])),
        "G_loss_std_last20pct": float(np.std(result['G_losses'][-max(1, len(result['G_losses'])//5):])),
        "D_loss_std_last20pct": float(np.std(result['D_losses'][-max(1, len(result['D_losses'])//5):])),
        "epoch_stats": result['epoch_stats'],
    }
    with open(os.path.join(OUT_DIR, f"p2b_stats_bs{batch_size}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "epoch_stats"}, indent=2))
    return stats


if __name__ == "__main__":
    all_stats = []
    # Empirically timed first (time_estimate_bs.py): bs=4 ~11.6s/epoch, bs=256 ~3s/epoch on this GPU,
    # so 30 epochs is cheap for both (~6 min and ~1.5 min respectively) -> keep num_epochs=30 to match
    # the main run (batch_size=64) exactly, giving a fair, controlled comparison (same epochs/data exposure).
    all_stats.append(run_one(batch_size=4, num_epochs=30))
    all_stats.append(run_one(batch_size=256, num_epochs=30))
    with open(os.path.join(OUT_DIR, "p2b_summary.json"), "w") as f:
        json.dump(all_stats, f, indent=2)
    print("\nDONE 2-b experiments")
