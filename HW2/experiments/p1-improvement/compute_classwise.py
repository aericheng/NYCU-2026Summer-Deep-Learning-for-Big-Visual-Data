"""Load the best-config checkpoint (rung6, seed=5201314) and print class-wise test accuracy."""
import torch
import common as C

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_, _, test_loader = C.get_loaders(batch_size=256, augment=True, normalize=True, num_workers=0)

model = C.build_model('resnet18').to(device)
model.load_state_dict(torch.load('ckpt_rung6_final_90ep_seed5201314.pt', map_location=device))
model.eval()

overall_acc, _ = C.evaluate(model, test_loader, device)
print(f'Overall test accuracy: {overall_acc*100:.2f}%')

cw = C.classwise_accuracy(model, test_loader, device)
print('\nClass-wise accuracy:')
for cls, acc in cw.items():
    print(f'  {cls:8s} {acc:5.1f}%')
