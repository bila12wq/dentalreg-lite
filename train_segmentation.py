"""Train SegNet (tooth vs gum) on synthetic arches, report held-out accuracy / IoU, save an OpenCV figure."""
import argparse, numpy as np, torch, json, time
from dentalreg.synth import make_seg_sample
from dentalreg.models import SegNet
from dentalreg.viz import save_segmentation_figure

p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=600); p.add_argument("--batch", type=int, default=16)
a = p.parse_args()
torch.manual_seed(0); torch.set_num_threads(1)
rng = np.random.default_rng(0)
net = SegNet(); opt = torch.optim.Adam(net.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
t0 = time.time()
for step in range(1, a.steps + 1):
    b = [make_seg_sample(rng) for _ in range(a.batch)]
    X = torch.from_numpy(np.stack([x for x, _ in b])); Y = torch.from_numpy(np.stack([y for _, y in b]))
    loss = torch.nn.functional.cross_entropy(net(X), Y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 100 == 0:
        print(f"step {step:4d} loss {loss.item():.4f} {time.time()-t0:4.0f}s", flush=True)

net.eval(); trng = np.random.default_rng(12345)
test = [make_seg_sample(trng) for _ in range(100)]
inter = union = correct = total = 0
with torch.no_grad():
    for i, (x, y) in enumerate(test):
        pr = net(torch.from_numpy(x)[None]).argmax(1)[0].numpy()
        inter += ((pr == 1) & (y == 1)).sum(); union += ((pr == 1) | (y == 1)).sum()
        correct += (pr == y).sum(); total += y.size
        if i < 2: save_segmentation_figure(f"outputs/seg_example_{i}.png", x, y, pr)
r = {"accuracy": float(correct / total), "tooth_iou": float(inter / union)}
json.dump(r, open("outputs/segmentation_results.json", "w"), indent=2); print(r)
