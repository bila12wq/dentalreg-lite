"""Train RegNet on freshly generated synthetic pairs. Usage: python train_registration.py [--steps 1500]"""
import argparse, time, numpy as np, torch
from dentalreg.synth import make_pair
from dentalreg.models import RegNet

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed); torch.set_num_threads(2)
rng = np.random.default_rng(a.seed)
net = RegNet()
opt = torch.optim.Adam(net.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
t0 = time.time()
for step in range(1, a.steps + 1):
    S, T, R, t = zip(*[make_pair(rng) for _ in range(a.batch)])
    S, T = torch.from_numpy(np.stack(S)), torch.from_numpy(np.stack(T))
    R, t = torch.from_numpy(np.stack(R)), torch.from_numpy(np.stack(t))
    Rp, tp = net(S, T)
    gt = S @ R.transpose(1, 2) + t[:, None]
    pr = S @ Rp.transpose(1, 2) + tp[:, None]
    loss = (pr - gt).norm(dim=2).mean()   # mean point displacement error in mm
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 100 == 0:
        print(f"step {step:5d}  loss {loss.item():6.3f} mm  {time.time()-t0:5.0f}s", flush=True)
torch.save(net.state_dict(), "outputs/regnet.pt")
