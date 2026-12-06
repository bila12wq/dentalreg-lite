"""Compare identity, ICP, RegNet and RegNet+ICP on a fixed held-out synthetic test set (seed 12345)."""
import numpy as np, torch, json
from dentalreg.synth import make_pair
from dentalreg.models import RegNet
from dentalreg.icp import icp
from dentalreg.geometry import rotation_error_deg, apply
from dentalreg.metrics import chamfer_rmse
from dentalreg.viz import save_registration_figure

torch.set_num_threads(2)
N = 100
rng = np.random.default_rng(12345)
data = [make_pair(rng) for _ in range(N)]
net = RegNet(); net.load_state_dict(torch.load("outputs/regnet.pt")); net.eval()

res = {k: {"rot": [], "pt": [], "rmse": []} for k in ["identity", "icp", "regnet", "regnet+icp"]}
figs = {}
for i, (S, T, R, t) in enumerate(data):
    with torch.no_grad():
        Rn, tn = net(torch.from_numpy(S)[None], torch.from_numpy(T)[None])
    Rn, tn = Rn[0].numpy(), tn[0].numpy()
    Ri, ti = icp(S, T)
    Rc, tc = icp(S, T, Rn, tn)
    for k, (Rp, tp) in {"identity": (np.eye(3), np.zeros(3)), "icp": (Ri, ti),
                        "regnet": (Rn, tn), "regnet+icp": (Rc, tc)}.items():
        res[k]["rot"].append(float(rotation_error_deg(Rp[None], R[None])[0]))
        res[k]["pt"].append(float(np.linalg.norm(apply(Rp, tp, S) - apply(R, t, S), axis=1).mean()))  # vs ground truth
        res[k]["rmse"].append(chamfer_rmse(apply(Rp, tp, S), T))
    if i < 3:
        save_registration_figure(f"outputs/reg_example_{i}.png", S, T, apply(Rc, tc, S), f"regnet+icp  point error {res['regnet+icp']['pt'][-1]:.2f} mm")

rows = {}
for k, v in res.items():
    rows[k] = {"rot_deg_median": float(np.median(v["rot"])), "gt_point_err_mm_median": float(np.median(v["pt"])),
               "gt_point_err_mm_mean": float(np.mean(v["pt"])), "success_lt_1mm": float(np.mean(np.array(v["pt"]) < 1.0)),
               "chamfer_rmse_mm_median": float(np.median(v["rmse"]))}
json.dump(rows, open("outputs/registration_results.json", "w"), indent=2)
print(f"{'method':12s} {'rot med (deg)':>14s} {'pt err med (mm)':>16s} {'pt err mean (mm)':>17s} {'success<1mm':>12s} {'chamfer med (mm)':>17s}")
for k, r in rows.items():
    print(f"{k:12s} {r['rot_deg_median']:14.2f} {r['gt_point_err_mm_median']:16.3f} {r['gt_point_err_mm_mean']:17.3f} {r['success_lt_1mm']:12.0%} {r['chamfer_rmse_mm_median']:17.3f}")
