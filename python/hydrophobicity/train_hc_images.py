"""Module D: hydrophobicity class (HC1..HC7) prediction from spray-test images.

Models
  * Handcrafted features + XGBoost (gray-level statistics, gradient, Laplacian, Canny, LBP, bright spots)
  * SmallCNN (from scratch), ResNet-18 (torchvision, no pretraining), EfficientNet-B0 (timm, no pretraining)
  Deep models are multi-task: HC classification + wet-area fraction and theta_r regression.

Splits
  random : stratified 70/15/15
  color  : reddish-brown surfaces (color_id 2) appear only in the test set -> domain shift

Outputs: results/ml_hc/<split>/ (metrics.csv, confusion_<model>.csv, summary.png,
          robustness.csv/png, gradcam.png, <model>.pt)

Example: python train_hc_images.py --split random --epochs 30
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
NC = 7


# ----------------------------------------------------------------- data / split
def load(path):
    d = np.load(os.path.join(path, 'hc_images.npz'))
    meta = pd.read_csv(os.path.join(path, 'hc_images_meta.csv'))
    return d['X'], d['y'].astype(np.int64), meta


def make_split(y, meta, kind, seed):
    idx = np.arange(len(y))
    if kind == 'random':
        tr, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=y[tr], random_state=seed)
    elif kind == 'color':
        te = idx[meta.color_id.values == 2]
        rest = idx[meta.color_id.values != 2]
        tr, va = train_test_split(rest, test_size=0.15, stratify=y[rest], random_state=seed)
    else:
        raise ValueError(kind)
    return tr, va, te


def metrics(y, p, name, extra=None):
    r = dict(model=name, acc=accuracy_score(y, p), acc_pm1=np.mean(np.abs(y - p) <= 1),
             f1_macro=f1_score(y, p, average='macro'),
             qwk=cohen_kappa_score(y, p, weights='quadratic'))
    for c in range(NC):
        m = y == c
        r[f'recall_HC{c + 1}'] = np.mean(p[m] == c) if m.any() else np.nan
    if extra:
        r.update(extra)
    return r


# ----------------------------------------------------------------- handcrafted features
def handcrafted(X):
    from skimage.feature import local_binary_pattern
    out = []
    for im in X:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.float32) / 255
        gz = (g - g.mean()) / (g.std() + 1e-6)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        gm = np.hypot(gx, gy)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        u8 = (g * 255).astype(np.uint8)
        e1 = cv2.Canny(u8, 20, 60).mean() / 255
        e2 = cv2.Canny(u8, 50, 150).mean() / 255
        lbp = local_binary_pattern(u8, 8, 1, 'uniform')
        lh = np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size
        bright = (gz > 2.5).astype(np.uint8)
        nb = cv2.connectedComponents(bright)[0] - 1
        dark = (gz < -2.0).astype(np.uint8)
        nd = cv2.connectedComponents(dark)[0] - 1
        th = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)).astype(np.float32) / 255
        f = [g.mean(), g.std(), ((gz) ** 3).mean(), ((gz) ** 4).mean(),
             *np.percentile(g, [1, 5, 50, 95, 99]),
             gm.mean(), gm.std(), *np.percentile(gm, [50, 90, 99]),
             lap.var(), np.abs(lap).mean(), e1, e2, bright.mean(), nb, dark.mean(), nd,
             th.mean(), th.std(), hsv[..., 1].mean(), hsv[..., 1].std(), *lh]
        out.append(f)
    return np.array(out, np.float32)


def run_xgb(X, y, tr, va, te):
    import xgboost as xgb
    t0 = time.time()
    Fm = handcrafted(X)
    m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method='hist', device=DEV,
                          early_stopping_rounds=40, eval_metric='mlogloss')
    m.fit(Fm[tr], y[tr], eval_set=[(Fm[va], y[va])], verbose=False)
    p = m.predict(Fm[te])
    return p, time.time() - t0


# ----------------------------------------------------------------- deep models
class SmallCNN(nn.Module):
    def __init__(self, nout):
        super().__init__()
        ch = [3, 32, 64, 128, 192, 256]
        L = []
        for a, b in zip(ch[:-1], ch[1:]):
            L += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                  nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                  nn.MaxPool2d(2)]
        self.f = nn.Sequential(*L)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256, nout))
        self.cam_layer = self.f[-2]

    def forward(self, x):
        return self.head(self.f(x))


def build(name, nout):
    if name == 'SmallCNN':
        return SmallCNN(nout)
    if name == 'ResNet-18':
        import torchvision
        m = torchvision.models.resnet18(weights=None, num_classes=nout)
        m.cam_layer = m.layer4
        return m
    if name == 'EfficientNet-B0':
        import timm
        m = timm.create_model('efficientnet_b0', pretrained=False, num_classes=nout)
        m.cam_layer = m.conv_head
        return m
    raise ValueError(name)


AUGS = {'std': dict(p_blur=0.3, blur_max=1.2, noise_max=0.02),
        'strong': dict(p_blur=0.6, blur_max=3.0, noise_max=0.08)}
AUG = AUGS['std']
MEAN = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
STD = torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1)


def to_input(xb):
    """uint8 NHWC (GPU) -> normalize float NCHW."""
    x = xb.permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def gauss_blur(x, sigma):
    if sigma <= 0.05:
        return x
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='reflect'), g.view(1, 1, 1, k).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='reflect'), g.view(1, 1, k, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def augment(xb):
    """On the GPU: horizontal flip, scale crop, color/exposure, blur, noise."""
    x = xb.permute(0, 3, 1, 2).float() / 255
    B, _, S, _ = x.shape
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    s = int(S * np.random.uniform(0.75, 1.0))
    o1, o2 = np.random.randint(0, S - s + 1, 2)
    x = F.interpolate(x[:, :, o1:o1 + s, o2:o2 + s], size=(S, S), mode='bilinear', align_corners=False)
    gain = torch.empty(B, 3, 1, 1, device=x.device).uniform_(0.85, 1.15)
    expo = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = (x * gain * expo).clamp(0, 1) ** torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    if np.random.rand() < AUG['p_blur']:
        x = gauss_blur(x, np.random.uniform(0.3, AUG['blur_max']))
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0, AUG['noise_max'])
    x = x.clamp(0, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def predict(model, Xg, idx, bs=512, tf=None):
    model.eval()
    P, R = [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(idx), bs):
            xb = Xg[idx[i:i + bs]]
            x = to_input(xb) if tf is None else tf(xb)
            o = model(x).float()
            P.append(o[:, :NC].softmax(1).cpu())
            R.append(o[:, NC:].cpu())
    return torch.cat(P).numpy(), torch.cat(R).numpy()


def train_deep(name, Xg, y, aux, tr, va, epochs, bs=128, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(name, NC + 2).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (len(tr) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler()
    yg = torch.as_tensor(y, device=DEV)
    ag = torch.as_tensor(aux, device=DEV)
    best, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.as_tensor(np.random.permutation(tr), device=DEV)
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            x = augment(Xg[b]).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16):
                o = model(x).float()
                loss = F.cross_entropy(o[:, :NC], yg[b], label_smoothing=0.05) + \
                    0.5 * F.mse_loss(o[:, NC:], ag[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
        pv, _ = predict(model, Xg, va)
        f1 = f1_score(y[va], pv.argmax(1), average='macro')
        if f1 > best:
            best = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'  {name} epoch {ep + 1}/{epochs}  loss {loss.item():.3f}  val F1 {f1:.4f}', flush=True)
    model.load_state_dict(best_state)
    return model, time.time() - t0


# ----------------------------------------------------------------- robustness / Grad-CAM
def robustness(model, Xg, y, te):
    rows = []
    for sb in [0, 1, 2, 3]:
        for sn in [0, 0.03, 0.06, 0.1]:
            def tf(xb, sb=sb, sn=sn):
                x = xb.permute(0, 3, 1, 2).float() / 255
                x = gauss_blur(x, sb)
                g = torch.Generator(device=x.device).manual_seed(1)
                x = (x + sn * torch.randn(x.shape, device=x.device, generator=g)).clamp(0, 1)
                return (x - MEAN.to(x.device)) / STD.to(x.device)
            p, _ = predict(model, Xg, te, tf=tf)
            pr = p.argmax(1)
            rows.append(dict(blur_px=sb, noise=sn, acc=accuracy_score(y[te], pr),
                             f1_macro=f1_score(y[te], pr, average='macro'),
                             acc_pm1=np.mean(np.abs(y[te] - pr) <= 1)))
    return pd.DataFrame(rows)


def gradcam(model, x):
    model.eval()
    acts, grads = {}, {}
    def fh(m, i, o):
        acts['a'] = o
        o.register_hook(lambda g: grads.__setitem__('g', g))
    h1 = model.cam_layer.register_forward_hook(fh)
    o = model(x)[:, :NC]
    c = o.argmax(1)
    o.gather(1, c[:, None]).sum().backward()
    h1.remove()
    w = grads['g'].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts['a']).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy(), c.cpu().numpy()


# ----------------------------------------------------------------- main flow
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=f'{ROOT}/data/raw')
    ap.add_argument('--split', default='random', choices=['random', 'color'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--models', default='XGBoost,SmallCNN,ResNet-18,EfficientNet-B0')
    ap.add_argument('--aug', default='std', choices=list(AUGS))
    a = ap.parse_args()
    global AUG
    AUG = AUGS[a.aug]
    out = f'{ROOT}/results/ml_hc/{a.split}' + ('' if a.aug == 'std' else f'_{a.aug}aug')
    os.makedirs(out, exist_ok=True)

    X, y, meta = load(a.data)
    tr, va, te = make_split(y, meta, a.split, a.seed)
    print(f'Split {a.split}: train {len(tr)}, validation {len(va)}, test {len(te)}')
    aux = np.stack([meta.wet_frac.values, meta.theta_r.values / 100], 1).astype(np.float32)
    Xg = torch.as_tensor(X, device=DEV)

    rows, preds, models = [], {}, {}
    for name in a.models.split(','):
        print(f'== {name}')
        if name == 'XGBoost':
            p, dt = run_xgb(X, y, tr, va, te)
            rows.append(metrics(y[te], p, 'Features + XGBoost', dict(time_s=dt)))
            preds['Features + XGBoost'] = p
            continue
        model, dt = train_deep(name, Xg, y, aux, tr, va, a.epochs, seed=a.seed)
        pt, rt = predict(model, Xg, te)
        p = pt.argmax(1)
        ex = dict(time_s=dt, MAE_wet_frac=np.mean(np.abs(rt[:, 0] - aux[te, 0])),
                  MAE_theta_r_deg=100 * np.mean(np.abs(rt[:, 1] - aux[te, 1])[y[te] <= 5]),
                  n_param_M=sum(q.numel() for q in model.parameters()) / 1e6)
        rows.append(metrics(y[te], p, name, ex))
        preds[name] = p
        models[name] = model
        torch.save(model.state_dict(), f'{out}/{name}.pt')

    M = pd.DataFrame(rows)
    M.to_csv(f'{out}/metrics.csv', index=False)
    print('TEST\n', M.round(4).to_string(index=False))
    for k, p in preds.items():
        cm = confusion_matrix(y[te], p, labels=range(NC), normalize='true')
        pd.DataFrame(cm, index=[f'HC{i + 1}' for i in range(NC)],
                     columns=[f'HC{i + 1}' for i in range(NC)]).to_csv(
            f"{out}/confusion_{k.replace(' ', '_').replace('+', '')}.csv")

    # best deep model
    deep = M[M.model.isin(models.keys())]
    best = deep.sort_values('f1_macro', ascending=False).model.iloc[0] if len(deep) else None
    summ = dict(split=a.split, best_model=best, n_test=int(len(te)))
    if best:
        cm = confusion_matrix(y[te], preds[best], labels=range(NC), normalize='true')
        np.savetxt(f'{out}/confusion_best.csv', cm, delimiter=',', fmt='%.5f')
        R = robustness(models[best], Xg, y, te)
        R.to_csv(f'{out}/robustness.csv', index=False)
        summ['robustness_blur2_noise0.06_acc'] = float(R[(R.blur_px == 2) & (R.noise == 0.06)].acc.iloc[0])
    json.dump(summ, open(f'{out}/summary.json', 'w'), indent=1)
    plots(out, M, y, te, preds, best, models.get(best), Xg, X)
    print('Results:', out)


def plots(out, M, y, te, preds, best, model, Xg, X):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(preds)
    fig, ax = plt.subplots(1, len(names) + 1, figsize=(4.2 * (len(names) + 1), 4))
    ax[0].bar(range(len(M)), M.f1_macro, color='C0', label='macro F1')
    ax[0].plot(range(len(M)), M.acc_pm1, 'ko', label='+-1 class accuracy')
    ax[0].set_xticks(range(len(M)))
    ax[0].set_xticklabels(M.model, rotation=25, ha='right', fontsize=8)
    ax[0].set_ylim(0.5, 1.0)
    ax[0].legend(fontsize=8)
    ax[0].set_title('Test performance')
    for a_, k in zip(ax[1:], names):
        cm = confusion_matrix(y[te], preds[k], labels=range(NC), normalize='true')
        a_.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        for i in range(NC):
            for j in range(NC):
                if cm[i, j] > 0.005:
                    a_.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                            color='w' if cm[i, j] > 0.6 else 'k')
        a_.set_xticks(range(NC)), a_.set_yticks(range(NC))
        a_.set_xticklabels([f'{i + 1}' for i in range(NC)])
        a_.set_yticklabels([f'{i + 1}' for i in range(NC)])
        a_.set_xlabel('predicted HC'), a_.set_ylabel('true HC')
        a_.set_title(k, fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{out}/summary.png', dpi=120)
    plt.close()

    if model is None:
        return
    R = pd.read_csv(f'{out}/robustness.csv')
    fig, a_ = plt.subplots(figsize=(5, 3.6))
    for sn, g in R.groupby('noise'):
        a_.plot(g.blur_px, g.acc, 'o-', label=f'noise {sn}')
    a_.set_xlabel('added blur sigma [px]'), a_.set_ylabel('accuracy')
    a_.set_title(f'{best}: robustness to image quality', fontsize=9)
    a_.legend(fontsize=8), a_.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{out}/robustness.png', dpi=120)
    plt.close()

    rng = np.random.default_rng(0)
    sel = [rng.choice(te[y[te] == c]) for c in range(NC) for _ in range(2)]
    x = to_input(Xg[torch.as_tensor(sel, device=DEV)]).requires_grad_(True)
    cam, pc = gradcam(model.float(), x)
    fig, ax = plt.subplots(2, 14, figsize=(22, 3.6))
    for k, i in enumerate(sel):
        ax[0, k].imshow(X[i])
        ax[0, k].set_title(f'HC{y[i] + 1} -> {pc[k] + 1}', fontsize=8)
        ax[1, k].imshow(X[i])
        ax[1, k].imshow(cam[k], cmap='jet', alpha=0.45)
        for r in (0, 1):
            ax[r, k].axis('off')
    plt.suptitle(f'Grad-CAM ({best})', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'{out}/gradcam.png', dpi=110)
    plt.close()


if __name__ == '__main__':
    main()
