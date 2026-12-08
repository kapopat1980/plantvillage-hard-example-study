#!/usr/bin/env python
"""
PlantVillage hard-example / error-consistency / seed-variance / pruning-transfer pipeline
==========================================================================================
Single file, fully resumable. Designed for a Kaggle T4 (12 h session cap).

USAGE (Kaggle notebook cell, GPU T4 x1, Internet ON for pretrained weights):
    !python pv_pipeline.py pilot                       # 2-3 min: measures speed, checks weights
    !python pv_pipeline.py day1                        # prep -> train -> analysis -> variance study
    !python pv_pipeline.py day2 --restore auto         # pruning-transfer + final report

RESUME RULES (nothing is ever rerun):
  * every finished run writes runs/<id>/done.json and is skipped next time
  * every epoch writes runs/<id>/ckpt.pt atomically; an interrupted run continues from the last epoch
  * a built-in clock stops cleanly (after a checkpoint) when --hours is reached (default 11.0)
  * after a stop / crash / new session: attach the previous notebook output as an input and run the
    SAME command with  --restore auto  (or --restore /kaggle/input/<slug>/pv_out). Files are copied
    only if missing, so finished work is never recomputed.

STAGES (can also be run individually):
  prep           discover data, 128px uint8 cache, pHash dedup (dihedral-invariant), cluster-aware splits
  train_main     4 backbones x 3 seeds, per-image logging (loss, margin, correct, EL2N, entropy per epoch)
  analyze_main   difficulty agreement, top-k overlap, consistent-hard images, error consistency (kappa),
                 ensembles, CKA, per-crop/tomato analysis, McNemar + paired bootstrap
  train_var      extra random splits (mbv3, r50) for the variance study
  analyze_var    seed vs split vs sampling noise, rank-flip analysis, same-arch false-positive rate
  prune          pruning grid (targets x fractions x methods x {self, cross} score source), seed 0
  prune_seed2    second seed on the most informative cells (auto-selected)
  report         tables + figures for the pruning study

All outputs go to --work (default /kaggle/working/pv_out).
"""
import os, sys, json, time, math, shutil, argparse, itertools, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- config
IMG = 128
EPOCHS = 15
BS = 128
WD = 0.05
SPLIT_FRACS = (0.70, 0.10, 0.20)      # train / val / test
PHASH_T = 6                            # Hamming threshold (64-bit pHash) for near-duplicates
SPLIT_RULE = "big_to_train"            # v2: oversized clusters always go to training (v1 used "first_fit")
MAIN_SEEDS = [0, 1, 2]
VAR_MODELS = ["mbv3", "r50"]
VAR_SPLITS = [1, 2]
CKA_N = 2000
MODELS = {
    "mbv3": dict(timm="mobilenetv3_large_100", lr=1e-3,   kind="light"),
    "r50":  dict(timm="resnet50",              lr=5e-4,   kind="heavy"),
    "cnxt": dict(timm="convnext_tiny",         lr=2e-4,   kind="heavy"),
    "vits": dict(timm="vit_small_patch16_224", lr=1.5e-4, kind="heavy"),
}
SHORTS = list(MODELS)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXT = (".jpg", ".jpeg", ".png")
LOGKEYS = ["correct", "margin", "loss", "el2n", "entropy"]

# runtime globals (filled by init)
W = None          # work dir
DEV = None
NC = 0
CLASSES = []
CLOCK = None
ARGS = None
_DATA = None


class TimeUp(Exception):
    pass


class Clock:
    def __init__(self, hours):
        self.t0 = time.time()
        self.limit = hours * 3600.0

    def elapsed(self):
        return time.time() - self.t0

    def remaining(self):
        return self.limit - self.elapsed()

    def check(self, margin=240):
        if self.remaining() < margin:
            raise TimeUp()


# ----------------------------------------------------------------------------- small utils
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_json(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def atomic_save_np(path, arr):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def atomic_savez(path, **kw):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def scratch_dir():
    """Big, re-creatable files (the 128px image cache) live OUTSIDE the saved output (/kaggle/temp is not saved)."""
    for base in ("/kaggle/temp", "/tmp"):
        if Path(base).exists() and os.access(base, os.W_OK):
            d = Path(base) / "pv_scratch"
            d.mkdir(parents=True, exist_ok=True)
            return d
    d = W / "scratch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def xpath():
    f = scratch_dir() / f"X{IMG}.npy"
    if not f.exists():
        ensure_cache()
    return f


def test_pred(P):
    """predicted class on the test set from a preds.npz (works for compact and full runs)"""
    return P["test_pred"].astype(np.int64) if "test_pred" in P.files else P["test_logits"].argmax(1)


def softmax_np(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def crop_of(cls):
    return re.split(r"_{2,}", cls)[0]


def run_id(short, seed, split=0):
    return f"{short}_s{seed}_sp{split}"


def rdir(rid):
    return W / "runs" / rid


def is_done(rid):
    return (rdir(rid) / "done.json").exists()


def load_done(rid):
    return load_json(rdir(rid) / "done.json")


def load_scores(rid):
    return np.load(rdir(rid) / "scores.npz")


def load_preds(rid):
    return np.load(rdir(rid) / "preds.npz")


# ----------------------------------------------------------------------------- init / restore
def restore_from(src):
    src = Path(src)
    n = 0
    for f in src.rglob("*"):
        if f.is_dir():
            continue
        if f.name in ("model_final.pt",) or f.name.endswith(".tmp") or ".tmp." in f.name or f.name.startswith("chunk_"):
            continue
        dst = W / f.relative_to(src)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        n += 1
    log(f"restored {n} files from {src}")


def find_restore_dir():
    base = Path("/kaggle/input")
    if not base.exists():
        return None
    for dp, dn, fn in os.walk(base):
        depth = len(Path(dp).relative_to(base).parts)
        if depth > 4:
            dn[:] = []
            continue
        if "cache" in dn and (Path(dp) / "cache" / "prep_done.json").exists():
            return dp
    return None


def init(args):
    global W, DEV, CLOCK, ARGS, NC, CLASSES
    import torch
    ARGS = args
    W = Path(args.work)
    W.mkdir(parents=True, exist_ok=True)
    for d in ["cache", "splits", "runs"]:
        (W / d).mkdir(exist_ok=True)
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    CLOCK = Clock(args.hours)
    if args.restore:
        src = find_restore_dir() if args.restore == "auto" else args.restore
        if src:
            restore_from(src)
        else:
            log("restore: nothing found (starting fresh)")
    cj = W / "cache" / "classes.json"
    if cj.exists():
        CLASSES = load_json(cj)
        NC = len(CLASSES)
    log(f"device={DEV}  work={W}  hours={args.hours}")


# ----------------------------------------------------------------------------- stage: prep
def discover_dataset(hint=None):
    from concurrent.futures import ThreadPoolExecutor  # noqa
    if hint:
        return Path(hint)
    base = Path("/kaggle/input")
    cands = []
    for dp, dn, fn in os.walk(base):
        depth = len(Path(dp).relative_to(base).parts)
        if depth > 5:
            dn[:] = []
            continue
        if len(dn) >= 30:
            good = 0
            for d in dn[:40]:
                try:
                    if any(x.lower().endswith(IMG_EXT) for x in os.listdir(Path(dp) / d)):
                        good += 1
                except Exception:
                    pass
            if good >= 30:
                cands.append(Path(dp))
    if not cands:
        raise RuntimeError("No PlantVillage-like folder found under /kaggle/input. Pass --data <folder with class sub-folders>.")
    pref = [c for c in cands if "color" in str(c).lower() and "gray" not in str(c).lower() and "segment" not in str(c).lower()]
    chosen = pref[0] if pref else cands[0]
    if len(cands) > 1:
        log("dataset candidates:", [str(c) for c in cands], "-> using", chosen)
    return chosen


def list_images(root, max_per_class=0):
    classes = sorted(d.name for d in Path(root).iterdir()
                     if d.is_dir() and any(f.lower().endswith(IMG_EXT) for f in os.listdir(d)))
    paths, labels = [], []
    for ci, c in enumerate(classes):
        fs = sorted(f for f in os.listdir(Path(root) / c) if f.lower().endswith(IMG_EXT))
        if max_per_class:
            fs = fs[:max_per_class]
        for f in fs:
            paths.append(str(Path(root) / c / f))
            labels.append(ci)
    return classes, paths, np.array(labels, dtype=np.int64)


def _load_img(p):
    from PIL import Image
    with Image.open(p) as im:
        im = im.convert("RGB")
        if im.size != (IMG, IMG):
            im = im.resize((IMG, IMG), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _phash_bits(g):
    from scipy.fft import dctn
    d = dctn(g, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(len(g), 64)
    med = np.median(d[:, 1:], axis=1, keepdims=True)
    bits = (d > med).astype(np.uint8)
    return np.ascontiguousarray(np.packbits(bits, axis=1)).view(np.uint64)[:, 0]


def compute_hashes(X):
    """(8, N) uint64: pHash of the 8 dihedral transforms of every image."""
    N = len(X)
    H = np.zeros((8, N), dtype=np.uint64)
    for i in range(0, N, 2000):
        g = X[i:i + 2000].astype(np.float32).mean(-1)
        g = g.reshape(len(g), 32, IMG // 32, 32, IMG // 32).mean((2, 4))
        t = 0
        for k in range(4):
            r = np.rot90(g, k, axes=(1, 2))
            for fl in (False, True):
                rr = r[:, :, ::-1] if fl else r
                H[t, i:i + 2000] = _phash_bits(np.ascontiguousarray(rr))
                t += 1
    return H


def near_dup_components(H, idx, T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(idx)
    if n == 1:
        return np.zeros(1, dtype=np.int64), 1
    h0 = H[0][idx]
    Ht = H[:, idx]
    rows, cols = [], []
    B = 256
    for i0 in range(0, n, B):
        a = h0[i0:i0 + B, None]
        dmin = None
        for t in range(8):
            x = np.ascontiguousarray(a ^ Ht[t][None, :])
            d = POP8[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(-1, dtype=np.uint8)
            dmin = d if dmin is None else np.minimum(dmin, d)
        r, c = np.nonzero(dmin <= T)
        rows.append(r + i0)
        cols.append(c)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    return lab.astype(np.int64), k


def make_split(cluster, labels, seed, fr=SPLIT_FRACS, rule="big_to_train"):
    """Cluster-aware, class-stratified split (0=train, 1=val, 2=test).
    rule "big_to_train": a cluster larger than the class's validation quota is always assigned to training,
    so one chained mega-cluster can never distort the test set. Test/val are filled from the remaining
    clusters in random order; a cluster is placed in test (val) only if it overshoots the quota by <15% (<30%)."""
    rng = np.random.RandomState(seed)
    split = np.zeros(len(labels), dtype=np.int8)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        cl, inv, counts = np.unique(cluster[idx], return_inverse=True, return_counts=True)
        order = rng.permutation(len(cl))
        n = len(idx)
        n_te, n_va = fr[2] * n, fr[1] * n
        cs = np.zeros(len(cl), dtype=np.int8)
        forced = (counts > n_va) if rule == "big_to_train" else np.zeros(len(cl), dtype=bool)
        a_te = a_va = 0
        for k in order:
            if forced[k]:
                continue
            sz = counts[k]
            if rule == "big_to_train":
                if a_te < n_te and a_te + sz <= 1.15 * n_te:
                    cs[k] = 2
                    a_te += sz
                elif a_va < n_va and a_va + sz <= 1.30 * n_va:
                    cs[k] = 1
                    a_va += sz
            else:                                   # legacy first-fit rule (used in the v1 results)
                if a_te < n_te:
                    cs[k] = 2
                    a_te += sz
                elif a_va < n_va:
                    cs[k] = 1
                    a_va += sz
        split[idx] = cs[inv]
    return split


def build_X(paths, out_file):
    """decode + resize all images into one uint8 array at out_file (chunked, resumable inside the scratch dir)"""
    from concurrent.futures import ThreadPoolExecutor
    N = len(paths)
    chunks = out_file.parent / "chunks"
    chunks.mkdir(exist_ok=True)
    CS = 6000
    workers = min(8, (os.cpu_count() or 2) * 2)
    for ci, i0 in enumerate(range(0, N, CS)):
        cf = chunks / f"chunk_{ci:03d}.npy"
        if cf.exists():
            continue
        with ThreadPoolExecutor(workers) as ex:
            arr = np.stack(list(ex.map(_load_img, paths[i0:i0 + CS])))
        atomic_save_np(cf, arr)
        log(f"  cached chunk {ci} ({i0 + len(arr)}/{N})")
        CLOCK.check()
    X = np.empty((N, IMG, IMG, 3), dtype=np.uint8)
    for ci, i0 in enumerate(range(0, N, CS)):
        c = np.load(chunks / f"chunk_{ci:03d}.npy")
        X[i0:i0 + len(c)] = c
    atomic_save_np(out_file, X)
    shutil.rmtree(chunks, ignore_errors=True)


def ensure_cache():
    """Rebuild the image cache from the PlantVillage input if it is not present (new session / Day 2)."""
    f = scratch_dir() / f"X{IMG}.npy"
    if f.exists():
        return
    root = discover_dataset(ARGS.data)
    log("rebuilding 128px image cache from", root, "(not stored in the saved output, to keep it small)")
    classes, paths, labels = list_images(root, ARGS.max_per_class)
    cj, ij = W / "cache" / "classes.json", W / "cache" / "index.csv"
    if cj.exists() and ij.exists():
        stored = pd.read_csv(ij)["path"].tolist()
        tail = lambda p: "/".join(Path(p).parts[-2:])
        if classes != load_json(cj) or [tail(p) for p in paths] != [tail(p) for p in stored]:
            raise RuntimeError("The attached PlantVillage dataset does not match the one used in Day 1 (different class/file list). "
                               "Attach the same dataset version.")
    build_X(paths, f)


def stage_prep(args):
    global NC, CLASSES
    cache = W / "cache"
    if not (cache / "prep_done.json").exists():
        root = discover_dataset(args.data)
        log("dataset root:", root)
        classes, paths, labels = list_images(root, args.max_per_class)
        N = len(paths)
        log(f"{N} images, {len(classes)} classes")
        build_X(paths, scratch_dir() / f"X{IMG}.npy")
        df = pd.DataFrame(dict(path=paths, label=labels, cls=[classes[l] for l in labels]))
        df["crop"] = df["cls"].map(crop_of)
        df.to_csv(cache / "index.csv", index=False)
        save_json(classes, cache / "classes.json")
        save_json(dict(root=str(root), n=N, n_classes=len(classes), img=IMG, n_per_class=np.bincount(labels).tolist()),
                  cache / "prep_done.json")
    CLASSES = load_json(cache / "classes.json")
    NC = len(CLASSES)

    # ---- dedup
    if not (cache / "dedup.npz").exists():
        log("near-duplicate detection (dihedral-invariant pHash) ...")
        X = np.load(xpath(), mmap_mode="r")
        df = pd.read_csv(cache / "index.csv")
        labels = df["label"].values
        H = compute_hashes(X)
        cluster = np.zeros(len(labels), dtype=np.int64)
        off = 0
        for c in range(NC):
            idx = np.where(labels == c)[0]
            lab, k = near_dup_components(H, idx, args.phash_t)
            cluster[idx] = lab + off
            off += k
        sizes = np.bincount(cluster)
        csz = sizes[cluster]
        stats = dict(n_images=len(labels), n_clusters=int(len(sizes)),
                     frac_images_in_multi_clusters=float((csz > 1).mean()),
                     max_cluster_size=int(sizes.max()), phash_T=args.phash_t)
        atomic_savez(cache / "dedup.npz", cluster=cluster)
        save_json(stats, cache / "dedup_stats.json")
        log("dedup:", stats)
    # ---- splits
    cluster = np.load(cache / "dedup.npz")["cluster"]
    labels = pd.read_csv(cache / "index.csv")["label"].values
    dfi = pd.read_csv(cache / "index.csv")
    for k in [0] + VAR_SPLITS:
        f = W / "splits" / f"split{k}.npy"
        if not f.exists():
            s = make_split(cluster, labels, seed=1000 + k, rule=SPLIT_RULE)
            atomic_save_np(f, s)
            log(f"split{k}: train/val/test = {(s == 0).sum()}/{(s == 1).sum()}/{(s == 2).sum()}")
            rows = []
            for c in range(NC):
                m = labels == c
                rows.append(dict(split=k, cls=CLASSES[c], n=int(m.sum()), train=int((s[m] == 0).sum()),
                                 val=int((s[m] == 1).sum()), test=int((s[m] == 2).sum())))
            pd.DataFrame(rows).assign(test_share=lambda d: d.test / d.n).to_csv(W / "splits" / f"split{k}_per_class.csv", index=False)
            span = pd.DataFrame(dict(c=cluster, s=s)).groupby("c").s.nunique()
            log(f"split{k}: clusters spanning >1 partition = {int((span > 1).sum())}; "
                f"largest test cluster = {int(pd.Series(cluster[s == 2]).value_counts().max())}")
    save_json(dict(rule=SPLIT_RULE, fracs=SPLIT_FRACS, phash_T=args.phash_t), W / "splits" / "split_rule.json")
    sz = np.bincount(cluster)
    top = np.argsort(-sz)[:10]
    pd.DataFrame([dict(cluster=int(c), size=int(sz[c]), cls=dfi["cls"].values[np.where(cluster == c)[0][0]],
                       first_idx=int(np.where(cluster == c)[0].min()), last_idx=int(np.where(cluster == c)[0].max()))
                  for c in top]).to_csv(cache / "dedup_top_clusters.csv", index=False)
    if not (cache / "cka_idx.npy").exists():
        s0 = np.load(W / "splits" / "split0.npy")
        te = np.where(s0 == 2)[0]
        sel = np.sort(np.random.RandomState(123).choice(te, min(CKA_N, len(te)), replace=False))
        atomic_save_np(cache / "cka_idx.npy", sel)


# ----------------------------------------------------------------------------- data on device
class Data:
    pass


def get_data():
    global _DATA
    if _DATA is not None:
        return _DATA
    import torch
    D = Data()
    X = np.load(xpath())
    D.X = torch.from_numpy(X).to(DEV)
    del X
    df = pd.read_csv(W / "cache" / "index.csv")
    D.labels = df["label"].values
    D.y = torch.as_tensor(D.labels, device=DEV)
    D.mean = torch.tensor(MEAN, device=DEV).view(1, 3, 1, 1)
    D.std = torch.tensor(STD, device=DEV).view(1, 3, 1, 1)
    _DATA = D
    return D


def load_split(k):
    return np.load(W / "splits" / f"split{k}.npy")


def norm_(x, D):
    import torch
    return ((x - D.mean) / D.std).contiguous(memory_format=torch.channels_last)


def plain(xb, D):
    return norm_(xb.permute(0, 3, 1, 2).float().div_(255.0), D)


def augment(xb, gen, D):
    import torch
    import torch.nn.functional as F
    B = xb.shape[0]
    x = xb.permute(0, 3, 1, 2).float().div_(255.0)

    def r():
        return torch.rand(B, device=x.device, generator=gen)
    k = torch.randint(0, 4, (B,), device=x.device, generator=gen).float()
    ang = k * (math.pi / 2) + (r() * 2 - 1) * math.radians(15)
    sc = 1 + (r() * 2 - 1) * 0.12
    tx = (r() * 2 - 1) * 0.08
    ty = (r() * 2 - 1) * 0.08
    fl = 1 - 2 * (r() < 0.5).float()
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([c * fl, -s, tx], 1), torch.stack([s * fl, c, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    b = 1 + (r() * 2 - 1) * 0.15
    x = (x * b.view(B, 1, 1, 1)).clamp_(0, 1)
    return norm_(x, D)


# ----------------------------------------------------------------------------- models
def build_model(short, pretrained=True):
    import timm
    spec = MODELS[short]
    kw = dict(pretrained=pretrained, num_classes=NC)
    if short == "vits":
        kw["img_size"] = IMG
    return timm.create_model(spec["timm"], **kw)


def autocast_ctx():
    import torch
    return torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=(DEV.type == "cuda"))


def make_scaler():
    import torch
    try:
        return torch.amp.GradScaler("cuda", enabled=(DEV.type == "cuda"))
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=(DEV.type == "cuda"))


def predict(model, gidx, D, bs=256, feats=False):
    import torch
    model.eval()
    gidx = torch.as_tensor(np.asarray(gidx), device=DEV)
    L, Fs = [], []
    with torch.no_grad(), autocast_ctx():
        for i in range(0, len(gidx), bs):
            xb = plain(D.X[gidx[i:i + bs]], D)
            fm = model.forward_features(xb)
            lg = model.forward_head(fm)
            L.append(lg.float().cpu())
            if feats:
                Fs.append(model.forward_head(fm, pre_logits=True).float().cpu())
    L = torch.cat(L).numpy()
    if feats:
        return L, torch.cat(Fs).numpy()
    return L


def measure_speed(model, D):
    import torch
    out = {}
    try:
        out["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        x1 = torch.randn(1, 3, IMG, IMG, device=DEV).contiguous(memory_format=torch.channels_last)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x1)
        out["GMACs"] = fc.get_total_flops() / 2e9
    except Exception as e:
        out["flops_error"] = str(e)[:100]
    try:
        x = torch.randn(128, 3, IMG, IMG, device=DEV).contiguous(memory_format=torch.channels_last)
        with torch.no_grad(), autocast_ctx():
            for _ in range(3):
                model(x)
            if DEV.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            for _ in range(10):
                model(x)
            if DEV.type == "cuda":
                torch.cuda.synchronize()
        out["infer_img_per_s"] = 1280 / (time.time() - t)
    except Exception as e:
        out["speed_error"] = str(e)[:100]
    return out


# ----------------------------------------------------------------------------- metrics
def ece_score(p, y, bins=15):
    conf = p.max(1)
    acc = (p.argmax(1) == y)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def aurc_score(p, y):
    conf = p.max(1)
    err = (p.argmax(1) != y).astype(float)
    o = np.argsort(-conf, kind="stable")
    cum = np.cumsum(err[o]) / np.arange(1, len(y) + 1)
    return float(cum.mean())


def boot_ci(y, pred, B=1000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(y)
    accs, f1s = [], []
    for _ in range(B):
        i = rng.randint(0, n, n)
        yy, pp = y[i], pred[i]
        accs.append((yy == pp).mean())
        conf = np.bincount(yy * NC + pp, minlength=NC * NC).reshape(NC, NC)
        tp = np.diag(conf)
        fp = conf.sum(0) - tp
        fn = conf.sum(1) - tp
        d = 2 * tp + fp + fn
        f = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
        f1s.append(f[conf.sum(1) > 0].mean())
    return dict(acc_ci=[float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
                macro_f1_ci=[float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))])


def compute_metrics(y, logits, val_y=None, val_logits=None):
    from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score, recall_score,
                                 matthews_corrcoef, cohen_kappa_score, confusion_matrix,
                                 precision_recall_fscore_support)
    p = softmax_np(logits)
    pred = p.argmax(1)
    oh = np.eye(NC)[y]
    m = dict(n=int(len(y)), acc=float((pred == y).mean()),
             bal_acc=float(balanced_accuracy_score(y, pred)),
             macro_f1=float(f1_score(y, pred, average="macro", labels=np.arange(NC), zero_division=0)),
             weighted_f1=float(f1_score(y, pred, average="weighted", labels=np.arange(NC), zero_division=0)),
             macro_prec=float(precision_score(y, pred, average="macro", labels=np.arange(NC), zero_division=0)),
             macro_rec=float(recall_score(y, pred, average="macro", labels=np.arange(NC), zero_division=0)),
             mcc=float(matthews_corrcoef(y, pred)), kappa=float(cohen_kappa_score(y, pred)),
             top3_acc=float((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean()),
             nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
             brier=float(((p - oh) ** 2).sum(1).mean()), ece=ece_score(p, y), aurc=aurc_score(p, y),
             n_errors=int((pred != y).sum()))
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=np.arange(NC), zero_division=0)
    m["worst_class_recall"] = float(rc[sup > 0].min())
    m["worst_class"] = CLASSES[int(np.argmin(np.where(sup > 0, rc, 9)))]
    if val_logits is not None:
        Ts = np.exp(np.linspace(np.log(0.3), np.log(5.0), 60))
        pv = val_logits
        nlls = [-np.log(np.clip(softmax_np(pv / T)[np.arange(len(val_y)), val_y], 1e-12, 1)).mean() for T in Ts]
        T = float(Ts[int(np.argmin(nlls))])
        pt = softmax_np(logits / T)
        m.update(temperature=T, nll_ts=float(-np.log(np.clip(pt[np.arange(len(y)), y], 1e-12, 1)).mean()),
                 ece_ts=ece_score(pt, y))
    m.update(boot_ci(y, pred))
    pc = pd.DataFrame(dict(cls=CLASSES, precision=pr, recall=rc, f1=f1, support=sup))
    cm = confusion_matrix(y, pred, labels=np.arange(NC))
    return m, pc, cm


# ----------------------------------------------------------------------------- training
def hardness_from_logs(logs):
    """higher = harder. logs: dict-like with (E, N) arrays."""
    correct = np.asarray(logs["correct"])
    E = correct.shape[0]
    trans = ((correct[:-1] == 1) & (correct[1:] == 0)).sum(0)
    never = (correct.sum(0) == 0)
    forget = trans + never * E
    return dict(aum=-np.asarray(logs["margin"]).mean(0), forget=forget.astype(np.float32),
                el2n=np.asarray(logs["el2n"])[1:4].mean(0), loss=np.asarray(logs["loss"]).mean(0),
                entropy=np.asarray(logs["entropy"]).mean(0))


def train_run(rid, short, seed, split_id=0, train_idx=None, epochs=None, full_outputs=True, extra=None):
    """Resumable training of one model. full_outputs: CKA feats, train-eval preds, speed, weights."""
    import torch
    import torch.nn.functional as F
    epochs = epochs or ARGS.epochs
    rd = rdir(rid)
    rd.mkdir(parents=True, exist_ok=True)
    if is_done(rid):
        return load_done(rid)
    CLOCK.check()
    D = get_data()
    split = load_split(split_id)
    va = np.where(split == 1)[0]
    te = np.where(split == 2)[0]
    tif = rd / "train_idx.npy"
    if tif.exists():
        tr = np.load(tif)
    else:
        tr = np.where(split == 0)[0] if train_idx is None else np.asarray(train_idx)
        atomic_save_np(tif, tr.astype(np.int32))
    tr = tr.astype(np.int64)
    N = len(tr)
    tr_t = torch.as_tensor(tr, device=DEV)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pretrained = not ARGS.scratch
    model = build_model(short, pretrained).to(DEV).to(memory_format=torch.channels_last)
    lr = MODELS[short]["lr"] * (3.0 if ARGS.scratch else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    spe = math.ceil(N / BS)
    total, warm = epochs * spe, spe

    def lam(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = make_scaler()
    start, hist, train_time = 0, [], 0.0
    logs = {k: torch.full((epochs, N), float("nan"), device=DEV) for k in LOGKEYS}
    ck = rd / "ckpt.pt"
    if ck.exists():
        try:
            s = torch.load(ck, map_location=DEV, weights_only=False)
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"])
            scaler.load_state_dict(s["scaler"])
            start, hist, train_time = s["epoch"], s["hist"], s["train_time"]
            logs = {k: v.to(DEV) for k, v in s["logs"].items()}
            log(f"[{rid}] resumed from epoch {start}/{epochs}")
        except Exception as e:
            log(f"[{rid}] checkpoint unreadable ({e}); restarting this run")
            ck.unlink()
            start, hist, train_time = 0, [], 0.0
    ytr_all = D.y
    for ep in range(start, epochs):
        t_ep = time.time()
        model.train()
        gen = torch.Generator(device=DEV.type)
        gen.manual_seed(1000003 * seed + 7919 * split_id + ep + 17)
        perm = torch.randperm(N, generator=gen, device=DEV)
        chunks = torch.tensor_split(perm, math.ceil(N / BS))
        s_loss, s_corr = 0.0, 0.0
        for pos in chunks:
            gi = tr_t[pos]
            xb = augment(D.X[gi], gen, D)
            yb = ytr_all[gi]
            with autocast_ctx():
                out = model(xb)
            lg = out.float()
            l = F.cross_entropy(lg, yb, reduction="none")
            loss = l.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                p = lg.softmax(1)
                oh = F.one_hot(yb, NC).bool()
                tl = lg[oh]
                other = lg.masked_fill(oh, -1e9).max(1).values
                corr = (lg.argmax(1) == yb).float()
                logs["correct"][ep, pos] = corr
                logs["margin"][ep, pos] = tl - other
                logs["loss"][ep, pos] = l.detach()
                logs["el2n"][ep, pos] = (p - oh.float()).norm(dim=1)
                logs["entropy"][ep, pos] = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
                s_loss += float(l.sum())
                s_corr += float(corr.sum())
        vl = predict(model, va, D)
        vy = D.labels[va]
        v_loss = float(F.cross_entropy(torch.from_numpy(vl), torch.from_numpy(vy)))
        v_acc = float((vl.argmax(1) == vy).mean())
        sec = time.time() - t_ep
        train_time += sec
        hist.append(dict(epoch=ep + 1, train_loss=s_loss / N, train_acc=s_corr / N, val_loss=v_loss,
                         val_acc=v_acc, lr=opt.param_groups[0]["lr"], sec=sec))
        log(f"[{rid}] ep {ep + 1}/{epochs} loss {s_loss / N:.4f} tr_acc {s_corr / N:.4f} "
            f"val_acc {v_acc:.4f} ({sec:.0f}s)")
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep + 1, hist=hist, train_time=train_time,
                        logs={k: v.cpu() for k, v in logs.items()}), tmp)
        os.replace(tmp, ck)
        if ep + 1 < epochs:
            CLOCK.check()      # raises TimeUp AFTER the checkpoint is safely written

    # ---------------- final evaluation
    te_logits = predict(model, te, D)
    va_logits = predict(model, va, D)
    ytest, yval = D.labels[te], D.labels[va]
    metrics_te, pc, cm = compute_metrics(ytest, te_logits, yval, va_logits)
    metrics_va, _, _ = compute_metrics(yval, va_logits)
    pc.to_csv(rd / "per_class.csv", index=False)
    np.save(rd / "confusion.npy", cm)
    pd.DataFrame(hist).to_csv(rd / "history.csv", index=False)
    if full_outputs:
        # per-image difficulty scores only (the raw epoch x image logs are not stored: they were >95% of the size)
        lg_np = {k: v.cpu().numpy() for k, v in logs.items()}
        Hs = hardness_from_logs(lg_np)
        atomic_savez(rd / "scores.npz", train_idx=tr.astype(np.int32), **{k: np.asarray(v, dtype=np.float32) for k, v in Hs.items()})
        cka_idx = np.load(W / "cache" / "cka_idx.npy")
        _, ft = predict(model, cka_idx, D, feats=True)
        trl = predict(model, tr, D)
        ptr = softmax_np(trl)
        ytr = D.labels[tr]
        pk = dict(test_idx=te.astype(np.int32), test_logits=te_logits.astype(np.float32), cka_idx=cka_idx.astype(np.int32),
                  feats=ft.astype(np.float16), tr_eval_correct=(ptr.argmax(1) == ytr),
                  tr_eval_ptrue=ptr[np.arange(N), ytr].astype(np.float16))
    else:
        pk = dict(test_idx=te.astype(np.int32), test_pred=te_logits.argmax(1).astype(np.uint8),
                  test_conf=softmax_np(te_logits).max(1).astype(np.float16))
    atomic_savez(rd / "preds.npz", **pk)
    done = dict(run_id=rid, model=short, timm=MODELS[short]["timm"], seed=seed, split=split_id, epochs=epochs,
                n_train=int(N), lr=lr, batch_size=BS, wd=WD, img=IMG, pretrained=pretrained,
                train_time_s=train_time, test=metrics_te, val=metrics_va, extra=extra or {})
    if full_outputs:
        done["speed"] = measure_speed(model, D)
        if getattr(ARGS, "save_weights", False):
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       rd / "model_final.pt")
    save_json(done, rd / "done.json")
    if ck.exists():
        ck.unlink()
    log(f"[{rid}] DONE test acc {metrics_te['acc']:.4f} macroF1 {metrics_te['macro_f1']:.4f} "
        f"ECE {metrics_te['ece']:.4f} ({train_time / 60:.1f} min)")
    del model, opt
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
    return done


def check_models(models):
    import timm, torch
    info = dict(torch=torch.__version__, timm=timm.__version__, device=str(DEV))
    if DEV.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    for m in models:
        try:
            build_model(m, pretrained=not ARGS.scratch)
        except Exception as e:
            raise RuntimeError(
                f"Could not build '{m}' with pretrained weights ({str(e)[:200]}). Turn ON 'Internet' in the "
                f"Kaggle notebook settings (needed once to download weights), or run with --scratch.") from e
    info["pretrained"] = not ARGS.scratch
    save_json(info, W / "env.json")
    log("env:", info)


def stage_train_main(args):
    models = args.models.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    check_models(models)
    plan = [(m, s) for s in seeds for m in models]          # seed-major: complete seeds first
    todo = [(m, s) for m, s in plan if not is_done(run_id(m, s, 0))]
    log(f"main training: {len(plan) - len(todo)}/{len(plan)} runs already done")
    t0 = time.time()
    for i, (m, s) in enumerate(todo):
        train_run(run_id(m, s, 0), m, s, 0, full_outputs=True)
        el = (time.time() - t0) / (i + 1)
        log(f"   main progress {i + 1}/{len(todo)}  avg {el / 60:.1f} min/run  ETA {el * (len(todo) - i - 1) / 60:.0f} min")


def stage_train_var(args):
    models = [m for m in VAR_MODELS if m in args.models.split(",")]
    plan = [(m, 0, sp) for sp in VAR_SPLITS for m in models]
    todo = [(m, s, sp) for m, s, sp in plan if not is_done(run_id(m, s, sp))]
    log(f"variance runs: {len(plan) - len(todo)}/{len(plan)} done")
    for m, s, sp in todo:
        train_run(run_id(m, s, sp), m, s, sp, full_outputs=False)


# ----------------------------------------------------------------------------- analysis helpers
def savefig(path):
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def heatmap(M, labels, title, path, vmin=None, vmax=None, annotate=True):
    """Heatmap with the numeric value printed in every cell (readable in a paper)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = np.asarray(M, dtype=float)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, 0.62 * n + 2.2), max(4.5, 0.58 * n + 1.6)))
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    if annotate and n <= 16:
        lo = np.nanmin(M) if vmin is None else vmin
        hi = np.nanmax(M) if vmax is None else vmax
        thr = lo + 0.55 * (hi - lo)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] < thr else "black")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    savefig(path)


def pretty_class(name):
    crop, _, dis = name.partition("___")
    crop = re.sub(r"\(.*?\)|,_bell|_\(including_sour\)", "", crop).strip("_ ,")
    dis = dis.replace("_", " ").replace("(", "").replace(")", "")
    dis = dis.replace("Cercospora leaf spot Gray leaf spot", "Gray leaf spot").replace("Spider mites Two-spotted spider mite", "Spider mites")
    dis = dis.replace("Haunglongbing Citrus greening", "Citrus greening").replace("Tomato Yellow Leaf Curl Virus", "Yellow leaf curl")
    dis = dis.replace("Tomato mosaic virus", "Mosaic virus").replace("Esca Black Measles", "Esca").replace("Leaf blight Isariopsis Leaf Spot", "Leaf blight")
    return f"{crop.replace('_', ' ')}: {dis}"


def confusion_figures(cm, classes, tomato_df, out_dir):
    """Pooled NC x NC confusion matrix (errors off-diagonal, recall on the diagonal) and a tomato-only matrix."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(classes)
    labels = [pretty_class(c) for c in classes]
    off = cm.astype(float).copy()
    np.fill_diagonal(off, np.nan)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    fig, ax = plt.subplots(figsize=(15, 13.5))
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad("#e8e8e8")
    im = ax.imshow(np.ma.masked_invalid(off), cmap=cmap, vmin=0, vmax=max(1.0, float(np.nanmax(off))))
    top = max(1.0, float(np.nanmax(off)))
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, f"{100 * recall[i]:.1f}", ha="center", va="center", fontsize=5.5, color="#333333")
            elif cm[i, j] > 0:
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 * top else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Pooled confusion matrix: error counts off the diagonal, per-class recall (%) on the diagonal", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="errors (count)")
    savefig(out_dir / "fig_confusion_pooled.png")
    if tomato_df is not None and len(tomato_df) > 1:
        labs = [pretty_class(c).replace("Tomato: ", "") for c in tomato_df.index]
        M = tomato_df.values.astype(float)
        rown = M / np.maximum(M.sum(1, keepdims=True), 1)
        k = len(labs)
        fig, ax = plt.subplots(figsize=(10, 8.5))
        im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=8, color="white" if rown[i, j] > 0.5 else "black")
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=9)
        ax.set_yticklabels(labs, fontsize=9)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title("Tomato classes, confusion counts pooled over runs (colour = row-normalised)", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
        savefig(out_dir / "fig_confusion_tomato.png")


def arch_matrix(M, arch):
    A = sorted(set(arch), key=SHORTS.index)
    out = np.full((len(A), len(A)), np.nan)
    for ai, a in enumerate(A):
        for bi, b in enumerate(A):
            v = [M[i, j] for i in range(len(arch)) for j in range(len(arch))
                 if arch[i] == a and arch[j] == b and i != j]
            if v:
                out[ai, bi] = np.mean(v)
    return pd.DataFrame(out, index=A, columns=A)


def group_stats(M, arch):
    within, cross = [], []
    for i in range(len(arch)):
        for j in range(i + 1, len(arch)):
            (within if arch[i] == arch[j] else cross).append(M[i, j])
    f = lambda v: (float(np.nanmean(v)), float(np.nanstd(v)), len(v)) if v and not np.all(np.isnan(v)) else (np.nan, np.nan, len(v))
    return dict(within_mean=f(within)[0], within_std=f(within)[1], within_n=f(within)[2],
                cross_mean=f(cross)[0], cross_std=f(cross)[1], cross_n=f(cross)[2])


def kappa_err(c1, c2):
    a1, a2 = c1.mean(-1), c2.mean(-1)
    obs = (c1 == c2).mean(-1)
    exp = a1 * a2 + (1 - a1) * (1 - a2)
    return (obs - exp) / (1 - exp + 1e-12)


def linear_cka(X, Y):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    X -= X.mean(0, keepdims=True)
    Y -= Y.mean(0, keepdims=True)
    K, L = X @ X.T, Y @ Y.T
    hsic = (K * L).sum()
    return float(hsic / (np.sqrt((K * K).sum()) * np.sqrt((L * L).sum()) + 1e-12))


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_p(ca, cb):
    from scipy.stats import binomtest
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    if b + c == 0:
        return 1.0, b, c
    return float(binomtest(b, b + c, 0.5).pvalue), b, c


def hard_grid(gidx, titles, path, ncols=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = np.load(xpath(), mmap_mode="r")
    n = len(gidx)
    nr = int(math.ceil(n / ncols))
    fig, axs = plt.subplots(nr, ncols, figsize=(2.2 * ncols, 2.5 * nr))
    axs = np.atleast_2d(axs)
    for a in axs.ravel():
        a.axis("off")
    for k, g in enumerate(gidx):
        a = axs.ravel()[k]
        a.imshow(X[g])
        a.set_title(titles[k], fontsize=5)
    plt.tight_layout()
    plt.savefig(path, dpi=110, pil_kwargs={"quality": 85})
    plt.close()


# ----------------------------------------------------------------------------- analysis: main
def stage_analyze_main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata, binom
    out = W / "analysis_main"
    out.mkdir(exist_ok=True)
    models = [m for m in SHORTS if m in args.models.split(",")]
    runs = [(m, s) for m in models for s in MAIN_SEEDS if is_done(run_id(m, s, 0))]
    ids = [run_id(m, s, 0) for m, s in runs]
    if len(ids) < 2:
        log("analyze_main: need >=2 finished runs")
        return
    if (out / "done.json").exists() and load_json(out / "done.json")["runs"] == ids and not args.force:
        log("analyze_main: up to date")
        return
    log(f"analyze_main on {len(ids)} runs")
    df = pd.read_csv(W / "cache" / "index.csv")
    ylab = df["label"].values
    crop_all = df["crop"].values
    cluster = np.load(W / "cache" / "dedup.npz")["cluster"]
    csize = np.bincount(cluster)[cluster]
    arch = [m for m, _ in runs]
    names = [f"{m}-s{s}" for m, s in runs]
    DN = {r: load_done(r) for r in ids}
    LG = {r: load_scores(r) for r in ids}
    PR = {r: load_preds(r) for r in ids}
    tr_idx = LG[ids[0]]["train_idx"].astype(np.int64)
    te_idx = PR[ids[0]]["test_idx"]
    ytest = ylab[te_idx]
    ytrain = ylab[tr_idx]

    # ---- 1. per-run and per-arch summary
    rows = []
    for r in ids:
        d = DN[r]
        row = dict(run_id=r, model=d["model"], seed=d["seed"], train_time_min=d["train_time_s"] / 60)
        row.update({f"test_{k}": v for k, v in d["test"].items() if isinstance(v, (int, float))})
        row.update({f"val_{k}": v for k, v in d["val"].items() if k in ("acc", "macro_f1", "nll")})
        row.update({k: v for k, v in d.get("speed", {}).items() if isinstance(v, (int, float))})
        rows.append(row)
    rs = pd.DataFrame(rows)
    rs.to_csv(out / "runs_summary.csv", index=False)
    keep = [c for c in rs.columns if c.startswith("test_") and not c.endswith("_ci")] + ["params_M", "GMACs", "infer_img_per_s", "train_time_min"]
    keep = [c for c in keep if c in rs.columns]
    agg = rs.groupby("model")[keep].agg(["mean", "std"]).reindex(models)
    agg.to_csv(out / "arch_summary.csv")

    # ---- 2. difficulty agreement
    H = {r: {k: LG[r][k] for k in ("aum", "forget", "el2n", "loss", "entropy")} for r in ids}
    score_names = ["aum", "forget", "el2n", "loss", "entropy"]
    drows = []
    for sc in score_names:
        R = np.stack([rankdata(H[r][sc]) for r in ids])
        C = np.corrcoef(R)
        pd.DataFrame(C, index=names, columns=names).to_csv(out / f"difficulty_spearman_{sc}.csv")
        arch_matrix(C, arch).to_csv(out / f"difficulty_spearman_{sc}_by_arch.csv")
        heatmap(C, names, f"Spearman of '{sc}' hardness across runs", out / f"fig_spearman_{sc}.png", vmin=0, vmax=1)
        m_, n_ = R.shape
        Rs = R.sum(0)
        S = ((Rs - Rs.mean()) ** 2).sum()
        Wk = 12 * S / (m_ ** 2 * (float(n_) ** 3 - n_))
        g = group_stats(C, arch)
        g.update(score=sc, kendall_W=float(Wk))
        drows.append(g)
    pd.DataFrame(drows).to_csv(out / "difficulty_agreement_summary.csv", index=False)

    # ---- 3. top-k overlap
    def topk(r, sc, k):
        n = len(H[r][sc])
        kk = max(1, int(round(k * n)))
        o = np.lexsort((-H[r]["aum"], -H[r][sc]))           # hardest first; AUM breaks ties
        return o[:kk]
    jrows = []
    for sc in ["aum", "forget", "el2n"]:
        for k in (0.01, 0.05, 0.10):
            sets = [set(topk(r, sc, k).tolist()) for r in ids]
            J = np.zeros((len(ids), len(ids)))
            for i in range(len(ids)):
                for j in range(len(ids)):
                    J[i, j] = len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j]))
            g = group_stats(J, arch)
            g.update(score=sc, k=k)
            jrows.append(g)
            if k == 0.05:
                arch_matrix(J, arch).to_csv(out / f"topk_jaccard_{sc}_k5_by_arch.csv")
    pd.DataFrame(jrows).to_csv(out / "topk_jaccard_summary.csv", index=False)

    # ---- 4. consistently hard images
    k = 0.05
    Mem = np.zeros((len(ids), len(tr_idx)), dtype=bool)
    for i, r in enumerate(ids):
        Mem[i, topk(r, "aum", k)] = True
    frac = Mem.mean(0)
    nwrong = np.sum([~PR[r]["tr_eval_correct"] for r in ids], axis=0)
    thr = 0.75
    ch = frac >= thr
    need = int(math.ceil(thr * len(ids)))
    p_exp = binom.sf(need - 1, len(ids), k) * len(tr_idx)
    ch_rows = pd.DataFrame(dict(global_idx=tr_idx[ch], path=df["path"].values[tr_idx[ch]],
                                cls=df["cls"].values[tr_idx[ch]], top5_fraction=frac[ch],
                                n_runs_eval_wrong=nwrong[ch], dup_cluster_size=csize[tr_idx[ch]]))
    ch_rows.sort_values(["top5_fraction", "n_runs_eval_wrong"], ascending=False).to_csv(out / "consistent_hard_images.csv", index=False)
    tot_cls = pd.Series(ytrain).value_counts()
    ch_cls = pd.Series(ytrain[ch]).value_counts()
    enr = pd.DataFrame(dict(cls=[CLASSES[i] for i in tot_cls.index], n_train=tot_cls.values))
    enr["n_consistent_hard"] = [int(ch_cls.get(i, 0)) for i in tot_cls.index]
    enr["share_of_class"] = enr["n_consistent_hard"] / enr["n_train"]
    enr["enrichment"] = (enr["n_consistent_hard"] / max(1, ch.sum())) / (enr["n_train"] / len(tr_idx))
    enr.sort_values("enrichment", ascending=False).to_csv(out / "consistent_hard_by_class.csv", index=False)
    cr = pd.DataFrame(dict(crop=crop_all[tr_idx], hard=ch, frac=frac)).groupby("crop").agg(
        n=("hard", "size"), n_consistent_hard=("hard", "sum"), mean_top5_fraction=("frac", "mean"))
    cr.to_csv(out / "consistent_hard_by_crop.csv")
    summ = dict(n_train=int(len(tr_idx)), n_consistent_hard=int(ch.sum()), threshold_fraction=thr, top_k=k,
                expected_if_independent=float(p_exp),
                share_in_dup_clusters_hard=float((csize[tr_idx][ch] > 1).mean()) if ch.any() else None,
                share_in_dup_clusters_all=float((csize[tr_idx] > 1).mean()),
                n_all_runs_eval_wrong=int((nwrong == len(ids)).sum()),
                n_consistent_hard_and_all_wrong=int((ch & (nwrong == len(ids))).sum()))
    save_json(summ, out / "consistent_hard_summary.json")
    order = np.lexsort((-nwrong, -frac))[:30]
    hard_grid(tr_idx[order], [f"{CLASSES[ytrain[i]][:28]}\nf={frac[i]:.2f} wrong={nwrong[i]}" for i in order],
              out / "fig_hardest_images.jpg")
    # consensus difficulty per crop (all difficulty reported)
    # ---- 5. error consistency on test set
    Cc = {r: (test_pred(PR[r]) == ytest) for r in ids}
    Pp = {r: test_pred(PR[r]) for r in ids}
    n = len(ids)
    K = np.eye(n)
    JE = np.eye(n)
    SH = np.zeros((n, n))
    SW = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ci, cj = Cc[ids[i]], Cc[ids[j]]
            K[i, j] = kappa_err(ci, cj)
            both = (~ci) & (~cj)
            JE[i, j] = both.sum() / max(1, ((~ci) | (~cj)).sum())
            SH[i, j] = both.sum() / max(1, (~cj).sum())            # P(i wrong | j wrong)
            if both.sum():
                SW[i, j] = (Pp[ids[i]][both] == Pp[ids[j]][both]).mean()
    pd.DataFrame(K, index=names, columns=names).to_csv(out / "error_kappa.csv")
    heatmap(K, names, "Error consistency (kappa_err), test set", out / "fig_error_kappa.png", vmin=0, vmax=1)
    arch_matrix(K, arch).to_csv(out / "error_kappa_by_arch.csv")
    arch_matrix(JE, arch).to_csv(out / "error_jaccard_by_arch.csv")
    arch_matrix(SH, arch).to_csv(out / "error_P_rowwrong_given_colwrong_by_arch.csv")
    arch_matrix(SW, arch).to_csv(out / "error_same_wrong_class_rate_by_arch.csv")
    save_json(dict(kappa=group_stats(K, arch), jaccard=group_stats(JE, arch)), out / "error_consistency_summary.json")

    def arch_kappa_ci(mask, tag, B=300):
        rng = np.random.RandomState(0)
        pairs = []
        A = sorted(set(arch), key=SHORTS.index)
        for ai, a in enumerate(A):
            for b in A[ai:]:
                combos = [(i, j) for i in range(n) for j in range(n) if arch[i] == a and arch[j] == b and (i < j if a == b else True)]
                if combos:
                    pairs.append((a, b, combos))
        idx_m = np.where(mask)[0]
        rows_ = []
        for a, b, combos in pairs:
            cs = [(Cc[ids[i]][idx_m], Cc[ids[j]][idx_m]) for i, j in combos]
            pt = float(np.mean([kappa_err(x, y) for x, y in cs]))
            bs = []
            for _ in range(B):
                ii = rng.randint(0, len(idx_m), len(idx_m))
                bs.append(np.mean([kappa_err(x[ii], y[ii]) for x, y in cs]))
            rows_.append(dict(arch_a=a, arch_b=b, kappa=pt, ci_lo=float(np.percentile(bs, 2.5)),
                              ci_hi=float(np.percentile(bs, 97.5)), n_images=int(len(idx_m)),
                              mean_errors_a=float(np.mean([(~x).sum() for x, _ in cs]))))
        pd.DataFrame(rows_).to_csv(out / f"error_kappa_ci_{tag}.csv", index=False)
    arch_kappa_ci(np.ones(len(te_idx), dtype=bool), "all_test")
    crop_te = crop_all[te_idx]
    tom = np.array([c.lower().startswith("tomato") for c in crop_te])
    if tom.sum() > 50:
        arch_kappa_ci(tom, "tomato_only")

    # ---- 6. ensembles / diversity
    probs = {r: softmax_np(PR[r]["test_logits"]) for r in ids}
    ens_rows = []

    def acc_of(p):
        return float((p.argmax(1) == ytest).mean())
    single = {r: float(Cc[r].mean()) for r in ids}
    for a in models:
        rr = [r for r, ar in zip(ids, arch) if ar == a]
        if len(rr) >= 2:
            pe = np.mean([probs[r] for r in rr], 0)
            ens_rows.append(dict(ensemble=f"{a} x {len(rr)} seeds", mean_single_acc=np.mean([single[r] for r in rr]),
                                 ens_acc=acc_of(pe), oracle_acc=float(np.any([Cc[r] for r in rr], 0).mean()),
                                 mean_disagreement=float(np.mean([(Pp[x] != Pp[y]).mean() for x, y in itertools.combinations(rr, 2)]))))
    for s in MAIN_SEEDS:
        rr = [run_id(m, s, 0) for m in models if run_id(m, s, 0) in ids]
        if len(rr) >= 2:
            pe = np.mean([probs[r] for r in rr], 0)
            ens_rows.append(dict(ensemble=f"cross-arch ({'+'.join(models)}) seed {s}", mean_single_acc=np.mean([single[r] for r in rr]),
                                 ens_acc=acc_of(pe), oracle_acc=float(np.any([Cc[r] for r in rr], 0).mean()),
                                 mean_disagreement=float(np.mean([(Pp[x] != Pp[y]).mean() for x, y in itertools.combinations(rr, 2)]))))
    pe = np.mean([probs[r] for r in ids], 0)
    ens_rows.append(dict(ensemble=f"all {len(ids)} runs", mean_single_acc=np.mean(list(single.values())), ens_acc=acc_of(pe),
                         oracle_acc=float(np.any([Cc[r] for r in ids], 0).mean()),
                         mean_disagreement=float(np.mean([(Pp[x] != Pp[y]).mean() for x, y in itertools.combinations(ids, 2)]))))
    ens = pd.DataFrame(ens_rows)
    ens["ensemble_gain"] = ens["ens_acc"] - ens["mean_single_acc"]
    ens.to_csv(out / "ensembles.csv", index=False)

    # ---- 7. CKA
    FE = {r: PR[r]["feats"] for r in ids}
    CK = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            CK[i, j] = CK[j, i] = linear_cka(FE[ids[i]], FE[ids[j]])
    pd.DataFrame(CK, index=names, columns=names).to_csv(out / "cka_penultimate.csv")
    heatmap(CK, names, "Linear CKA of penultimate features (3000 test images)", out / "fig_cka.png", vmin=0, vmax=1)
    arch_matrix(CK, arch).to_csv(out / "cka_by_arch.csv")
    save_json(group_stats(CK, arch), out / "cka_summary.json")

    # ---- 8. per-crop and per-class
    crop_rows = []
    for r, a in zip(ids, arch):
        for c in sorted(set(crop_te)):
            m_ = crop_te == c
            crop_rows.append(dict(run_id=r, model=a, crop=c, n=int(m_.sum()), acc=float(Cc[r][m_].mean()), n_err=int((~Cc[r][m_]).sum())))
    cdf = pd.DataFrame(crop_rows)
    cdf.to_csv(out / "per_crop_per_run.csv", index=False)
    cdf.groupby(["crop", "model"])["acc"].mean().unstack().reindex(columns=models).to_csv(out / "per_crop_acc_by_arch.csv")
    pcs = []
    for r, a in zip(ids, arch):
        d = pd.read_csv(rdir(r) / "per_class.csv")
        d["model"] = a
        pcs.append(d)
    pcs = pd.concat(pcs)
    pcs.groupby(["cls", "model"])["f1"].mean().unstack().reindex(columns=models).to_csv(out / "per_class_f1_by_arch.csv")
    cm_sum = sum(np.load(rdir(r) / "confusion.npy") for r in ids)
    np.save(out / "confusion_pooled.npy", cm_sum)
    tom_cls = [i for i, c in enumerate(CLASSES) if c.lower().startswith("tomato")]
    tom_df = None
    if tom_cls:
        sub = cm_sum[np.ix_(tom_cls, tom_cls)]
        tom_df = pd.DataFrame(sub, index=[CLASSES[i] for i in tom_cls], columns=[CLASSES[i] for i in tom_cls])
        tom_df.to_csv(out / "tomato_confusion_pooled.csv")
    try:
        confusion_figures(cm_sum, CLASSES, tom_df, out)
    except Exception as e:                      # figures must never break the analysis
        log("confusion figures skipped:", e)
    off = cm_sum.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:15], off.shape))[0]
    pd.DataFrame([dict(true=CLASSES[i], pred=CLASSES[j], count=int(off[i, j])) for i, j in top]).to_csv(out / "top_confusions_pooled.csv", index=False)

    # ---- 9. statistical tests between architectures (same seed)
    srows = []
    rng = np.random.RandomState(1)
    for s in MAIN_SEEDS:
        pr = []
        for a, b in itertools.combinations(models, 2):
            ra, rb = run_id(a, s, 0), run_id(b, s, 0)
            if ra in ids and rb in ids:
                p, bb, cc = mcnemar_p(Cc[ra], Cc[rb])
                d = Cc[ra].astype(np.int8) - Cc[rb].astype(np.int8)
                bs = d[rng.randint(0, len(d), (1000, len(d)))].mean(1)
                pr.append(dict(seed=s, A=a, B=b, accA=single[ra], accB=single[rb], diff=float(d.mean()),
                               diff_ci_lo=float(np.percentile(bs, 2.5)), diff_ci_hi=float(np.percentile(bs, 97.5)),
                               A_only_correct=bb, B_only_correct=cc, mcnemar_p=p))
        if pr:
            adj = holm([x["mcnemar_p"] for x in pr])
            for x, a_ in zip(pr, adj):
                x["p_holm"] = float(a_)
            srows += pr
    pd.DataFrame(srows).to_csv(out / "arch_pair_tests.csv", index=False)

    # ---- 10. plots: accuracy per arch with seeds, difficulty distributions
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in models:
        v = [single[r] for r, ar in zip(ids, arch) if ar == a]
        ax.scatter([a] * len(v), v)
    ax.set_ylabel("test accuracy")
    ax.set_title("Per-seed test accuracy")
    savefig(out / "fig_accuracy_by_arch.png")
    save_json(dict(runs=ids, finished=time.strftime("%Y-%m-%d %H:%M:%S")), out / "done.json")
    log("analyze_main finished ->", out)


# ----------------------------------------------------------------------------- analysis: variance
def stage_analyze_var(args):
    from scipy.stats import norm
    out = W / "analysis_variance"
    out.mkdir(exist_ok=True)
    cfgs = []
    for m in VAR_MODELS:
        for s in MAIN_SEEDS:
            cfgs.append((m, s, 0))
        for sp in VAR_SPLITS:
            cfgs.append((m, 0, sp))
    cfgs = [c for c in cfgs if is_done(run_id(*c))]
    if not cfgs:
        log("analyze_var: no runs")
        return
    sig = [run_id(*c) for c in cfgs]
    if (out / "done.json").exists() and load_json(out / "done.json")["runs"] == sig and not args.force:
        log("analyze_var: up to date")
        return
    rows = []
    for m, s, sp in cfgs:
        d = load_done(run_id(m, s, sp))
        rows.append(dict(model=m, seed=s, split=sp, acc=d["test"]["acc"], macro_f1=d["test"]["macro_f1"],
                         n_test=d["test"]["n"], n_err=d["test"]["n_errors"],
                         binom_se=math.sqrt(d["test"]["acc"] * (1 - d["test"]["acc"]) / d["test"]["n"])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "variance_runs.csv", index=False)
    nrows = []
    for m in VAR_MODELS:
        a = df[(df.model == m) & (df.split == 0)]
        b = df[(df.model == m) & (df.seed == 0)]
        for met in ("acc", "macro_f1"):
            nrows.append(dict(model=m, metric=met, mean_split0=a[met].mean(),
                              std_over_seeds=a[met].std(ddof=1) if len(a) > 1 else np.nan, n_seeds=len(a),
                              std_over_splits=b[met].std(ddof=1) if len(b) > 1 else np.nan, n_splits=len(b),
                              mean_binom_se=df[df.model == m]["binom_se"].mean() if met == "acc" else np.nan))
    nd = pd.DataFrame(nrows)
    nd.to_csv(out / "noise_summary.csv", index=False)
    drows = []
    for _, r in nd[nd.metric == "acc"].iterrows():
        for dl in (0.001, 0.0025, 0.005, 0.01):
            for src, sd in (("seed", r.std_over_seeds), ("split", r.std_over_splits)):
                if sd and not np.isnan(sd) and sd > 0:
                    drows.append(dict(model=r.model, noise_source=src, delta_pp=dl * 100,
                                      p_spurious_gap_ge_delta=float(2 * (1 - norm.cdf(dl / (sd * math.sqrt(2)))))))
    pd.DataFrame(drows).to_csv(out / "spurious_gap_probability.csv", index=False)
    # rank flips between the two variance models over all configurations
    if len(VAR_MODELS) == 2:
        a, b = VAR_MODELS
        mrg = df[df.model == a].merge(df[df.model == b], on=["seed", "split"], suffixes=("_a", "_b"))
        mrg["gap"] = mrg["acc_a"] - mrg["acc_b"]
        mrg["a_wins"] = mrg["gap"] > 0
        mrg.to_csv(out / "rank_flip_table.csv", index=False)
    # same-architecture McNemar false-positive rate (identical recipe, different seed)
    prow = []
    for m in SHORTS:
        rr = [run_id(m, s, 0) for s in MAIN_SEEDS if is_done(run_id(m, s, 0))]
        for x, y in itertools.combinations(rr, 2):
            px, py = load_preds(x), load_preds(y)
            yt = pd.read_csv(W / "cache" / "index.csv")["label"].values[px["test_idx"]]
            p, b, c = mcnemar_p(test_pred(px) == yt, test_pred(py) == yt)
            prow.append(dict(model=m, run_a=x, run_b=y, only_a=b, only_b=c, mcnemar_p=p,
                             acc_gap=float(abs((test_pred(px) == yt).mean() - (test_pred(py) == yt).mean()))))
    if prow:
        pdf = pd.DataFrame(prow)
        pdf.to_csv(out / "same_arch_seed_pairs.csv", index=False)
        save_json(dict(n_pairs=len(pdf), frac_p_below_0_05=float((pdf.mcnemar_p < 0.05).mean()),
                       max_acc_gap_between_identical_recipes=float(pdf.acc_gap.max())), out / "same_arch_summary.json")
    save_json(dict(runs=sig), out / "done.json")
    log("analyze_var finished ->", out)


# ----------------------------------------------------------------------------- pruning (Day 2)
def select_subset(train_idx, labels, hard, secondary, frac, keep, rng_seed):
    """Class-balanced selection of ceil(frac*n_c) images per class."""
    ytr = labels[train_idx]
    out = []
    for c in np.unique(ytr):
        pos = np.where(ytr == c)[0]
        k = max(1, int(math.ceil(frac * len(pos))))
        if hard is None:
            sel = np.random.RandomState(rng_seed * 1000 + int(c)).permutation(pos)[:k]
        else:
            s, sec = hard[pos], secondary[pos]
            o = np.lexsort((-sec, -s)) if keep == "hard" else np.lexsort((sec, s))
            sel = pos[o[:k]]
        out.append(sel)
    return np.sort(train_idx[np.concatenate(out)])


def prune_rid(tgt, method, src, keep, frac, seed):
    return f"pr_{tgt}_{method}_{src}_{keep if method != 'random' else 'na'}_f{int(round(frac * 100)):02d}_s{seed}"


class PruneCtx:
    def __init__(self, args):
        self.args = args
        self.labels = pd.read_csv(W / "cache" / "index.csv")["label"].values
        self.train_idx = np.where(load_split(0) == 0)[0]
        self.targets = args.targets.split(",")
        self.cross = args.cross
        self.fracs = [float(x) for x in args.fracs.split(",")]
        self.methods = ["aum", "forget", "el2n"]
        self._h = {}

    def hard(self, short):
        if short not in self._h:
            rid = run_id(short, 0, 0)
            if not is_done(rid):
                raise RuntimeError(f"Day-1 run {rid} is missing; run day1 (or --restore auto) first.")
            L = load_scores(rid)
            assert np.array_equal(L["train_idx"].astype(np.int64), self.train_idx)
            self._h[short] = {k: L[k] for k in ("aum", "forget", "el2n", "loss", "entropy")}
        return self._h[short]

    def subset(self, tgt, method, src, frac, seed):
        if method == "random":
            return select_subset(self.train_idx, self.labels, None, None, frac, "hard", seed)
        s = tgt if src == "self" else self.cross
        h = self.hard(s)
        return select_subset(self.train_idx, self.labels, h[method], h["aum"], frac, self.args.keep, seed)

    def grid(self, seed=0):
        for frac in self.fracs:
            for tgt in self.targets:
                yield dict(tgt=tgt, method="random", src="none", frac=frac, seed=seed)
                for method in self.methods:
                    for src in ("cross", "self"):
                        yield dict(tgt=tgt, method=method, src=src, frac=frac, seed=seed)


def run_prune_cell(ctx, c):
    rid = prune_rid(c["tgt"], c["method"], c["src"], ctx.args.keep, c["frac"], c["seed"])
    if is_done(rid):
        return rid
    sub = ctx.subset(c["tgt"], c["method"], c["src"], c["frac"], c["seed"] if c["method"] == "random" else 0)
    train_run(rid, c["tgt"], c["seed"], 0, train_idx=sub, full_outputs=False, extra=dict(c, keep=ctx.args.keep))
    return rid


def stage_prune(args):
    check_models(args.targets.split(","))
    ctx = PruneCtx(args)
    cells = list(ctx.grid(0))
    todo = [c for c in cells if not is_done(prune_rid(c["tgt"], c["method"], c["src"], args.keep, c["frac"], c["seed"]))]
    log(f"pruning grid: {len(cells) - len(todo)}/{len(cells)} done")
    t0 = time.time()
    for i, c in enumerate(todo):
        run_prune_cell(ctx, c)
        el = (time.time() - t0) / (i + 1)
        log(f"   prune progress {i + 1}/{len(todo)}  avg {el / 60:.1f} min/run  ETA {el * (len(todo) - i - 1) / 60:.0f} min")


def prune_table():
    rows = []
    for d in sorted((W / "runs").glob("pr_*")):
        if not (d / "done.json").exists():
            continue
        j = load_json(d / "done.json")
        e = j["extra"]
        t = j["test"]
        rows.append(dict(run_id=j["run_id"], target=e["tgt"], method=e["method"], source=e["src"], keep=e.get("keep", ""),
                         frac=e["frac"], seed=e["seed"], n_train=j["n_train"], acc=t["acc"], macro_f1=t["macro_f1"],
                         bal_acc=t["bal_acc"], val_acc=j["val"]["acc"], worst_class_recall=t["worst_class_recall"], ece=t["ece"], nll=t["nll"],
                         mcc=t["mcc"], train_min=j["train_time_s"] / 60))
    return pd.DataFrame(rows)


def stage_prune_seed2(args):
    check_models(args.targets.split(","))
    ctx = PruneCtx(args)
    tb = prune_table()
    tb = tb[(tb.seed == 0)] if len(tb) else tb
    if tb.empty:
        log("prune_seed2: run `prune` first")
        return
    sel_file = W / "prune_seed2_selection.json"
    cells = []
    if sel_file.exists():
        cells = load_json(sel_file)
    else:
        for (tgt, frac), g in tb.groupby(["target", "frac"]):
            cr = g[(g.source == "cross") & (g.method != "random")]
            if cr.empty:
                continue
            best = cr.sort_values("val_acc", ascending=False).iloc[0]   # chosen on VALIDATION accuracy, not test
            cells.append(dict(tgt=tgt, method=best.method, src="cross", frac=frac, seed=1))
            cells.append(dict(tgt=tgt, method=best.method, src="self", frac=frac, seed=1))
            cells.append(dict(tgt=tgt, method="random", src="none", frac=frac, seed=1))
        n_expected = len(ctx.targets) * len(ctx.fracs) * 7
        if len(tb) >= n_expected:
            save_json(cells, sel_file)
        else:
            log(f"note: seed-0 grid incomplete ({len(tb)}/{n_expected}); selection not frozen yet")
    todo = [c for c in cells if not is_done(prune_rid(c["tgt"], c["method"], c["src"], args.keep, c["frac"], c["seed"]))]
    log(f"seed-2 cells: {len(cells) - len(todo)}/{len(cells)} done")
    for c in todo:
        run_prune_cell(ctx, c)


def stage_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = W / "prune_report"
    out.mkdir(exist_ok=True)
    tb = prune_table()
    if tb.empty:
        log("report: no pruning runs")
        return
    labels = pd.read_csv(W / "cache" / "index.csv")["label"].values
    # full-data baselines from Day 1
    base = []
    for m in SHORTS:
        for s in MAIN_SEEDS:
            r = run_id(m, s, 0)
            if is_done(r):
                t = load_done(r)["test"]
                base.append(dict(target=m, seed=s, acc=t["acc"], macro_f1=t["macro_f1"]))
    base = pd.DataFrame(base)
    tb.to_csv(out / "prune_all_runs.csv", index=False)
    g = tb.groupby(["target", "method", "source", "frac"]).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"), f1_mean=("macro_f1", "mean"),
        worst_recall_mean=("worst_class_recall", "mean"), ece_mean=("ece", "mean"), n_seeds=("acc", "size"),
        n_train=("n_train", "mean")).reset_index()
    if not base.empty:
        bm = base.groupby("target")["acc"].mean()
        g["full_data_acc"] = g["target"].map(bm)
        g["delta_vs_full"] = g["acc_mean"] - g["full_data_acc"]
    rnd = g[g.method == "random"].set_index(["target", "frac"])["acc_mean"]
    g["delta_vs_random"] = [r.acc_mean - rnd.get((r.target, r.frac), np.nan) for r in g.itertuples()]
    g.to_csv(out / "prune_summary.csv", index=False)
    # transfer gap self - cross
    p = g[g.method != "random"].pivot_table(index=["target", "method", "frac"], columns="source", values="acc_mean")
    if {"self", "cross"} <= set(p.columns):
        p["transfer_gap_self_minus_cross"] = p["self"] - p["cross"]
        p.reset_index().to_csv(out / "transfer_gap.csv", index=False)
    # selection overlap self vs cross (Jaccard of kept sets)
    try:
        ctx = PruneCtx(args)
        orows = []
        for tgt in ctx.targets:
            for frac in ctx.fracs:
                for m in ctx.methods:
                    a = set(ctx.subset(tgt, m, "self", frac, 0).tolist())
                    b = set(ctx.subset(tgt, m, "cross", frac, 0).tolist())
                    orows.append(dict(target=tgt, method=m, frac=frac, jaccard_self_vs_cross=len(a & b) / len(a | b)))
        pd.DataFrame(orows).to_csv(out / "selection_overlap.csv", index=False)
    except Exception as e:
        log("overlap skipped:", e)
    # paired tests vs random (same target, frac, seed)
    prow = []
    for r in tb[tb.method != "random"].itertuples():
        rr = tb[(tb.method == "random") & (tb.target == r.target) & (tb.frac == r.frac) & (tb.seed == r.seed)]
        if rr.empty:
            continue
        pa, pb = load_preds(r.run_id), load_preds(rr.iloc[0].run_id)
        yt = labels[pa["test_idx"]]
        ca, cb = test_pred(pa) == yt, test_pred(pb) == yt
        pv, b, c = mcnemar_p(ca, cb)
        d = ca.astype(np.int8) - cb.astype(np.int8)
        bs = d[np.random.RandomState(0).randint(0, len(d), (1000, len(d)))].mean(1)
        prow.append(dict(run_id=r.run_id, target=r.target, method=r.method, source=r.source, frac=r.frac, seed=r.seed,
                         diff_vs_random=float(d.mean()), ci_lo=float(np.percentile(bs, 2.5)),
                         ci_hi=float(np.percentile(bs, 97.5)), mcnemar_p=pv))
    if prow:
        pt = pd.DataFrame(prow)
        pt["p_holm"] = holm(pt["mcnemar_p"].values)
        pt.to_csv(out / "prune_vs_random_tests.csv", index=False)
    # figures
    for tgt in sorted(g.target.unique()):
        gg = g[g.target == tgt]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (m, s), d in gg[gg.method != "random"].groupby(["method", "source"]):
            d = d.sort_values("frac")
            ax.plot(d.frac * 100, d.acc_mean * 100, marker="o", ls="-" if s == "cross" else "--", label=f"{m} ({s}-scores)")
        d = gg[gg.method == "random"].sort_values("frac")
        if len(d):
            ax.plot(d.frac * 100, d.acc_mean * 100, marker="s", color="k", label="random")
        if not base.empty and tgt in set(base.target):
            ax.axhline(base[base.target == tgt]["acc"].mean() * 100, color="gray", ls=":", label="full data")
        ax.set_xlabel("% of training data kept (class-balanced)")
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"Pruning transfer, target = {tgt}")
        ax.legend(fontsize=7)
        savefig(out / f"fig_pruning_{tgt}.png")
    log("report written ->", out)


# ----------------------------------------------------------------------------- pilot
def stage_pilot(args):
    import torch
    import torch.nn.functional as F
    D = None
    if (W / "cache" / "prep_done.json").exists():
        D = get_data()
    check_models(args.models.split(","))
    rows = []
    for m in args.models.split(","):
        model = build_model(m, not args.scratch).to(DEV).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = make_scaler()
        if D is not None:
            n = len(D.X)
        x_all = None
        gen = torch.Generator(device=DEV.type)
        gen.manual_seed(0)
        its = 15
        for it in range(its + 3):
            if it == 3:
                if DEV.type == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
            if D is not None:
                gi = torch.randint(0, n, (BS,), device=DEV, generator=gen)
                xb, yb = augment(D.X[gi], gen, D), D.y[gi]
            else:
                xb = torch.randn(BS, 3, IMG, IMG, device=DEV).contiguous(memory_format=torch.channels_last)
                yb = torch.randint(0, NC or 38, (BS,), device=DEV)
            with autocast_ctx():
                out = model(xb)
            loss = F.cross_entropy(out.float(), yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        per_it = (time.time() - t) / its
        ntr = 38000
        ep_s = per_it * math.ceil(ntr / BS)
        rows.append(dict(model=m, sec_per_iter=per_it, est_sec_per_epoch=ep_s, est_run_min=ep_s * args.epochs / 60))
        log(f"pilot {m}: {per_it * 1000:.0f} ms/iter -> ~{ep_s:.0f}s/epoch -> ~{ep_s * args.epochs / 60:.1f} min/run ({args.epochs} epochs, ~38k train imgs)")
        del model, opt
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    pdf = pd.DataFrame(rows)
    tot = sum(r["est_run_min"] for r in rows) * len(MAIN_SEEDS)
    log(f"estimated Day-1 main training: {tot / 60:.1f} h (all models x {len(MAIN_SEEDS)} seeds)")
    pdf.to_csv(W / "pilot_speed.csv", index=False)


# ----------------------------------------------------------------------------- drivers
def run_day1(args):
    stage_prep(args)
    stage_train_main(args)
    stage_analyze_main(args)
    stage_train_var(args)
    stage_analyze_var(args)
    log("DAY 1 COMPLETE. Save this notebook's output; Day 2 will restore from it.")


def run_day2(args):
    stage_prep(args)                 # no-op when restored
    stage_prune(args)
    stage_prune_seed2(args)
    stage_report(args)
    log("DAY 2 COMPLETE.")


STAGES = dict(prep=stage_prep, train_main=stage_train_main, analyze_main=stage_analyze_main,
              train_var=stage_train_var, analyze_var=stage_analyze_var, prune=stage_prune,
              prune_seed2=stage_prune_seed2, report=stage_report, pilot=stage_pilot,
              day1=run_day1, day2=run_day2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--work", default="/kaggle/working/pv_out" if os.path.exists("/kaggle") else "./pv_out")
    ap.add_argument("--data", default=None, help="folder that contains the class sub-folders (auto-detected on Kaggle)")
    ap.add_argument("--restore", default=None, help="'auto' or path of a previous output folder")
    ap.add_argument("--hours", type=float, default=11.0, help="stop cleanly after this many hours")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--models", default=",".join(SHORTS))
    ap.add_argument("--seeds", default=",".join(map(str, MAIN_SEEDS)))
    ap.add_argument("--scratch", action="store_true", help="random init (no pretrained weights); lr x3")
    ap.add_argument("--save-weights", action="store_true", help="also save final fp16 weights per full-data run (adds ~0.6 GB)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--phash-t", type=int, default=PHASH_T)
    ap.add_argument("--max-per-class", type=int, default=0, help="debug: cap images per class")
    ap.add_argument("--targets", default="mbv3,r50")
    ap.add_argument("--cross", default="cnxt")
    ap.add_argument("--fracs", default="0.5,0.3,0.7")
    ap.add_argument("--keep", default="hard", choices=["hard", "easy"])
    args, _ = ap.parse_known_args(argv)
    init(args)
    try:
        STAGES[args.stage](args)
    except TimeUp:
        log("TIME BUDGET REACHED - progress is checkpointed. Save this notebook's output, then re-run the SAME "
            "command with --restore auto in a new session; finished runs are skipped and the current run resumes.")


def _in_notebook():
    return "ipykernel" in sys.modules or "IPython" in sys.modules and hasattr(sys.modules["IPython"], "get_ipython") \
        and sys.modules["IPython"].get_ipython() is not None


if __name__ == "__main__" and not _in_notebook():
    main()
# In a notebook, paste/import this file in one cell, then run a stage in the next cell, e.g.:
#     main(["pilot"])        main(["day1"])        main(["day2", "--restore", "auto"])
