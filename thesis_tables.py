"""
Thesis tables for the Nepali license-plate project  (prints in terminal + saves CSV)

  Table 4.2  Dataset summary
  Table 5.1  Experimental setup
  Table 5.2  Restoration quality (PSNR / SSIM)  : blurred input vs restoration methods
  Table 5.3  Accuracy : blurred vs restored      (character + full-plate accuracy)
  Table 5.4  Comparison with baseline classifiers on the SAME test set
  Table 6.1  Budget / compute (runtime is measured, costs are for YOU to fill)

Run:    python thesis_tables.py --data .\\dataset
Option: python thesis_tables.py --data .\\dataset --eval valid test --blur 2.0
Needs:  pip install opencv-python numpy
Output: .\\tables\\*.csv  and  .\\tables\\all_tables.txt

HOW IT WORKS (be honest about this in the thesis):
  * Your dataset has no separate sharp/blurred pairs, so the dataset images are used as
    the SHARP reference. A synthetic blur (Gaussian + motion) is applied to make the
    "blurred input", then each restoration method tries to recover it. PSNR/SSIM compare
    the restored image to the original sharp image.
  * Accuracy uses the dataset's labelled character boxes, a HOG + kNN classifier trained on
    the TRAIN split, and is tested on the --eval splits (default valid + test).
  * Real-ESRGAN is NOT included (it needs a downloaded neural model). Add its row by hand.
"""
import os, sys, glob, time, csv, platform, argparse, shutil, subprocess
import numpy as np, cv2

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".", help="folder containing train/valid/test")
ap.add_argument("--out", default="tables", help="output folder")
ap.add_argument("--eval", nargs="+", default=["valid", "test"], help="splits used for testing")
ap.add_argument("--blur", type=float, default=2.0, help="gaussian blur sigma of the synthetic blur")
ap.add_argument("--motion", type=int, default=9, help="motion blur length in pixels (0 = off)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()

NAMES = ['0','1','2','3','4','5','6','7','8','9','ba','cha','ga','gha','ja','kha',
         'license-plate','pa','pradesh']

# ---------------------------------------------------------------- printing / saving
ALL_TEXT = []
def show(title, header, rows, fname):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = "+-" + "-+-".join("-"*x for x in w) + "-+"
    out = ["", title, line,
           "| " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(header)) + " |", line]
    out += ["| " + " | ".join(r[i].ljust(w[i]) for i in range(len(header))) + " |" for r in rows]
    out.append(line)
    txt = "\n".join(out); print(txt); ALL_TEXT.append(txt)
    with open(os.path.join(args.out, fname), "w", newline="", encoding="utf-8-sig") as fh:
        cw = csv.writer(fh); cw.writerow(header); cw.writerows(rows)

# ---------------------------------------------------------------- dataset helpers
def read_labels(path):
    boxes = []
    for ln in open(path).read().strip().splitlines():
        p = ln.split()
        if len(p) < 5:
            continue
        c = int(p[0]); v = list(map(float, p[1:]))
        if len(v) == 4:
            xc, yc, w, h = v
        else:
            xs, ys = v[0::2], v[1::2]
            xc, yc = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
            w, h = max(xs)-min(xs), max(ys)-min(ys)
        boxes.append(dict(cls=NAMES[c], xc=xc, yc=yc, w=w, h=h))
    return boxes

def reading_order(chars):
    if not chars:
        return []
    xs = np.array([c['xc'] for c in chars]); ys = np.array([c['yc'] for c in chars])
    hs = np.median([c['h'] for c in chars])
    if len(chars) >= 4 and np.ptp(xs) > 0:
        a, b = np.polyfit(xs, ys, 1); res = ys - (a*xs + b)
        if np.abs(res).max() > 0.45*hs:
            o = np.argsort(ys); gaps = np.diff(ys[o])
            for k in np.argsort(-gaps):
                top = [chars[i] for i in o[:k+1]]; bot = [chars[i] for i in o[k+1:]]
                if min(len(top), len(bot)) >= 2 and gaps[k] > 0.15*hs:
                    return sorted(top, key=lambda c: c['xc']) + sorted(bot, key=lambda c: c['xc'])
    return sorted(chars, key=lambda c: c['xc'])

def load_split(split):
    items = []
    for ip in sorted(glob.glob(os.path.join(args.data, split, "images", "*.*"))):
        if not ip.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lp = os.path.join(args.data, split, "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
        if os.path.exists(lp):
            items.append((ip, lp))
    return items

def binarize(gray):
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = 255 - th
    return th

def crops_of(img, chars):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    out = []
    for c in chars:
        x1 = max(0, int((c['xc']-c['w']/2)*W)); x2 = min(W, int((c['xc']+c['w']/2)*W))
        y1 = max(0, int((c['yc']-c['h']/2)*H)); y2 = min(H, int((c['yc']+c['h']/2)*H))
        if x2 - x1 < 3 or y2 - y1 < 3:
            out.append(None); continue
        out.append(binarize(gray[y1:y2, x1:x2]))
    return out

# ---------------------------------------------------------------- features / classifiers
def feat_hog(crop):
    r = cv2.resize(255 - crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=1); gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx*gx + gy*gy); ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    bins = np.minimum(ang.astype(int), 8); hog = []
    for cy in range(4):
        for cx in range(4):
            m = mag[cy*8:(cy+1)*8, cx*8:(cx+1)*8].ravel(); bb = bins[cy*8:(cy+1)*8, cx*8:(cx+1)*8].ravel()
            h = np.bincount(bb, weights=m, minlength=9); hog.append(h / (np.linalg.norm(h) + 1e-6))
    small = cv2.resize(r, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([np.concatenate(hog), small]).astype(np.float32)

def feat_pixels(crop):
    return (cv2.resize(255 - crop, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()

class KNN:
    def __init__(self, X, y, k=3):
        self.X, self.y, self.k = np.array(X, np.float32), np.array(y), k
    def predict(self, f):
        d = ((self.X - f)**2).sum(1); idx = np.argsort(d)[:self.k]; votes = {}
        for i in idx:
            votes[self.y[i]] = votes.get(self.y[i], 0) + 1/(1e-6 + d[i])
        return max(votes, key=votes.get)

class Template:
    """Nearest class-mean template (very simple 'template matching' baseline)."""
    def __init__(self, X, y):
        X, y = np.array(X, np.float32), np.array(y)
        self.cls = sorted(set(y.tolist())); self.m = np.array([X[y == c].mean(0) for c in self.cls])
    def predict(self, f):
        return self.cls[int(np.argmin(((self.m - f)**2).sum(1)))]

# ---------------------------------------------------------------- degradation + restoration
rng = np.random.RandomState(args.seed)

def degrade(img):
    out = cv2.GaussianBlur(img, (0, 0), args.blur) if args.blur > 0 else img.copy()
    if args.motion > 1:
        k = np.zeros((args.motion, args.motion), np.float32); k[args.motion//2, :] = 1.0
        M = cv2.getRotationMatrix2D((args.motion/2 - 0.5, args.motion/2 - 0.5), float(rng.uniform(-20, 20)), 1.0)
        k = cv2.warpAffine(k, M, (args.motion, args.motion)); k /= max(k.sum(), 1e-6)
        out = cv2.filter2D(out, -1, k)
    return out

def m_unsharp(img):
    b = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1.8, b, -0.8, 0)

def m_wiener(img, sigma=None, K=0.01):
    sigma = sigma or args.blur
    h, w = img.shape[:2]; ks = int(6*sigma) | 1
    g = cv2.getGaussianKernel(ks, sigma); g = g @ g.T
    psf = np.zeros((h, w), np.float32); psf[:ks, :ks] = g[:min(ks, h), :min(ks, w)]
    psf = np.roll(psf, (-ks//2, -ks//2), (0, 1)); H = np.fft.fft2(psf)
    out = np.zeros_like(img, np.float32)
    for c in range(img.shape[2]):
        G = np.fft.fft2(img[:, :, c].astype(np.float32))
        out[:, :, c] = np.real(np.fft.ifft2(G * np.conj(H) / (np.abs(H)**2 + K)))
    return np.clip(out, 0, 255).astype(np.uint8)

def m_pipeline(img):
    """Same idea as your plate_pipeline.py deblur(): denoise + unsharp + CLAHE (kept at 1x so PSNR is comparable)."""
    den = cv2.fastNlMeansDenoisingColored(img, None, 4, 4, 7, 21)
    b = cv2.GaussianBlur(den, (0, 0), 2.0); sh = cv2.addWeighted(den, 1.8, b, -0.8, 0)
    l, a, bb = cv2.split(cv2.cvtColor(sh, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, bb]), cv2.COLOR_LAB2BGR)

METHODS = [("Blurred input (no restoration)", lambda x: x),
           ("Unsharp masking", m_unsharp),
           ("Wiener deconvolution", m_wiener),
           ("Proposed (denoise + sharpen + CLAHE)", m_pipeline)]

# ---------------------------------------------------------------- metrics
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64))**2)
    return 99.0 if mse < 1e-10 else 10*np.log10(255.0**2 / mse)

def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    mu1, mu2 = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    s11 = cv2.GaussianBlur(a*a, (11, 11), 1.5) - mu1**2; s22 = cv2.GaussianBlur(b*b, (11, 11), 1.5) - mu2**2
    s12 = cv2.GaussianBlur(a*b, (11, 11), 1.5) - mu1*mu2
    return float((((2*mu1*mu2 + C1)*(2*s12 + C2)) / ((mu1**2 + mu2**2 + C1)*(s11 + s22 + C2))).mean())

# ================================================================ TABLE 4.2  dataset summary
splits = {}
for sp in ("train", "valid", "test"):
    imgs = load_split(sp); nchar = 0; plates = 0; dims = []
    for ip, lp in imgs:
        b = read_labels(lp); nchar += sum(x['cls'] != 'license-plate' for x in b)
        plates += sum(x['cls'] == 'license-plate' for x in b)
        im = cv2.imread(ip)
        if im is not None:
            dims.append(im.shape[:2])
    splits[sp] = (imgs, nchar, plates, dims)
tot_i = sum(len(v[0]) for v in splits.values()); tot_c = sum(v[1] for v in splits.values())
alld = [d for v in splits.values() for d in v[3]]
rows = []
for sp, (imgs, nchar, plates, dims) in splits.items():
    rows.append([sp, len(imgs), plates, nchar, f"{100*len(imgs)/max(tot_i,1):.1f}%"])
rows.append(["TOTAL", tot_i, sum(v[2] for v in splits.values()), tot_c, "100%"])
show("Table 4.2  Dataset summary", ["Split", "Images", "Plate boxes", "Character boxes", "Share"], rows, "table_4_2_dataset.csv")
if alld:
    hs = [d[0] for d in alld]; ws = [d[1] for d in alld]
    show("Table 4.2b  Dataset details", ["Item", "Value"],
         [["Language / script", "Nepali (Devanagari)"], ["Source", "Roboflow YOLO-format export (your dataset)"],
          ["Character classes", f"{len([n for n in NAMES if n != 'license-plate'])} ({', '.join(n for n in NAMES if n != 'license-plate')})"],
          ["Image height (min / mean / max)", f"{min(hs)} / {int(np.mean(hs))} / {max(hs)} px"],
          ["Image width  (min / mean / max)", f"{min(ws)} / {int(np.mean(ws))} / {max(ws)} px"]],
         "table_4_2b_dataset_details.csv")

# ================================================================ TABLE 5.1  experimental setup
def gpu_name():
    if shutil.which("nvidia-smi"):
        try:
            return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           text=True, timeout=10).strip().splitlines()[0]
        except Exception:
            pass
    return "None detected (CPU only)"

def ram_gb():
    try:
        if os.name == "nt":
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tp", ctypes.c_ulonglong),
                            ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return f"{s.tp/2**30:.1f} GB"
        return f"{os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30:.1f} GB"
    except Exception:
        return "unknown"

ntr = len(splits['train'][0]); nev = sum(len(splits[s][0]) for s in args.eval if s in splits)
show("Table 5.1  Experimental setup", ["Item", "Value"],
     [["CPU", platform.processor() or platform.machine()], ["CPU threads", os.cpu_count()],
      ["RAM", ram_gb()], ["GPU", gpu_name()], ["OS", f"{platform.system()} {platform.release()} ({platform.version()})"],
      ["Python", platform.python_version()], ["OpenCV", cv2.__version__], ["NumPy", np.__version__],
      ["Classifier", "HOG-style features + kNN (k=3), no neural network"],
      ["Optimizer / learning rate / batch / epochs", "Not applicable (kNN has no gradient training)"],
      ["Train split", f"train ({ntr} images)"], ["Test split", f"{' + '.join(args.eval)} ({nev} images)"],
      ["Synthetic blur", f"Gaussian sigma={args.blur}, motion length={args.motion}px (random angle +-20 deg)"]],
     "table_5_1_setup.csv")

# ================================================================ train classifiers (train split)
Xh, Xp, y = [], [], []
for ip, lp in splits['train'][0]:
    img = cv2.imread(ip); ch = [b for b in read_labels(lp) if b['cls'] != 'license-plate']
    for c, cr in zip(ch, crops_of(img, ch)):
        if cr is not None:
            Xh.append(feat_hog(cr)); Xp.append(feat_pixels(cr)); y.append(NAMES.index(c['cls']))
if len(y) < 10:
    print("\nERROR: train folder nai ba khub kom data. --data te train/valid/test thaka dorkar."); sys.exit(1)
CLF = {"HOG + kNN (ours)": (KNN(Xh, y), feat_hog),
       "Raw-pixel kNN (baseline)": (KNN(Xp, y), feat_pixels),
       "Template matching (baseline)": (Template(Xp, y), feat_pixels)}
print(f"\nClassifiers trained on {len(y)} character crops from train split")

# ================================================================ TABLE 5.2 + 5.3 + 5.4  evaluation
eval_items = [it for s in args.eval if s in splits for it in splits[s][0]]
if not eval_items:
    print("ERROR: --eval splits e kono image nai."); sys.exit(1)

psnrs = {m: [] for m, _ in METHODS}; ssims = {m: [] for m, _ in METHODS}
c_ok = {m: 0 for m, _ in METHODS}; p_ok = {m: 0 for m, _ in METHODS}; tot_c = 0; tot_p = 0
base_c = {k: 0 for k in CLF}; base_p = {k: 0 for k in CLF}
orig_c = 0; orig_p = 0
times = {m: 0.0 for m, _ in METHODS}

def seq_acc(img, chars, gt, clf, ff):
    cr = crops_of(img, chars); pr = []
    for cc in cr:
        pr.append(NAMES[int(clf.predict(ff(cc)))] if cc is not None else '?')
    return sum(a == b for a, b in zip(pr, gt)), pr == gt

n_img = 0
for ip, lp in eval_items:
    sharp = cv2.imread(ip)
    if sharp is None:
        continue
    chars = reading_order([b for b in read_labels(lp) if b['cls'] != 'license-plate'])
    if not chars:
        continue
    gt = [c['cls'] for c in chars]; blurred = degrade(sharp); n_img += 1
    tot_c += len(gt); tot_p += 1
    clf, ff = CLF["HOG + kNN (ours)"]
    a, b = seq_acc(sharp, chars, gt, clf, ff); orig_c += a; orig_p += int(b)
    for name, fn in METHODS:
        t = time.time(); res = fn(blurred); times[name] += time.time() - t
        if res.shape != sharp.shape:
            res = cv2.resize(res, (sharp.shape[1], sharp.shape[0]))
        psnrs[name].append(psnr(sharp, res)); ssims[name].append(ssim(sharp, res))
        a, b = seq_acc(res, chars, gt, clf, ff); c_ok[name] += a; p_ok[name] += int(b)
    for k, (cl, f2) in CLF.items():             # Table 5.4: baselines on the clean test images
        a, b = seq_acc(sharp, chars, gt, cl, f2); base_c[k] += a; base_p[k] += int(b)

rows = [[m, f"{np.mean(psnrs[m]):.2f}", f"{np.std(psnrs[m]):.2f}", f"{np.mean(ssims[m]):.4f}", f"{np.std(ssims[m]):.4f}"]
        for m, _ in METHODS]
show(f"Table 5.2  Restoration quality on {n_img} test images (higher is better)",
     ["Method", "PSNR (dB) mean", "PSNR std", "SSIM mean", "SSIM std"], rows, "table_5_2_restoration.csv")

pc = lambda a, b: f"{100*a/max(b,1):.1f}% ({a}/{b})"
rows = [["Original sharp image (upper bound)", pc(orig_c, tot_c), pc(orig_p, tot_p)]]
for m, _ in METHODS:
    rows.append([("Blurred input, no restoration" if m.startswith("Blurred") else "Restored with " + m),
                 pc(c_ok[m], tot_c), pc(p_ok[m], tot_p)])
show("Table 5.3  Accuracy: blurred vs restored (HOG + kNN classifier)",
     ["Input to classifier", "Character accuracy", "Full-plate accuracy"], rows, "table_5_3_accuracy.csv")

rows = [[k, pc(base_c[k], tot_c), pc(base_p[k], tot_p)] for k in CLF]
show("Table 5.4  Classifier comparison on the same test set (clean images, local baselines)",
     ["Method", "Character accuracy", "Full-plate accuracy"], rows, "table_5_4_comparison.csv")
print("NOTE 5.4: eta tomar dataset e chalano local baseline. Published paper-er method (jemon CNN/YOLO)\n"
      "          er number ekhane nei; oi gulo paper theke cite kore nijer hate row hishebe jog koro.")

# ================================================================ TABLE 6.1  budget / compute
total_t = time.time() - T0
show("Table 6.1  Budget and compute  (runtime measured; costs = fill in yourself)",
     ["Item", "Value"],
     [["Total runtime of this script", f"{total_t:.1f} s"],
      ["Restoration time per image (unsharp)", f"{1000*times['Unsharp masking']/max(n_img,1):.1f} ms"],
      ["Restoration time per image (Wiener)", f"{1000*times['Wiener deconvolution']/max(n_img,1):.1f} ms"],
      ["Restoration time per image (proposed)", f"{1000*times['Proposed (denoise + sharpen + CLAHE)']/max(n_img,1):.1f} ms"],
      ["Software cost", "0 BDT (Python, OpenCV, NumPy are free/open-source)"],
      ["Computer / laptop cost", "<< FILL IN >>"], ["Electricity", "<< FILL IN >>"],
      ["Dataset / annotation cost", "<< FILL IN (Roboflow free tier?) >>"], ["Other", "<< FILL IN >>"]],
     "table_6_1_budget.csv")

with open(os.path.join(args.out, "all_tables.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(ALL_TEXT) + "\n")
print(f"\nSaved CSV + all_tables.txt in: {os.path.abspath(args.out)}")
