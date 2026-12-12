"""
Nepali license plate -> paper-style figures (like the BRTA / Bangla plate paper).

Per image it saves TWO pictures in the output folder:
  <name>_pipeline.png : Input -> Dilation -> Extracting plate region -> Character segmentation
  <name>_table.png    : Input Image | Desired Prediction | Actual Prediction (red box = wrong)
  <name>_result.png   : plate detected + every character labelled + text under the pic
                        (Province/City, Lot, Class, Vehicle No)   + results.csv

"Desired"  = the true labels from your dataset.
"Actual"   = a small HOG + kNN character classifier trained on the TRAIN split
             and tested on valid/test crops (so mistakes can really happen).

Run:   python plate_figure.py --data .\\dataset
Extra: python plate_figure.py --data .\\dataset --splits valid test --limit 10
Needs: pip install opencv-python numpy pillow
"""
import os, sys, re, glob, argparse
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".", help="folder containing train/valid/test")
ap.add_argument("--out", default="figures", help="output folder")
ap.add_argument("--splits", nargs="+", default=["valid", "test"], help="splits to draw")
ap.add_argument("--limit", type=int, default=0, help="max images to draw (0 = all)")
ap.add_argument("--source", choices=["pred", "truth"], default="pred",
                help="pred = classifier prediction (default), truth = dataset labels")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

NAMES = ['0','1','2','3','4','5','6','7','8','9','ba','cha','ga','gha','ja','kha',
         'license-plate','pa','pradesh']
DEV = {'0':'०','1':'१','2':'२','3':'३','4':'४','5':'५','6':'६','7':'७','8':'८','9':'९',
       'ba':'बा','cha':'च','ga':'ग','gha':'घ','ja':'ज','kha':'ख','pa':'प','pradesh':'प्रदेश'}

# ---------------------------------------------------------------- helpers
def font(size, bold=False):
    for p in (r"C:\Windows\Fonts\Nirmala.ttf", r"C:\Windows\Fonts\mangal.ttf",
              r"C:\Windows\Fonts\arial.ttf",
              "/usr/share/fonts/truetype/google-fonts/Poppins-Regular.ttf"):
        if bold:
            pb = p.replace("Nirmala.ttf", "NirmalaB.ttf").replace("arial.ttf", "arialbd.ttf") \
                  .replace("Regular", "Bold")
            if os.path.exists(pb):
                return ImageFont.truetype(pb, size)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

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
    """Return chars in reading order (1 line, or top line then bottom line)."""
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

def binarize(gray):
    """Otsu, then make it black character on white background."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:              # background came out black -> flip
        th = 255 - th
    return th

def char_crops(img, chars):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for c in chars:
        x1 = max(0, int((c['xc']-c['w']/2)*W)); x2 = min(W, int((c['xc']+c['w']/2)*W))
        y1 = max(0, int((c['yc']-c['h']/2)*H)); y2 = min(H, int((c['yc']+c['h']/2)*H))
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        c['_ok'] = True
        out.append((c['cls'], binarize(gray[y1:y2, x1:x2])))
    return out

def bgr_to_pil(a):
    return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))

def fit_height(pil, h):
    return pil.resize((max(1, int(pil.width*h/pil.height)), h), Image.LANCZOS)

# ---------------------------------------------------------------- classifier
# Pure numpy/cv2-core version (no cv2.HOGDescriptor / cv2.ml needed)
def feat(crop):
    r = cv2.resize(255 - crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=1); gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx*gx + gy*gy); ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    bins = np.minimum(ang.astype(int), 8)
    hog = []
    for cy in range(4):
        for cx in range(4):
            m = mag[cy*8:(cy+1)*8, cx*8:(cx+1)*8].ravel(); bb = bins[cy*8:(cy+1)*8, cx*8:(cx+1)*8].ravel()
            h = np.bincount(bb, weights=m, minlength=9)
            hog.append(h / (np.linalg.norm(h) + 1e-6))
    small = cv2.resize(r, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([np.concatenate(hog), small]).astype(np.float32)

def load_split(split):
    items = []
    for ip in sorted(glob.glob(os.path.join(args.data, split, "images", "*.*"))):
        if not ip.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lp = os.path.join(args.data, split, "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
        if os.path.exists(lp):
            items.append((ip, lp))
    return items

class KNN:
    def __init__(self, X, y, k=3):
        self.X, self.y, self.k = np.array(X, np.float32), np.array(y), k
    def predict(self, f):
        d = ((self.X - f)**2).sum(1)
        idx = np.argsort(d)[:self.k]
        votes = {}
        for i in idx:
            votes[self.y[i]] = votes.get(self.y[i], 0) + 1/(1e-6 + d[i])
        return max(votes, key=votes.get)

def train_classifier():
    X, y = [], []
    for ip, lp in load_split("train"):
        img = cv2.imread(ip)
        chars = [b for b in read_labels(lp) if b['cls'] != 'license-plate']
        for cls, cr in char_crops(img, chars):
            X.append(feat(cr)); y.append(NAMES.index(cls))
    if len(X) < 10:
        return None
    print(f"Classifier trained on {len(X)} character crops from train split")
    return KNN(X, y)

def predict(clf, crop):
    if clf is None:
        return None
    return NAMES[int(clf.predict(feat(crop)))]

# ---------------------------------------------------------------- pipeline figure
def pipeline_panels(img):
    """Real classical steps: threshold -> dilation -> contour boxes."""
    w = 420
    small = cv2.resize(img, (w, int(img.shape[0]*w/img.shape[1])))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 12)
    dil = cv2.dilate(th, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    dil_rgb = cv2.cvtColor(dil, cv2.COLOR_GRAY2BGR)
    reg = dil_rgb.copy()
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0]*small.shape[1]
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if 0.002*area < bw*bh < 0.8*area:
            cv2.rectangle(reg, (x, y), (x+bw, y+bh), (255, 80, 80), 1)
    return bgr_to_pil(small), bgr_to_pil(dil_rgb), bgr_to_pil(reg)

def safe_save(im, path):
    """Save robustly on Windows: clean file name, absolute path, retry with another name if locked."""
    folder, fn = os.path.split(path)
    fn = re.sub(r'[^A-Za-z0-9_.\-]', '_', fn)
    path = os.path.abspath(os.path.join(folder, fn))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    last = None
    for k in range(4):
        try:
            im.save(path)
            return path
        except OSError as e:
            last = e
            root, ext = os.path.splitext(os.path.abspath(os.path.join(folder, fn)))
            path = f"{root}_v{k+2}{ext}"
    print(f"   !! save failed: {last}")
    return None

def arrow(d, x, y1, y2, col=(0, 0, 0)):
    d.line([(x, y1), (x, y2)], fill=col, width=3)
    d.polygon([(x-8, y2-10), (x+8, y2-10), (x, y2+2)], fill=col)

def make_pipeline(img, crops, out_path):
    inp, dil, reg = pipeline_panels(img)
    H = 240
    inp, dil, reg = fit_height(inp, H), fit_height(dil, H), fit_height(reg, H)
    f, fb = font(22), font(24, True)
    pad = 40
    W = inp.width + dil.width + reg.width + pad*4
    # character strip (black background, white boxed characters, like the paper)
    cells = []
    for cls, cr in crops:
        c = cv2.copyMakeBorder(cr, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
        cells.append(fit_height(Image.fromarray(c).convert("RGB"), 110))
    strip_w = sum(c.width for c in cells) + 12*(len(cells)+1)
    W = max(W, strip_w + 2*pad)
    Ht = 40 + H + 70 + 40 + 110 + 20 + 70
    canvas = Image.new("RGB", (W, Ht), "white"); d = ImageDraw.Draw(canvas)

    y = 20
    x = pad
    for im, label in ((inp, "Input"), (dil, "Dilation"), (reg, "Extracting License\nplate Region")):
        canvas.paste(im, (x, y)); d.rectangle([x-1, y-1, x+im.width, y+im.height], outline="black", width=2)
        tw = max(d.textlength(t, font=fb) for t in label.split("\n"))
        for i, t in enumerate(label.split("\n")):
            d.text((x + (im.width-d.textlength(t, font=fb))/2, y+H+8+i*28), t, fill="black", font=fb)
        x += im.width + pad
        if label != "Extracting License\nplate Region":
            arrow_y = y + H//2
            d.line([(x-pad+6, arrow_y), (x-6, arrow_y)], fill="black", width=3)
            d.polygon([(x-16, arrow_y-8), (x-16, arrow_y+8), (x-4, arrow_y)], fill="black")
    y2 = y + H + 80
    arrow(d, W//2, y2, y2+34)
    y3 = y2 + 44
    d.rectangle([pad, y3, W-pad, y3+134], fill="black")
    x = pad + 12 + max(0, (W-2*pad-strip_w)//2)
    for c in cells:
        canvas.paste(c, (x, y3+12)); x += c.width + 12
    t = "Character Segmentation"
    d.text(((W-d.textlength(t, font=fb))/2, y3+146), t, fill="black", font=fb)
    safe_save(canvas, out_path)

# ---------------------------------------------------------------- table figure
def label_cell(crop, text, idx, wrong=False, h=90):
    """idx = serial number (1,2,3...), text = predicted class in Latin (ba, 9, pa ...)"""
    im = fit_height(Image.fromarray(crop).convert("RGB"), h)
    cell_w = max(im.width + 16, 112)
    top = 46
    cell = Image.new("RGB", (cell_w, h + top + 8), "white"); d = ImageDraw.Draw(cell)
    d.text((cell_w//2, 2), f"{idx}", fill=(0, 0, 160), font=font(16, True), anchor="mt")
    d.text((cell_w//2, 24), f"predicted: {text}", fill="black", font=font(14), anchor="mt")
    cell.paste(im, ((cell_w-im.width)//2, top))
    if wrong:
        d.rectangle([2, top-4, cell_w-3, h+top+5], outline=(150, 0, 0), width=4)
    return cell

def row_of_cells(cells, max_w):
    """wrap cells into rows no wider than max_w"""
    rows, cur, w = [], [], 0
    for c in cells:
        if cur and w + c.width > max_w:
            rows.append(cur); cur, w = [], 0
        cur.append(c); w += c.width
    if cur:
        rows.append(cur)
    out = []
    for r in rows:
        im = Image.new("RGB", (sum(c.width for c in r), max(c.height for c in r)), "white")
        x = 0
        for c in r:
            im.paste(c, (x, 0)); x += c.width
        out.append(im)
    return out

def stack(ims, pad=8):
    W = max(i.width for i in ims); H = sum(i.height for i in ims) + pad*(len(ims)-1)
    s = Image.new("RGB", (W, H), "white"); y = 0
    for i in ims:
        s.paste(i, (0, y)); y += i.height + pad
    return s

def make_table(img, crops, preds, out_path):
    right_w = 760
    desired = [label_cell(cr, c, i+1) for i, (c, cr) in enumerate(crops)]
    actual = [label_cell(cr, p if p else '-', i+1, wrong=(p is not None and p != c))
              for i, ((c, cr), p) in enumerate(zip(crops, preds))]
    d_im = stack(row_of_cells(desired, right_w - 20))
    a_im = stack(row_of_cells(actual, right_w - 20))
    inp = bgr_to_pil(img); inp = fit_height(inp, 130)
    if inp.width > 320:
        inp = inp.resize((320, int(inp.height*320/inp.width)))
    heights = [max(inp.height, 60) + 30, d_im.height + 30, a_im.height + 30]
    left_w = 190
    W, H = left_w + right_w + 3, sum(heights) + 4
    canvas = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(canvas)
    fb = font(26, True)
    y = 2
    labels = ["Input\nImage", "Desired\nPrediction", "Actual\nPrediction"]
    contents = [inp, d_im, a_im]
    for lab, ct, hh in zip(labels, contents, heights):
        d.rectangle([2, y, left_w, y+hh], outline="black", width=4)
        d.rectangle([left_w, y, W-3, y+hh], outline="black", width=4)
        lines = lab.split("\n")
        ty = y + hh//2 - 18*len(lines)
        for i, t in enumerate(lines):
            d.text((left_w//2+1, ty + i*36), t, fill="black", font=fb, anchor="mt")
        canvas.paste(ct, (left_w + (right_w-ct.width)//2, y + (hh-ct.height)//2))
        y += hh
    safe_save(canvas, out_path)

# ---------------------------------------------------------------- result figure (plate + labels + text)
ROLE_COL = {'province': (0, 114, 255), 'lot': (40, 170, 60), 'class': (255, 140, 0), 'number': (170, 60, 200)}
ROLE_TITLE = {'province': 'Province / City code', 'lot': 'Lot number',
              'class': 'Vehicle class', 'number': 'Vehicle number'}

def dev_font(size):
    """Font that can draw Devanagari (Windows: Nirmala / Mangal). None if not found."""
    cands = [r"C:\Windows\Fonts\Nirmala.ttf", r"C:\Windows\Fonts\Nirmala.ttc", r"C:\Windows\Fonts\mangal.ttf",
             r"C:\Windows\Fonts\Kokila.ttf", r"C:\Windows\Fonts\Utsaah.ttf", r"C:\Windows\Fonts\Aparaj.ttf",
             "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
             "/usr/share/fonts/truetype/google-fonts/Poppins-Regular.ttf"]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return None

def parse_roles(toks):
    roles, i, n = [], 0, len(toks)
    while i < n and not toks[i].isdigit(): roles.append('province'); i += 1
    while i < n and toks[i].isdigit():     roles.append('lot'); i += 1
    if i < n:                              roles.append('class'); i += 1
    while i < n:                           roles.append('number'); i += 1
    return roles

def dev_of(toks):
    return ''.join(DEV.get(t, '?') for t in toks)

def make_result(img, kept, names, gt_names, plate, out_path):
    roles = parse_roles(names)
    groups = {r: [n for n, rr in zip(names, roles) if rr == r] for r in ROLE_COL}
    # ---- picture with boxes
    sc = min(900 / img.shape[1], 620 / img.shape[0])
    pic = bgr_to_pil(img).resize((int(img.shape[1]*sc), int(img.shape[0]*sc)), Image.LANCZOS)
    iw, ih = pic.size
    d = ImageDraw.Draw(pic); ft = font(15, True)
    def tag(x, y, text, col, below=False):
        bb = d.textbbox((0, 0), text, font=ft); tw, th = bb[2]-bb[0]+8, bb[3]-bb[1]+8
        x = max(0, min(x, iw-tw)); y = (y if below else y-th); y = max(0, min(y, ih-th))
        d.rectangle([x, y, x+tw, y+th], fill=col); d.text((x+4, y+2), text, fill="white", font=ft)
    if plate:
        pb = max(plate, key=lambda b: b['w']*b['h'])
        x1, y1 = (pb['xc']-pb['w']/2)*iw, (pb['yc']-pb['h']/2)*ih
        x2, y2 = (pb['xc']+pb['w']/2)*iw, (pb['yc']+pb['h']/2)*ih
    else:
        x1 = min((c['xc']-c['w']/2) for c in kept)*iw; x2 = max((c['xc']+c['w']/2) for c in kept)*iw
        y1 = min((c['yc']-c['h']/2) for c in kept)*ih; y2 = max((c['yc']+c['h']/2) for c in kept)*ih
    d.rectangle([x1, y1, x2, y2], outline=(220, 0, 0), width=4)
    tag(x1+4, y2-4, "license-plate", (220, 0, 0), below=False)
    for k, (c, n, g, r) in enumerate(zip(kept, names, gt_names, roles), 1):
        cx1, cy1 = (c['xc']-c['w']/2)*iw, (c['yc']-c['h']/2)*ih
        cx2, cy2 = (c['xc']+c['w']/2)*iw, (c['yc']+c['h']/2)*ih
        d.rectangle([cx1, cy1, cx2, cy2], outline=ROLE_COL[r], width=3)
        tag(cx1, cy1, f"{k}:{n}" + ("" if n == g else f" (GT {g})"), ROLE_COL[r])
    # ---- text panel
    f, fb, df = font(21), font(22, True), dev_font(23)
    rows = [("Full plate text", names, None)] + [(ROLE_TITLE[r], groups[r], r) for r in ROLE_COL]
    PW = max(iw, 780); line_h = 38
    ph = 20 + 44 + line_h*len(rows) + 20 + line_h + 16
    canvas = Image.new("RGB", (PW, ih + ph), (28, 28, 32))
    canvas.paste(pic, ((PW-iw)//2, 0)); dd = ImageDraw.Draw(canvas)
    ok = bool(groups['province'] and groups['class'] and groups['number'])
    y = ih + 16
    dd.text((20, y), "RESULT   " + ("OK" if ok else "CHECK"), fill=(120, 230, 120) if ok else (255, 190, 80), font=fb)
    y += 44
    for title, toks, r in rows:
        if r:
            dd.rectangle([20, y+6, 36, y+22], fill=ROLE_COL[r])
        dd.text((46, y), title, fill=(190, 200, 215), font=f)
        txt = " ".join(toks) if toks else "-"
        dd.text((290, y), txt, fill="white", font=fb)
        if toks and df:
            x = 290 + dd.textlength(txt, font=fb) + 24
            dd.text((x, y-2), dev_of(toks), fill=(255, 220, 120), font=df)
        y += line_h
    y += 20
    gt_txt = " ".join(gt_names); m = sum(a == b for a, b in zip(names, gt_names))
    dd.text((46, y), "Dataset label", fill=(190, 200, 215), font=f)
    dd.text((290, y), gt_txt, fill=(200, 200, 200), font=f)
    dd.text((290 + dd.textlength(gt_txt, font=f) + 24, y), f"match {m}/{len(names)}", fill=(255, 190, 80) if m < len(names) else (120, 230, 120), font=f)
    safe_save(canvas, out_path)
    return groups

# ---------------------------------------------------------------- main
svm = train_classifier()
if svm is None:
    print("Warning: train folder nai/kom data, tai Actual Prediction '-' dekhabe.")

count, right, total = 0, 0, 0
csv_rows = []
for split in args.splits:
    for ip, lp in load_split(split):
        if args.limit and count >= args.limit:
            break
        img = cv2.imread(ip)
        allb = read_labels(lp)
        plate_b = [b for b in allb if b['cls'] == 'license-plate']
        chars = reading_order([b for b in allb if b['cls'] != 'license-plate'])
        crops = char_crops(img, chars)
        if not crops:
            continue
        base = os.path.basename(ip)
        stem = base.split("_jpg")[0] if "_jpg" in base else os.path.splitext(base)[0]
        name = f"{split}_{stem}"
        try:
            preds = [predict(svm, cr) for _, cr in crops]
            make_pipeline(img, crops, os.path.join(args.out, name + "_pipeline.png"))
            make_table(img, crops, preds, os.path.join(args.out, name + "_table.png"))
            kept = [c for c in chars if c.get('_ok')]
            gt_names = [c['cls'] for c in kept]
            use = gt_names if args.source == "truth" else [p or '?' for p in preds]
            g = make_result(img, kept, use, gt_names, plate_b, os.path.join(args.out, name + "_result.png"))
            csv_rows.append([name, " ".join(use), "".join(DEV.get(t, '?') for t in use),
                             "".join(g['province']), "".join(g['lot']), "".join(g['class']),
                             "".join(g['number']), " ".join(gt_names)])
        except Exception as e:
            print(f"[{name:22}] SKIPPED: {type(e).__name__}: {e}")
            continue
        ok = sum(p == c for (c, _), p in zip(crops, preds)); right += ok; total += len(crops)
        print(f"[{name:22}] {ok}/{len(crops)} chars correct")
        count += 1

if total:
    print(f"\nDone: {count} images, character accuracy {right}/{total} = {100*right/total:.1f}%")
if csv_rows:
    import csv
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "text_latin", "text_devanagari", "province_city", "lot", "class", "number", "dataset_label"])
        w.writerows(csv_rows)
print("Output folder:", os.path.abspath(args.out))
