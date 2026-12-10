"""
exam_toolbox.py  -  02503 Image Analysis (DTU) exam helper
===========================================================
One file with (almost) every method from the learning objectives + the
approaches used in the example-exam notebooks.

USE IT
------
    from exam_toolbox import *          # or:  import exam_toolbox as et
    help_index()                        # list of ALL functions, grouped by topic
    exam_tips()                         # pitfalls collected from the practice exams
    help_index("otsu")                  # search for a function by keyword

Conventions
-----------
* Images are numpy arrays indexed [row, col]  (= [y, x]).
* Point arrays / landmarks / skimage transforms use (x, y) = (col, row).
* "float image"  = values in [0, 1];   "ubyte image" = uint8 in [0, 255].
* Every function has a short docstring. Plot functions call plt.show().

Run `python exam_toolbox.py` to self-test the whole file on synthetic data.
"""
import os
import re
import ast
import glob
import math
import time
import warnings
import itertools

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import norm
from scipy.spatial import distance
from scipy.io import loadmat

from skimage import io, color, measure, morphology, segmentation, filters, transform, feature
from skimage.util import img_as_float, img_as_ubyte
from skimage.morphology import disk
from skimage.color import label2rgb

# ---- optional packages (script still works without them) -------------------
import os
import re
import ast
import glob
import math
import time
import warnings
import itertools
import tempfile

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import norm
from scipy.spatial import distance
from scipy.io import loadmat

from skimage import io, color, measure, morphology, segmentation, filters, transform, feature
from skimage.util import img_as_float, img_as_ubyte
from skimage.morphology import disk
from skimage.color import label2rgb

import pandas as pd
import seaborn as sns
import pydicom as dicom
import cv2
import SimpleITK as sitk
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


# =============================================================================
# 1. DIGITAL IMAGES, IO, DISPLAY, DICOM            (L-1a, Lx-1)
# =============================================================================
def read_image(path, drop_alpha=True):
    """io.imread. Drops a 4th (alpha) channel from PNGs by default."""
    im = io.imread(path)
    if drop_alpha and im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]
    return im


def image_info(im, name="image"):
    """Print shape, dtype, min, max, mean, (rows, cols, channels)."""
    print(f"{name}: shape={im.shape}, dtype={im.dtype}, min={im.min()}, max={im.max()}, "
          f"mean={im.mean():.4f}, rows={im.shape[0]}, cols={im.shape[1]}, "
          f"channels={im.shape[2] if im.ndim == 3 else 1}")


def show(im, title="", cmap="gray", vmin=None, vmax=None, axis_off=True):
    """Show ONE image. For gray use cmap='gray'. vmin/vmax = gray value window
    (e.g. vmin=-200,vmax=500 for CT, vmin=im.min(),vmax=im.max() for auto-scale)."""
    plt.imshow(im, cmap=cmap if np.ndim(im) == 2 else None, vmin=vmin, vmax=vmax)
    plt.title(title)
    if axis_off:
        plt.axis("off")
    plt.show()


def show_many(images, titles=None, cmap="gray", figsize=None, vmin=None, vmax=None):
    """Show several images side by side."""
    n = len(images)
    titles = titles or [""] * n
    fig, ax = plt.subplots(1, n, figsize=figsize or (4 * n, 4), squeeze=False)
    for a, im, t in zip(ax[0], images, titles):
        a.imshow(im, cmap=cmap if np.ndim(im) == 2 else None, vmin=vmin, vmax=vmax)
        a.set_title(t)
        a.axis("off")
    plt.show()


def show_comparison(original, modified, modified_name="Modified", cmap="gray"):
    """The course's side-by-side helper (original | modified)."""
    show_many([original, modified], ["Original", modified_name], cmap=cmap)


def show_colormaps(im, cmaps=("jet", "cool", "hot", "pink", "copper", "coolwarm", "cubehelix", "terrain")):
    """Show a gray image with several color maps (Ex1)."""
    for cm in cmaps:
        plt.imshow(im, cmap=cm)
        plt.title(f"colormap: {cm}")
        plt.show()


def compute_histogram(im, bins=256, plot=True, title="Image histogram"):
    """Histogram. Returns (counts, bin_edges). Use counts[k], edges[k], edges[k+1]
    for a given bin; counts.argmax() = most common bin."""
    if plot:
        counts, edges, _ = plt.hist(im.ravel(), bins=bins)
        plt.title(title)
        plt.show()
    else:
        counts, edges = np.histogram(im.ravel(), bins=bins)
    return counts, edges


def most_common_range(im, bins=256):
    """(bin_index, count, left_edge, right_edge) of the fullest histogram bin."""
    counts, edges = np.histogram(im.ravel(), bins=bins)
    k = int(counts.argmax())
    return k, counts[k], edges[k], edges[k + 1]


def pixel_value(im, r, c, one_based=False):
    """Pixel at (row, col). one_based=True when the exam uses MATLAB-style
    1-based coordinates (it converts to the 0-based index for you)."""
    if one_based:
        r, c = r - 1, c - 1
    return im[r, c]


def set_region(im, r0, r1, c0, c1, value):
    """im[r0:r1, c0:c1] = value  on a COPY (slicing example, e.g. black rectangle)."""
    out = im.copy()
    out[r0:r1, c0:c1] = value
    return out


def mask_set(im, mask, value):
    """Return copy of im where mask pixels = value (value can be an RGB triple)."""
    out = im.copy()
    out[mask] = value
    return out


def color_bone_blue(gray, thresh=140):
    """gray -> RGB where pixels > thresh are blue (gray2rgb + mask)."""
    rgb = color.gray2rgb(gray)
    rgb[gray > thresh] = [0, 0, 255]
    return rgb


def to_gray(im):
    """RGB (alpha dropped) -> float gray image in [0,1] (color.rgb2gray)."""
    if im.ndim == 3:
        return color.rgb2gray(im[..., :3])
    return img_as_float(im)


def to_gray_ubyte(im):
    """RGB -> uint8 gray image."""
    return img_as_ubyte(to_gray(im))


def gray_to_rgb(gray):
    """gray -> 3-channel (color.gray2rgb)."""
    return color.gray2rgb(gray)


def rgb_to_gray_manual(im, weights=(0.2125, 0.7154, 0.0721)):
    """Y = wR*R + wG*G + wB*B.  skimage default weights (0.2125,0.7154,0.0721).
    Other common choice: (0.299, 0.587, 0.114). Use equal (1/3,1/3,1/3) for mean."""
    im = img_as_float(im[..., :3])
    return im[..., 0] * weights[0] + im[..., 1] * weights[1] + im[..., 2] * weights[2]


def to_float(im):
    """ubyte -> float [0,1]  (img_as_float: divides by 255)."""
    return img_as_float(im)


def to_ubyte(im):
    """float [0,1] -> uint8 [0,255] (img_as_ubyte; values must be in [0,1])."""
    return img_as_ubyte(im)


def rescale_img(im, factor):
    """Scale rows+cols with the SAME factor (anti-aliased). Returns float image."""
    kw = {"channel_axis": 2} if im.ndim == 3 else {}
    return transform.rescale(im, factor, anti_aliasing=True, **kw)


def resize_img(im, new_rows, new_cols):
    """Resize to a given (rows, cols); factors may differ."""
    return transform.resize(im, (new_rows, new_cols), anti_aliasing=True)


def rescale_to_width(im, width=400):
    """Rescale so the image gets exactly `width` columns."""
    return rescale_img(im, width / im.shape[1])


def get_channels(im):
    """(R, G, B) as separate 2D arrays."""
    return im[:, :, 0], im[:, :, 1], im[:, :, 2]


def show_channels(im, names=("Red", "Green", "Blue")):
    """Show the three channels as gray images."""
    show_many([im[:, :, i] for i in range(3)], list(names))


def keep_only_channel(im, ch):
    """RGB image where only channel ch (0=R,1=G,2=B) is kept (others 0)."""
    out = np.zeros_like(im)
    out[:, :, ch] = im[:, :, ch]
    return out


def profile(im, p0, p1, linewidth=1, plot=True):
    """Gray level profile between two points given as (row, col)."""
    p = measure.profile_line(im, p0, p1, linewidth=linewidth)
    if plot:
        plt.plot(p)
        plt.xlabel("Distance along line")
        plt.ylabel("Intensity")
        plt.show()
    return p


def show_height_map(im_gray, r0=0, r1=None, c0=0, c1=None):
    """3D height-map view of (a crop of) a gray image."""
    crop = im_gray[r0:r1, c0:c1]
    xx, yy = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surf = ax.plot_surface(xx, yy, crop, rstride=1, cstride=1, cmap=plt.cm.jet, linewidth=0)
    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.show()


def save_image(path, im):
    """io.imsave (creates folder if needed)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    io.imsave(path, im)


def read_dicom(path):
    """Return (pixel_array, ds). ds.Rows, ds.Columns, ds.RescaleSlope ... = header."""
    ds = dicom.dcmread(path)
    return ds.pixel_array, ds


def show_ct(im, vmin=-200, vmax=500, title=""):
    """Show 16-bit CT slice with window [vmin,vmax] (HU). Soft tissue ~ -200..500."""
    show(im, title, cmap="gray", vmin=vmin, vmax=vmax)


# Hounsfield reference values (L: Lx-6.2/6.3)
HU = {"air": -1000, "fat": -100, "water": 0, "soft_tissue": 40, "blood": 40, "bone": 1000}


def list_images(folder, pattern="*.png"):
    """Sorted list of files matching pattern (glob)."""
    return sorted(glob.glob(os.path.join(folder, pattern)))


# =============================================================================
# 2. PCA ON TABULAR DATA                            (L-1b, Lx-1b)
# =============================================================================
def standardize(X):
    """z-score every column: (x - mean) / std (np.std, ddof=0)."""
    return (X - X.mean(axis=0)) / X.std(axis=0)


def covariance(x, y, ddof=1):
    """Covariance of two measurement vectors."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - ddof)


def covariance_matrix(X, ddof=1, center=True):
    """Covariance matrix of data matrix X (rows = observations, cols = variables).
    Equivalent to np.cov(X, rowvar=False)."""
    Xc = X - X.mean(axis=0) if center else X
    return Xc.T @ Xc / (X.shape[0] - ddof)


def pca_eig(X, scale=False, fix_sign=True):
    """PCA by eigen-decomposition of the covariance matrix (np.linalg.eig).
    scale=True -> z-score first.  Returns dict:
      values (sorted desc), vectors (columns = PCs), explained (ratio),
      projected (scores = centered data @ vectors), mean, Xc."""
    Xc = (standardize(X) if scale else X - X.mean(axis=0))
    C = np.cov(Xc, rowvar=False)
    vals, vecs = np.linalg.eig(C)
    vals, vecs = np.real(vals), np.real(vecs)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if fix_sign:   # make largest |loading| of every PC positive (sign is arbitrary)
        for k in range(vecs.shape[1]):
            if vecs[np.argmax(np.abs(vecs[:, k])), k] < 0:
                vecs[:, k] *= -1
    return {"values": vals, "vectors": vecs, "explained": vals / vals.sum(),
            "projected": Xc @ vecs, "mean": X.mean(axis=0), "Xc": Xc}


def pca_sklearn(X, n_components=None):
    """sklearn PCA (subtracts the mean itself - pass RAW X). Returns fitted pca.
    pca.transform(X) = scores, pca.explained_variance_ratio_, pca.components_ (rows!)."""
    return PCA(n_components=n_components).fit(X)


def explained_variance_plot(ratio):
    """Plot per-component and cumulative explained variance."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ratio, "o-")
    ax[0].set_xlabel("Component number")
    ax[0].set_ylabel("Explained variance ratio")
    ax[1].plot(np.cumsum(ratio), "o-")
    ax[1].set_xlabel("Number of components")
    ax[1].set_ylabel("Cumulative explained variance")
    plt.show()


def n_components_for_variance(ratio, target=0.95):
    """Smallest number of PCs that explain >= target of the variance."""
    return int(np.searchsorted(np.cumsum(ratio), target) + 1)


def pairplot(X, columns=None):
    """seaborn pairplot of data (visualise covariance structure)."""
    df = pd.DataFrame(X, columns=columns)
    sns.pairplot(df)
    plt.show()


def pc_threshold_classifier(scores_pc, labels, pc=0, negative_is_positive=True):
    """Classifier 'PC<0 -> class 1'. Returns (predicted, accuracy%).
    labels are 0/1. Flip with negative_is_positive=False."""
    pred = (scores_pc[:, pc] < 0) if negative_is_positive else (scores_pc[:, pc] >= 0)
    pred = pred.astype(int)
    return pred, 100.0 * np.mean(pred == labels)


# =============================================================================
# 3. IMAGE ACQUISITION / CAMERA                     (L-2a, Lx-2)
# =============================================================================
def thin_lens(f=None, b=None, g=None):
    """Thin lens eq 1/f = 1/g + 1/b.  Give TWO of f, b, g (same unit); returns the third.
    f focal length, b = image distance (lens->CCD), g = object distance."""
    if f is None:
        return 1.0 / (1.0 / g + 1.0 / b)
    if b is None:
        return 1.0 / (1.0 / f - 1.0 / g)
    if g is None:
        return 1.0 / (1.0 / f - 1.0 / b)
    raise ValueError("leave exactly one of f, b, g as None")


def pixel_size(ccd_mm, n_pixels):
    """Physical size of one pixel [mm] = chip size / number of pixels."""
    return ccd_mm / n_pixels


def object_size_on_ccd(obj_mm, g_mm, b_mm):
    """Size of object's image on the CCD:  B = G * b / g   (similar triangles)."""
    return obj_mm * b_mm / g_mm


def object_size_in_pixels(obj_mm, g_mm, b_mm, ccd_mm, n_pixels):
    """How many pixels wide an object of obj_mm appears (b=f if not given)."""
    return object_size_on_ccd(obj_mm, g_mm, b_mm) / pixel_size(ccd_mm, n_pixels)


def real_size_from_pixels(n_px, ccd_mm, n_pixels, g_mm, b_mm):
    """Real object size [mm] from its length in pixels. (G = B * g / b)"""
    return n_px * pixel_size(ccd_mm, n_pixels) * g_mm / b_mm


def real_diameter_from_pixel_area(area_px, ccd_w_mm, img_w_px, g_mm, b_mm, ccd_h_mm=None, img_h_px=None):
    """Real diameter [mm] of a round object from its AREA in pixels
    (pupil question).  Pixels assumed square unless ccd_h/img_h given."""
    pw = ccd_w_mm / img_w_px
    ph = (ccd_h_mm / img_h_px) if ccd_h_mm else pw
    area_ccd = area_px * pw * ph
    d_ccd = 2 * math.sqrt(area_ccd / math.pi)
    return d_ccd * g_mm / b_mm


def fov_deg(ccd_mm, f_mm):
    """Field of view [deg] = 2*atan(d/(2f)) (use width for HFOV, height for VFOV)."""
    return math.degrees(2 * math.atan(ccd_mm / (2 * f_mm)))


def ccd_size_from_fov(fov_degrees, f_mm):
    """Chip size needed for a FOV:  d = 2 f tan(FOV/2)."""
    return 2 * f_mm * math.tan(math.radians(fov_degrees / 2))


def focal_from_fov(fov_degrees, ccd_mm):
    """Focal length from FOV and chip size:  f = d / (2 tan(FOV/2))."""
    return ccd_mm / (2 * math.tan(math.radians(fov_degrees / 2)))


def fov_at_distance(ccd_mm, f_mm, g_mm):
    """Size of the visible scene [mm] at object distance g:  G = g * d / f  (b=f)."""
    return g_mm * ccd_mm / f_mm


# Depth of field (L-2a.6): concept only - the smaller the aperture (larger f-number),
# the larger the depth-of-field; points off the focal plane are imaged as discs
# (circle of confusion) larger than a pixel => blur.


# =============================================================================
# 4. COMPRESSION AND STORAGE                        (L-2b)
# =============================================================================
def run_length_encode(arr, per_row=True):
    """Run-length code. per_row=True -> list (one per row) of [(value,count),...];
    per_row=False -> flatten row-by-row first. 1D arrays also OK."""
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows = arr if per_row else arr.reshape(1, -1)
    out = []
    for row in rows:
        code, cur, cnt = [], row[0], 1
        for v in row[1:]:
            if v == cur:
                cnt += 1
            else:
                code.append((int(cur), cnt))
                cur, cnt = v, 1
        code.append((int(cur), cnt))
        out.append(code)
    return out


def run_length_flat(code):
    """[(v,c),..] -> flat [v1,c1,v2,c2,...] list (for counting numbers stored)."""
    return [x for pair in code for x in pair]


def run_length_decode(code, shape=None):
    """Inverse of run_length_encode for ONE row/stream."""
    out = np.concatenate([np.full(c, v) for v, c in code])
    return out.reshape(shape) if shape else out


# 8-neighbour Freeman codes (image coords): 0=E,1=NE,2=N,3=NW,4=W,5=SW,6=S,7=SE
_FREEMAN = {(0, 1): 0, (-1, 1): 1, (-1, 0): 2, (-1, -1): 3,
            (0, -1): 4, (1, -1): 5, (1, 0): 6, (1, 1): 7}


def chain_code(binary):
    """8-connected Freeman chain code of the outer boundary of the (first) object.
    Start = first object pixel in raster order, traced clockwise (Moore tracing).
    Codes: 0=E 1=NE 2=N 3=NW 4=W 5=SW 6=S 7=SE  (CHECK direction numbering/start
    convention against the lecture slides!).  Returns (start_rc, codes, points)."""
    b = np.pad(np.asarray(binary, bool), 1)
    rr, cc = np.nonzero(b)
    if len(rr) == 0:
        return None, [], []
    start = (rr[0], cc[0])
    # clockwise neighbour order starting at West (image coords: row down)
    nb = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    pts = [start]
    cur = start
    back_dir = 0                      # direction index (in nb) of backtrack pixel (West of start)
    first_move = None
    for _ in range(4 * b.size):
        found = False
        for k in range(8):
            d = (back_dir + 1 + k) % 8          # start scanning just after the backtrack pixel
            nr, nc = cur[0] + nb[d][0], cur[1] + nb[d][1]
            if b[nr, nc]:
                # new backtrack = previous neighbour examined
                prev = (d - 1) % 8
                pr, pc = cur[0] + nb[prev][0], cur[1] + nb[prev][1]
                cur = (nr, nc)
                # direction from the new cur back to the (background) backtrack pixel
                back_dir = nb.index((pr - cur[0], pc - cur[1])) if (pr - cur[0], pc - cur[1]) in nb else (d + 4) % 8
                found = True
                break
        if not found:                    # single pixel
            break
        if first_move is None:
            first_move = cur
        if cur == start:
            break
        pts.append(cur)
    pts_closed = pts + ([start] if len(pts) > 1 else [])
    codes = [_FREEMAN[(q[0] - p[0], q[1] - p[1])] for p, q in zip(pts_closed[:-1], pts_closed[1:])]
    pts_orig = [(r - 1, c - 1) for r, c in pts]
    return (start[0] - 1, start[1] - 1), codes, pts_orig


def chain_code_derivative(codes):
    """Difference chain code (rotation invariant): (c[i+1]-c[i]) mod 8."""
    return [(codes[(i + 1) % len(codes)] - codes[i]) % 8 for i in range(len(codes))]


def image_size_bits(rows, cols, bits_per_pixel=8, channels=1):
    """Uncompressed size in bits."""
    return rows * cols * bits_per_pixel * channels


def compression_ratio(original_size, compressed_size):
    """CR = original / compressed  (same unit!). >1 means smaller file."""
    return original_size / compressed_size


def relative_saving(original_size, compressed_size):
    """1 - compressed/original  (fraction saved)."""
    return 1 - compressed_size / original_size


# Lossless vs lossy (L-2b.4/5): lossless (PNG, TIFF, BMP, GIF) when every pixel value
# matters (measurement, medical, label images, binary masks, line-art);
# lossy (JPEG) only for photos viewed by people where small errors are OK.


# =============================================================================
# 5. CHANGE DETECTION IN VIDEO                      (L-2c, Lx-2b)
# =============================================================================
def transfer_time(width, height, bytes_per_pixel, speed_bytes_per_s):
    """Seconds to transfer ONE frame (1 MB = 1e6 bytes in the exam solution)."""
    return width * height * bytes_per_pixel / speed_bytes_per_s


def max_fps(camera_time=0.0, processing_time=0.0, pipelined=True, integer=True):
    """Max frame rate. pipelined=True (exam answer): 1/max(times).
    pipelined=False: 1/(sum of times) when steps run one after another.
    integer=True rounds DOWN (whole frames)."""
    t = max(camera_time, processing_time) if pipelined else camera_time + processing_time
    fps = 1.0 / t
    return math.floor(fps) if integer else fps


def update_background(bg, new_frame, alpha):
    """B_new = alpha*B_old + (1-alpha)*frame   (alpha close to 1 = slow update)."""
    return alpha * bg + (1 - alpha) * new_frame


def estimate_background(frames, alpha):
    """Fold update_background over gray float frames; first frame = start estimate."""
    bg = frames[0].astype(float)
    for f in frames[1:]:
        bg = update_background(bg, f, alpha)
    return bg


def background_median(frames):
    """Alternative background estimate: pixelwise median over many frames."""
    return np.median(np.stack(frames), axis=0)


def abs_diff(a, b):
    """|a - b| in FLOAT (never subtract uint8 directly - it wraps around!)."""
    return np.abs(img_as_float(a) - img_as_float(b)) if a.dtype == np.uint8 else np.abs(a - b)


def change_mask(diff, T):
    """Binary image: diff > T."""
    return diff > T


def count_changed(mask):
    """Number of foreground pixels."""
    return int(np.sum(mask))


def percent_changed(mask):
    """% foreground pixels."""
    return 100.0 * np.sum(mask) / mask.size


def change_detection_images(img1, img2, T=0.3):
    """Two RGB/gray images -> (diff, mask, n_changed, percent). Gray float then |diff|>T."""
    d = np.abs(to_gray(img1) - to_gray(img2))
    m = d > T
    return d, m, count_changed(m), percent_changed(m)


def background_sequence_experiment(paths, alpha=0.8, n_update=None, T=0.2, new_frame_path=None):
    """Exam pattern: bg = gray(first); update with the following frames;
    then compare new frame to bg.  Returns dict(bg, max_bg, diff, mask, n_changed)."""
    frames = [to_gray(read_image(p)) for p in paths]
    if n_update is not None:
        frames = frames[:n_update + 1]
    bg = estimate_background(frames, alpha)
    out = {"bg": bg, "max_bg": bg.max()}
    if new_frame_path is not None:
        new = to_gray(read_image(new_frame_path))
        d = np.abs(new - bg)
        out.update(diff=d, mask=d > T, n_changed=int(np.sum(d > T)))
    return out


def live_change_detection(alpha=0.95, T=10, A=15000, camera=0, show_count=True):
    """Live webcam change detection (OpenCV). Press q to quit.
    alpha: background update, T: diff threshold (0-255 scale), A: alarm if > A changed pixels."""
    cap = cv2.VideoCapture(camera)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Cannot read from camera")
    bg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t0, n = time.time(), 0
    font = cv2.FONT_HERSHEY_COMPLEX
    while True:
        ok, new = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dif = np.abs(g - bg)
        binary = dif > T
        n_fg = int(np.sum(binary))
        if n_fg > A:
            cv2.putText(new, "ALERT", (10, 50), font, 1, [0, 0, 255], 1)
        n += 1
        cv2.putText(new, f"fps: {int(n / (time.time() - t0))}", (100, 100), font, 1, 255, 1)
        if show_count:
            cv2.putText(new, f"Changed px: {n_fg}", (10, 470), font, 1, [255, 0, 255], 1)
        cv2.imshow("Input", new)
        cv2.imshow("Difference", dif.astype(np.uint8))
        cv2.imshow("Binary", (binary * 255).astype(np.uint8))
        bg = alpha * bg + (1 - alpha) * g
        if cv2.waitKey(1) == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# Typical system answer (L-2c.1/10): "slowly changing background estimate (running average)
# -> difference between frame and background -> threshold -> count/analyse changed pixels
# -> action (alarm, save frame, start recording, count people ...)".


# =============================================================================
# 6. PIXELWISE OPERATIONS                           (L-3a, Lx-3)
# =============================================================================
def linear_gray_transform(im, a, b):
    """g = a*f + b  (float image, result NOT clipped)."""
    return a * img_as_float(im) + b


def histogram_stretch(im, min_desired=0.0, max_desired=1.0):
    """Linear histogram stretch to [min_desired, max_desired] in the FLOAT domain.
    g = (vmax_d - vmin_d)/(vmax - vmin) * (f - vmin) + vmin_d.
    For '10..200' on a 0-255 scale pass 10/255, 200/255 (multiply result by 255 to read)."""
    f = img_as_float(im)
    return (max_desired - min_desired) / (f.max() - f.min()) * (f - f.min()) + min_desired


def stretched_mean_formula(im, min_desired, max_desired):
    """Mean of the stretched image WITHOUT stretching (linear map of the old mean).
    Use the same units as min_desired/max_desired and im (e.g. both 0-255)."""
    return (max_desired - min_desired) / (im.max() - im.min()) * (im.mean() - im.min()) + min_desired


def gamma_map(im, gamma):
    """g = f^gamma on a float image in [0,1]. gamma>1 darker, gamma<1 brighter."""
    return img_as_float(im) ** gamma


def gamma_map_ubyte(im255, gamma):
    """255*(f/255)^gamma, rounded (exam: 'pixels are rounded to integers')."""
    return np.round(255 * (np.asarray(im255, float) / 255) ** gamma)


def log_map(im, c=None):
    """g = c*log(1+f) on float image. Default c scales output to [0,1] for f in [0,1]."""
    f = img_as_float(im)
    c = 1 / np.log(2) if c is None else c
    return c * np.log1p(f)


def exp_map(im, c=None):
    """g = c*(exp(f)-1). Default c maps [0,1] -> [0,1]."""
    f = img_as_float(im)
    c = 1 / (np.e - 1) if c is None else c
    return c * (np.exp(f) - 1)


def threshold_img(im, t, above=True):
    """Boolean mask: im > t (above=True) else im < t. Mind the domain (float vs 0-255)!"""
    return im > t if above else im < t


def otsu(im):
    """Otsu's automatic threshold (same domain as im). Unchanged by linear stretching
    except for the same linear mapping."""
    return filters.threshold_otsu(im)


def otsu_segment(im, bright_is_foreground=True):
    """(threshold, mask). Dark objects on bright bg -> bright_is_foreground=False."""
    t = filters.threshold_otsu(im)
    return t, (im > t if bright_is_foreground else im < t)


def threshold_ubyte(im, t):
    """uint8 0/255 image from im > t."""
    return img_as_ubyte(im > t)


def add_images(a, b, clip=True):
    """Add two images in float (avoids uint8 overflow); optional clip to [0,1]."""
    r = img_as_float(a) + img_as_float(b)
    return np.clip(r, 0, 1) if clip else r


def subtract_images(a, b, clip=False, absolute=False):
    """a - b in float (never subtract uint8 directly)."""
    r = img_as_float(a) - img_as_float(b)
    if absolute:
        r = np.abs(r)
    return np.clip(r, 0, 1) if clip else r


def normalize_mean_std(im, mean=0.0, std=1.0, add=0.0):
    """(f - mean(f))/std(f) * std + mean + add.  Exam: zero mean, unit std, then +50."""
    return (im - np.mean(im)) / np.std(im) * std + mean + add


def video_pixelwise(frame_gray, op="invert"):
    """Tiny pixelwise ops for a video stream: invert / gamma / stretch (float in)."""
    if op == "invert":
        return 1 - frame_gray
    if op == "stretch":
        return histogram_stretch(frame_gray)
    return frame_gray


# Bi-modal histogram (L-3a.10/11): two peaks (object vs background) => a global
# threshold (Otsu) between the peaks works. No clear valley / uneven illumination => global
# threshold fails (use local/adaptive threshold or colour).


# =============================================================================
# 7. COLOUR IMAGES                                  (L-3b)
# =============================================================================
def rgb_to_hsv(im):
    """skimage rgb2hsv. H,S,V all in [0,1]. Returns (H,S,V)."""
    hsv = color.rgb2hsv(img_as_float(im[..., :3]))
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def rgb_to_hsi(im):
    """HSI (course version). I=(R+G+B)/3, S=1-3*min/(R+G+B),
    H=theta if B<=G else 360-theta, theta=arccos(0.5((R-G)+(R-B))/sqrt((R-G)^2+(R-B)(G-B))).
    Returns H [degrees 0-360], S [0-1], I [0-1] arrays."""
    im = img_as_float(im[..., :3])
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    I = (R + G + B) / 3
    S = 1 - np.minimum(np.minimum(R, G), B) / np.maximum(I, 1e-12)
    num = 0.5 * ((R - G) + (R - B))
    den = np.sqrt((R - G) ** 2 + (R - B) * (G - B))
    theta = np.degrees(np.arccos(np.clip(num / np.maximum(den, 1e-12), -1, 1)))
    H = np.where(B <= G, theta, 360 - theta)
    return H, S, I


def rgb_pixel_to_hsi(r, g, b):
    """Single RGB pixel (0-255 or 0-1 ok) -> (H deg, S, I)."""
    scale = 255.0 if max(r, g, b) > 1 else 1.0
    H, S, I = rgb_to_hsi(np.array([[[r, g, b]]], float) / scale)
    return float(H[0, 0]), float(S[0, 0]), float(I[0, 0])


def normalized_rgb(im):
    """Chromaticity: r=R/(R+G+B), g=G/(R+G+B), b=B/(R+G+B). Removes brightness."""
    im = img_as_float(im[..., :3])
    s = np.maximum(im.sum(axis=2, keepdims=True), 1e-12)
    return im / s


def rgb_threshold(im, r=None, g=None, b=None):
    """Mask from ranges, each a (lo, hi) tuple (exclusive) on the image's own scale,
    None = ignore. E.g. rgb_threshold(im, r=(None,100), g=(None,100), b=(100,None))
    means R<100 & G<100 & B>100."""
    im = im[..., :3]
    mask = np.ones(im.shape[:2], bool)
    for ch, rng in enumerate((r, g, b)):
        if rng is None:
            continue
        lo, hi = rng
        if lo is not None:
            mask &= im[..., ch] > lo
        if hi is not None:
            mask &= im[..., ch] < hi
    return mask


def hsv_threshold(im, h=None, s=None, v=None):
    """Mask from (lo,hi) ranges on H,S,V in [0,1] (exclusive, None = open)."""
    H, S, V = rgb_to_hsv(im)
    mask = np.ones(H.shape, bool)
    for ch, rng in zip((H, S, V), (h, s, v)):
        if rng is None:
            continue
        lo, hi = rng
        if lo is not None:
            mask &= ch > lo
        if hi is not None:
            mask &= ch < hi
    return mask


def hsi_threshold(im, h=None, s=None, i=None):
    """Mask from ranges on H (degrees), S, I (0-1)."""
    H, S, I = rgb_to_hsi(im)
    mask = np.ones(H.shape, bool)
    for ch, rng in zip((H, S, I), (h, s, i)):
        if rng is None:
            continue
        lo, hi = rng
        if lo is not None:
            mask &= ch > lo
        if hi is not None:
            mask &= ch < hi
    return mask


def apply_mask_to_rgb(im, mask):
    """Keep only masked pixels of an RGB image (rest black)."""
    out = im.copy()
    out[~mask] = 0
    return out


def show_hsv_channels(im):
    """Show RGB, H, S, V side by side (use to choose thresholds)."""
    H, S, V = rgb_to_hsv(im)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    ax[0].imshow(im[..., :3]); ax[0].set_title("RGB")
    ax[1].imshow(H, cmap="hsv"); ax[1].set_title("Hue")
    ax[2].imshow(S, cmap="gray"); ax[2].set_title("Saturation")
    ax[3].imshow(V, cmap="gray"); ax[3].set_title("Value")
    for a in ax:
        a.axis("off")
    plt.show()


# Colour theory cheat sheet (L-3b.1-3, 6): rods = night/gray, cones (L,M,S ~ R,G,B) = colour;
# additive (RGB, screens) vs subtractive (CMY, printing); Bayer pattern = 50% G, 25% R, 25% B
# on the CCD, missing colours interpolated (demosaicing); HSI/HSV separate colour (H) from
# brightness (I/V) => more robust to light changes; "brightly coloured" = high saturation.


# =============================================================================
# 8. PCA ON IMAGES (Eigen-images / EigenCats / Pizza)       (L-3c, Lx-8)
# =============================================================================
def image_to_vector(im, as_float=True):
    """Flatten an image (gray or RGB, alpha dropped) to a 1D vector."""
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]
    return (img_as_float(im) if as_float else im).ravel()


def vector_to_image(vec, shape):
    """Inverse of image_to_vector."""
    return np.asarray(vec).reshape(shape)


def load_image_matrix(paths, size=None, as_gray=False):
    """Data matrix X: one row per image, one column per pixel value. Optionally
    resize all images to size=(rows, cols). Returns (X, shape_of_one_image)."""
    vecs, shape = [], None
    for p in paths:
        im = read_image(p)
        if as_gray:
            im = to_gray(im)
        if size is not None:
            im = transform.resize(im, size, anti_aliasing=True)
        im = img_as_float(im)
        shape = im.shape
        vecs.append(im.ravel())
    return np.array(vecs), shape


def n_features(rows, cols, channels=1):
    """Number of measurements per image = rows*cols*channels."""
    return rows * cols * channels


def mean_image(X, shape):
    """Average image from data matrix."""
    return X.mean(axis=0).reshape(shape)


def image_pca(X, n_components=5):
    """sklearn PCA on image data matrix. Returns (pca, scores)."""
    pca = PCA(n_components=n_components).fit(X)
    return pca, pca.transform(X)


def ssd_to_all(x, X):
    """Sum of squared differences between vector x and every row of X."""
    return np.sum((X - x) ** 2, axis=1)


def extreme_indices(values, n=1):
    """(indices of n smallest, indices of n largest)."""
    o = np.argsort(values)
    return o[:n], o[::-1][:n]


def most_extreme_in_pc(scores, pc=0):
    """(index with smallest score, index with largest score) along a PC."""
    return int(np.argmin(scores[:, pc])), int(np.argmax(scores[:, pc]))


def project_to_pca(pca, x):
    """Project a single vector into PCA space (NEVER refit!). Returns 1D scores."""
    return pca.transform(np.asarray(x).reshape(1, -1))[0]


def closest_in_pca(scores, query_score, n=1):
    """Indices of the n closest rows of scores to query (Euclidean). Uses argpartition."""
    d = np.linalg.norm(scores - query_score, axis=1)
    if n >= len(d):
        return np.argsort(d), d
    idx = np.argpartition(d, n)[:n]
    return idx[np.argsort(d[idx])], d


def synthesize(mean_vec, pca, weights):
    """mean + sum_k w_k * PC_k  (weights in the same units as the scores)."""
    w = np.asarray(weights)
    return mean_vec + w @ pca.components_[:len(w)]


def pca_weight_std(pca, scores=None):
    """Std of each PC score = sqrt(explained_variance_). Use +-k*std as weights."""
    return np.sqrt(pca.explained_variance_)


def modes_of_variation(mean_vec, pca, pc=0, k_values=(-3, -2, -1, 0, 1, 2, 3)):
    """List of synthesized vectors along PC `pc` at k*std."""
    sd = np.sqrt(pca.explained_variance_[pc])
    out = []
    for k in k_values:
        w = np.zeros(pc + 1)
        w[pc] = k * sd
        out.append(synthesize(mean_vec, pca, w))
    return out


def random_synthetic(mean_vec, pca, rng=None, k=1.0):
    """Random image inside the PCA space: weights ~ N(0, std_k)."""
    rng = np.random.default_rng(rng)
    w = rng.standard_normal(len(pca.explained_variance_)) * np.sqrt(pca.explained_variance_) * k
    return synthesize(mean_vec, pca, w)


def to_displayable(vec, shape):
    """Vector -> clipped uint8 image (float image clip to [0,1] then img_as_ubyte)."""
    return img_as_ubyte(np.clip(np.asarray(vec).reshape(shape), 0, 1))


def pca_scatter(scores, names=None, pcs=(0, 1)):
    """Scatter of two PCs, optionally annotated with names."""
    plt.plot(scores[:, pcs[0]], scores[:, pcs[1]], "o")
    if names is not None:
        for i, n in enumerate(names):
            plt.annotate(n, (scores[i, pcs[0]], scores[i, pcs[1]]))
    plt.xlabel(f"PC{pcs[0] + 1}")
    plt.ylabel(f"PC{pcs[1] + 1}")
    plt.show()


# =============================================================================
# 9. NEIGHBOURHOOD PROCESSING / FILTERING / EDGES / TEMPLATE MATCHING   (L-4a, Lx-4)
# =============================================================================
KERNELS = {
    "mean3": np.ones((3, 3)) / 9,
    "prewitt_h": np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]),   # horizontal edges (d/dy)
    "prewitt_v": np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]),   # vertical edges  (d/dx)
    "sobel_h": np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]),
    "sobel_v": np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]),
    "laplace": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
}
# NOTE: skimage.filters.prewitt_h/v are the kernels above divided by 3 (sobel by 4)!


def correlate_img(im, kernel, mode="reflect", cval=0.0):
    """Correlation (what the course calls filtering) via ndi.correlate.
    mode: 'constant' (cval), 'reflect', 'nearest', 'wrap'. Use float image."""
    return ndi.correlate(im.astype(float), kernel, mode=mode, cval=cval)


def convolve_img(im, kernel, mode="reflect", cval=0.0):
    """True convolution (kernel flipped). For symmetric kernels same as correlation."""
    return ndi.convolve(im.astype(float), kernel, mode=mode, cval=cval)


def mean_filter(im, size=3, mode="reflect"):
    """Mean (average) filter size x size."""
    return correlate_img(im, np.ones((size, size)) / size ** 2, mode=mode)


def median_filter_img(im, size=3, mode="reflect"):
    """Median filter size x size (scipy). Best against salt&pepper / outliers."""
    return ndi.median_filter(im, size=size, mode=mode)


def median_filter_skimage(im, size=3):
    """skimage.filters.median with a square footprint (border mode 'nearest')."""
    return filters.median(im, footprint=np.ones((size, size)))


def gaussian_filter_img(im, sigma=1.0):
    """Gaussian smoothing (skimage). Best against Gaussian noise; blurs edges."""
    return filters.gaussian(im, sigma=sigma)


def rank_filter_img(im, size=3, kind="median", mode="reflect"):
    """Rank filters: 'min', 'max', 'median', 'difference' (max-min = simple edge/contrast)."""
    if kind == "min":
        return ndi.minimum_filter(im, size=size, mode=mode)
    if kind == "max":
        return ndi.maximum_filter(im, size=size, mode=mode)
    if kind == "median":
        return ndi.median_filter(im, size=size, mode=mode)
    if kind == "difference":
        return ndi.maximum_filter(im, size=size, mode=mode) - ndi.minimum_filter(im, size=size, mode=mode)
    raise ValueError("kind: min/max/median/difference")


def choose_denoise_filter(noise):
    """Rule of thumb text."""
    return {"gaussian": "mean/gaussian filter (averages out random noise, blurs edges)",
            "salt_pepper": "median filter (ignores outliers, keeps edges)",
            "outlier": "median filter"}.get(noise, "?")


def ncc_vectors(a, b):
    """Normalised cross correlation of two equally sized arrays/vectors:
    cos of angle between mean-centered vectors. 1 = identical (up to gain/offset)."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def ncc_angle_deg(a, b):
    """Angle [deg] between mean-centered vectors = arccos(NCC)."""
    return math.degrees(math.acos(np.clip(ncc_vectors(a, b), -1, 1)))


def template_match(im, template, pad_input=False):
    """Normalised cross-correlation map (skimage.feature.match_template) and
    (row, col) of best match (top-left corner of template placement)."""
    res = feature.match_template(im, template, pad_input=pad_input)
    r, c = np.unravel_index(np.argmax(res), res.shape)
    return res, (r, c)


def template_match_ssd(im, template):
    """Naive SSD template matching map (small values = match) and argmin position."""
    th, tw = template.shape
    H, W = im.shape
    out = np.zeros((H - th + 1, W - tw + 1))
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            out[r, c] = np.sum((im[r:r + th, c:c + tw] - template) ** 2)
    return out, np.unravel_index(np.argmin(out), out.shape)


def prewitt_edges(im):
    """(horizontal-edge image, vertical-edge image, magnitude) - skimage Prewitt.
    prewitt_h responds to HORIZONTAL edges (vertical intensity change); results can be negative."""
    h = filters.prewitt_h(im)
    v = filters.prewitt_v(im)
    return h, v, np.sqrt(h ** 2 + v ** 2)


def sobel_edges(im):
    """(sobel_h, sobel_v, magnitude)."""
    h = filters.sobel_h(im)
    v = filters.sobel_v(im)
    return h, v, np.sqrt(h ** 2 + v ** 2)


def gradient_mag_dir(gx, gy):
    """Gradient magnitude and direction (radians) from the two partial derivatives."""
    return np.sqrt(gx ** 2 + gy ** 2), np.arctan2(gy, gx)


def finite_difference_gradient(im):
    """Central differences: gx = (f[x+1]-f[x-1])/2, gy likewise; returns gx, gy, mag, angle."""
    gy, gx = np.gradient(im.astype(float))
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2), np.arctan2(gy, gx)


def edge_binary(im, thr=None):
    """Edge magnitude (Prewitt) -> binary. thr=None uses Otsu on magnitude."""
    mag = prewitt_edges(im)[2]
    t = filters.threshold_otsu(mag) if thr is None else thr
    return mag > t


def apply_filter_to_frames(frames, func):
    """Apply a function to each frame of a list (video-stream filter exercise)."""
    return [func(f) for f in frames]


# =============================================================================
# 10. MORPHOLOGY                                    (L-4b, Lx-4b)
# =============================================================================
def se_disk(radius):
    """Disk structuring element (footprint); size = 2r+1. disk(1) = plus shape."""
    return disk(radius)


def se_square(n):
    """n x n square structuring element."""
    return np.ones((n, n), bool)


def erode(mask, se=None, border_value=1, radius=None):
    """Binary erosion. se or radius (disk). border_value = value assumed OUTSIDE image
    (exam wording: 'pixels beyond the border are assigned 1 for erosion')."""
    se = disk(radius) if radius is not None else se
    return ndi.binary_erosion(mask, structure=se, border_value=border_value)


def dilate(mask, se=None, border_value=0, radius=None):
    """Binary dilation (border_value default 0)."""
    se = disk(radius) if radius is not None else se
    return ndi.binary_dilation(mask, structure=se, border_value=border_value)


def opening(mask, se=None, radius=None, erosion_border=1, dilation_border=0):
    """Opening = erosion THEN dilation (removes small objects, keeps size)."""
    se = disk(radius) if radius is not None else se
    return dilate(erode(mask, se, erosion_border), se, dilation_border)


def closing(mask, se=None, radius=None, dilation_border=0, erosion_border=1):
    """Closing = dilation THEN erosion (fills small holes / gaps)."""
    se = disk(radius) if radius is not None else se
    return erode(dilate(mask, se, dilation_border), se, erosion_border)


def outline(mask, radius=1):
    """Outline = mask minus its erosion."""
    return mask & ~erode(mask, radius=radius)


def fill_holes(mask):
    """Fill all holes in objects (scipy binary_fill_holes)."""
    return ndi.binary_fill_holes(mask)


def remove_small_objects(mask, min_size):
    """Remove connected components smaller than min_size pixels."""
    return morphology.remove_small_objects(mask.astype(bool), max_size=min_size - 1) \
        if "max_size" in morphology.remove_small_objects.__code__.co_varnames \
        else morphology.remove_small_objects(mask.astype(bool), min_size=min_size)


def remove_border_objects(mask):
    """Remove objects touching the image border (segmentation.clear_border)."""
    return segmentation.clear_border(mask)


def morph_pipeline(mask, steps):
    """Run a list of ('open'|'close'|'erode'|'dilate'|'fill', radius) steps in order."""
    out = mask.astype(bool)
    for name, r in steps:
        if name == "open":
            out = opening(out, radius=r)
        elif name == "close":
            out = closing(out, radius=r)
        elif name == "erode":
            out = erode(out, radius=r)
        elif name == "dilate":
            out = dilate(out, radius=r)
        elif name == "fill":
            out = fill_holes(out)
    return out


# Which operation? remove small specks / thin lines -> opening; fill small holes or
# gaps -> closing; separate touching objects -> erosion/opening; SE should be larger
# than the unwanted structure but smaller than what you want to keep.


# =============================================================================
# 11. BLOB ANALYSIS & FEATURE BASED CLASSIFICATION  (L-5, Lx-5)
# =============================================================================
def label_blobs(binary, connectivity=8):
    """Connected components. connectivity=4 or 8. Returns (label_img, n_blobs)."""
    conn = 1 if connectivity == 4 else 2
    lab = measure.label(binary, connectivity=conn)
    return lab, int(lab.max())


def show_labels(label_img, original=None, title="BLOBs"):
    """label2rgb visualisation."""
    show_many([original if original is not None else label_img > 0, label2rgb(label_img, bg_label=0)],
              ["Original", title])


def blob_features(label_img, intensity_image=None):
    """List of dicts, one per BLOB: label, area, perimeter, centroid (row,col),
    bbox (r0,c0,r1,c1), bbox_ratio (height/width), bbox_area_ratio (area/bbox area),
    circularity = 4*pi*A/P^2 (1 for a circle), compactness = P^2/(4*pi*A) (1 for circle,
    larger = less compact; CHECK the lecture's definition), eccentricity, major/minor axis,
    solidity, euler_number."""
    feats = []
    for p in measure.regionprops(label_img, intensity_image=intensity_image):
        r0, c0, r1, c1 = p.bbox
        h, w = r1 - r0, c1 - c0
        per = p.perimeter
        circ = 4 * math.pi * p.area / per ** 2 if per > 0 else 0.0
        feats.append({
            "label": p.label, "area": float(p.area), "perimeter": float(per),
            "centroid": p.centroid, "bbox": p.bbox,
            "bbox_ratio": h / w, "bbox_area_ratio": p.area / (h * w),
            "circularity": circ, "compactness": (1 / circ if circ > 0 else np.inf),
            "eccentricity": p.eccentricity, "major_axis": (p.axis_major_length if hasattr(p, "axis_major_length") else p.major_axis_length),
            "minor_axis": (p.axis_minor_length if hasattr(p, "axis_minor_length") else p.minor_axis_length), "solidity": p.solidity,
            "euler_number": p.euler_number,
        })
    return feats


def blob_table(label_img):
    """pandas DataFrame of blob_features (if pandas is installed)."""
    return pd.DataFrame(blob_features(label_img)).set_index("label")


def filter_blobs(label_img, **ranges):
    """Keep BLOBs whose features lie in the given (lo, hi) ranges (None = open).
    e.g. filter_blobs(lab, area=(2000, 5000), circularity=(0.8, None)).
    Returns a binary mask of the kept blobs."""
    keep = np.zeros(label_img.shape, bool)
    for f in blob_features(label_img):
        ok = True
        for k, (lo, hi) in ranges.items():
            v = f[k]
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                ok = False
                break
        if ok:
            keep |= label_img == f["label"]
    return keep


def count_blobs_where(label_img, **ranges):
    """Number of blobs satisfying ranges (see filter_blobs)."""
    _, n = label_blobs(filter_blobs(label_img, **ranges))
    return n


def blob_with_max(label_img, feature="area"):
    """Feature dict of the blob with the largest value of `feature`."""
    fs = blob_features(label_img)
    return max(fs, key=lambda f: f[feature])


def blob_pipeline(im, dark_objects=True, thresh=None, remove_border=True, clean=None, connectivity=8):
    """Classic pipeline: gray -> Otsu (or thresh) -> binary -> clear_border -> optional
    morphology (list for morph_pipeline) -> label. Returns dict(gray, thresh, binary, label_img, n)."""
    g = to_gray(im)
    t = filters.threshold_otsu(g) if thresh is None else thresh
    b = g < t if dark_objects else g > t
    if remove_border:
        b = segmentation.clear_border(b)
    if clean:
        b = morph_pipeline(b, clean)
    lab, n = label_blobs(b, connectivity)
    return {"gray": g, "thresh": t, "binary": b, "label_img": lab, "n": n}


def feature_ranges(feats, keys=("area", "perimeter"), margin=0.0):
    """Min/max range per feature from annotated training blobs (list of feature dicts).
    margin=0.1 widens each range by 10%."""
    out = {}
    for k in keys:
        v = np.array([f[k] for f in feats], float)
        lo, hi = v.min(), v.max()
        span = hi - lo
        out[k] = (lo - margin * span, hi + margin * span)
    return out


def in_ranges(feat, ranges):
    """True if feature dict is inside all (lo,hi) ranges."""
    return all(lo <= feat[k] <= hi for k, (lo, hi) in ranges.items())


def feature_distance(f1, f2, keys=("area", "perimeter"), scale=None):
    """Euclidean distance in feature space (optionally divide features by `scale` dict)."""
    d = 0.0
    for k in keys:
        s = 1.0 if scale is None else scale[k]
        d += ((f1[k] - f2[k]) / s) ** 2
    return math.sqrt(d)


def nearest_class_by_features(feat, class_means, keys=("area", "perimeter"), scale=None):
    """Assign to the class whose mean feature vector is nearest. class_means: {name: dict}."""
    return min(class_means, key=lambda c: feature_distance(feat, class_means[c], keys, scale))


def confusion_counts(y_true, y_pred, positive=1):
    """(TP, FP, FN, TN) from two label arrays."""
    y_true = np.asarray(y_true) == positive
    y_pred = np.asarray(y_pred) == positive
    return (int(np.sum(y_true & y_pred)), int(np.sum(~y_true & y_pred)),
            int(np.sum(y_true & ~y_pred)), int(np.sum(~y_true & ~y_pred)))


def rates(TP, FP, FN, TN):
    """sensitivity (recall, TPR) = TP/(TP+FN); specificity (TNR) = TN/(TN+FP);
    accuracy = (TP+TN)/all; precision (PPV) = TP/(TP+FP); NPV; F1; FPR."""
    P, N = TP + FN, TN + FP
    sens = TP / P if P else float("nan")
    spec = TN / N if N else float("nan")
    prec = TP / (TP + FP) if (TP + FP) else float("nan")
    return {"sensitivity": sens, "specificity": spec,
            "accuracy": (TP + TN) / (P + N), "precision": prec,
            "npv": TN / (TN + FN) if (TN + FN) else float("nan"),
            "f1": 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan"),
            "fpr": 1 - spec}


def confusion_matrix_array(TP, FP, FN, TN):
    """[[TN, FP],[FN, TP]] (rows = true 0/1, cols = predicted 0/1)."""
    return np.array([[TN, FP], [FN, TP]])


# Sensitivity vs specificity (L-5.9): cancer screening -> high SENSITIVITY (don't miss
# sick patients, FN costly); confirmatory test / expensive or invasive follow-up ->
# high SPECIFICITY (avoid false alarms, FP costly).


def dice_score(a, b):
    """DICE = 2|A&B| / (|A|+|B|) for two boolean masks.  (= 1 - scipy distance.dice)"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return 2.0 * np.sum(a & b) / (np.sum(a) + np.sum(b))


def jaccard_score(a, b):
    """IoU = |A&B| / |A|B|."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return np.sum(a & b) / np.sum(a | b)


def overlay_masks(ref, seg):
    """RGB overlay: reference red, segmentation green, overlap yellow."""
    return np.dstack([ref, seg, np.zeros_like(seg)]).astype(float)


def train_val_test_split(n, frac=(0.6, 0.2, 0.2), seed=0):
    """Random index split (training: fit parameters, validation: tune/choose algorithm,
    test: final unbiased evaluation ONCE)."""
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


# =============================================================================
# 12. PIXEL CLASSIFICATION, BAYES, LDA              (L-6, Lx-6, Lx-6b)
# =============================================================================
def class_stats(*samples, ddof=0):
    """(mean, std) per class sample. np.std ddof=0 by default (exam used np.std);
    check which one the exam expects (ddof=1 = sample std)."""
    return [(float(np.mean(s)), float(np.std(s, ddof=ddof))) for s in samples]


def min_distance_thresholds(*samples):
    """Minimum distance classifier: sorted class means and the midpoints between
    neighbouring means = decision thresholds."""
    means = sorted(float(np.mean(s)) for s in samples)
    return means, [(a + b) / 2 for a, b in zip(means[:-1], means[1:])]


def class_range_mean_std(values, k=3, ddof=0):
    """mean +- k*std range of a class (e.g. blood HU range)."""
    mu, sd = float(np.mean(values)), float(np.std(values, ddof=ddof))
    return mu - k * sd, mu + k * sd


def gaussian_pdf(x, mu, sd):
    """norm.pdf(x, mu, sd)."""
    return norm.pdf(x, mu, sd)


def parametric_classify(x, params, priors=None):
    """Index of class with the highest prior * pdf. params = [(mu, sd), ...]."""
    priors = priors or [1.0] * len(params)
    probs = np.array([p * norm.pdf(x, m, s) for p, (m, s) in zip(priors, params)])
    return int(np.argmax(probs, axis=0)) if np.ndim(x) == 0 else np.argmax(probs, axis=0)


def gaussian_crossings(mu1, sd1, mu2, sd2, p1=1.0, p2=1.0):
    """Analytic x where p1*N(x;mu1,sd1) = p2*N(x;mu2,sd2) (0, 1 or 2 solutions)."""
    a = 1 / (2 * sd1 ** 2) - 1 / (2 * sd2 ** 2)
    b = mu2 / sd2 ** 2 - mu1 / sd1 ** 2
    c = (mu1 ** 2 / (2 * sd1 ** 2) - mu2 ** 2 / (2 * sd2 ** 2)
         - np.log((p1 / sd1) / (p2 / sd2)))
    if abs(a) < 1e-12:
        return [-c / b]
    disc = b ** 2 - 4 * a * c
    if disc < 0:
        return []
    r = [(-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)]
    return sorted(float(x) for x in r)


def gaussian_crossing_numeric(mu1, sd1, mu2, sd2, lo=None, hi=None, n=100001):
    """Numeric crossing between the two means (sampling norm.pdf)."""
    lo = min(mu1, mu2) if lo is None else lo
    hi = max(mu1, mu2) if hi is None else hi
    x = np.linspace(lo, hi, n)
    return float(x[np.argmin(np.abs(norm.pdf(x, mu1, sd1) - norm.pdf(x, mu2, sd2)))])


def plot_class_gaussians(samples, names=None, bins=50):
    """Histograms + fitted Gaussians of each class (check class overlap)."""
    for i, s in enumerate(samples):
        mu, sd = np.mean(s), np.std(s)
        plt.hist(s, bins=bins, density=True, alpha=0.4, label=(names[i] if names else f"class {i}"))
        x = np.linspace(min(np.min(s) for s in samples), max(np.max(s) for s in samples), 500)
        plt.plot(x, norm.pdf(x, mu, sd))
    plt.legend()
    plt.show()


def min_distance_classify_image(im, means):
    """Label image: index of nearest class mean (labels 0..K-1 in order of `means`)."""
    means = np.asarray(means, float)
    return np.argmin(np.abs(im[..., None].astype(float) - means), axis=-1)


def parametric_classify_image(im, params, priors=None):
    """Label image from Gaussian class models [(mu, sd), ...]."""
    priors = priors or [1.0] * len(params)
    probs = np.stack([p * norm.pdf(im, m, s) for p, (m, s) in zip(priors, params)], axis=-1)
    return np.argmax(probs, axis=-1)


def posterior(likelihoods, priors):
    """Bayes: P(C|x) = p(x|C)P(C)/sum. likelihoods, priors: arrays over classes."""
    num = np.asarray(likelihoods) * np.asarray(priors)
    return num / num.sum(axis=-1, keepdims=True)


# ---- Linear Discriminant Analysis (shared covariance) ----------------------
def lda_two_class(mu1, mu2, Sigma, prior1=0.5, prior2=0.5):
    """Hyperplane for 2 classes: y_C2(x) = w^T x - b ; >0 -> class 2.
    w = Sigma^-1 (mu2-mu1);  b = 0.5 (mu1+mu2)^T w  - ln(prior2/prior1)."""
    mu1, mu2 = np.asarray(mu1, float), np.asarray(mu2, float)
    Si = np.linalg.inv(np.asarray(Sigma, float))
    w = Si @ (mu2 - mu1)
    b = 0.5 * (mu1 + mu2) @ w - np.log(prior2 / prior1)
    return w, float(b)


def lda_y(x, w, b):
    """y(x) = w^T x - b  (sign decides the class; also works on (N,D) arrays)."""
    return np.asarray(x) @ w - b


def lda_class_scores(x, mus, Sigma, priors=None):
    """Linear discriminant per class:  y_k = x^T S^-1 mu_k - 0.5 mu_k^T S^-1 mu_k + ln pi_k.
    Argmax = class. Returns array of scores."""
    Si = np.linalg.inv(np.asarray(Sigma, float))
    priors = priors or [1.0 / len(mus)] * len(mus)
    return np.array([np.asarray(x) @ Si @ mu - 0.5 * mu @ Si @ mu + np.log(p)
                     for mu, p in zip(np.asarray(mus, float), priors)])


def lda_fit(X, y):
    """Fit LDA on data X (N,D) and labels y: class means, POOLED covariance, priors."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes = np.unique(y)
    mus = np.array([X[y == c].mean(axis=0) for c in classes])
    S = sum(((X[y == c] - mus[i]).T @ (X[y == c] - mus[i])) for i, c in enumerate(classes)) / (len(X) - len(classes))
    priors = [np.mean(y == c) for c in classes]
    return {"classes": classes, "means": mus, "Sigma": S, "priors": priors}


def lda_predict(model, X):
    """Predict labels with a model from lda_fit."""
    Si = np.linalg.inv(model["Sigma"])
    scores = np.stack([X @ Si @ mu - 0.5 * mu @ Si @ mu + np.log(p)
                       for mu, p in zip(model["means"], model["priors"])], axis=-1)
    return model["classes"][np.argmax(scores, axis=-1)]


def lda_segment_image(img_stack, w, b):
    """Segment a multispectral image (rows, cols, D) with a 2-class LDA hyperplane."""
    return (img_stack @ w - b) > 0


def lda_sklearn(X, y):
    """sklearn LDA (fit). model.predict(X), model.coef_, model.intercept_."""
    return LinearDiscriminantAnalysis().fit(X, y)


def histogram_2d(a, b, bins=100, plot=True):
    """2D histogram of two modalities (same pixels). Clusters = tissue classes."""
    h, xe, ye = np.histogram2d(a.ravel(), b.ravel(), bins=bins)
    if plot:
        plt.imshow(np.log1p(h.T), origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="auto")
        plt.xlabel("modality 1")
        plt.ylabel("modality 2")
        plt.show()
    return h, xe, ye


def values_in_mask(im, mask):
    """Pixel values under a binary ROI mask."""
    return im[mask > 0]


def dicom_roi_stats(dcm_path, roi_path):
    """(values, mean, std) of CT pixels inside an ROI image file."""
    im, _ = read_dicom(dcm_path)
    vals = im[io.imread(roi_path) > 0]
    return vals, float(vals.mean()), float(vals.std())


def segment_by_range(im, lo, hi, closing_r=3, opening_r=5, area_range=None):
    """Typical organ segmentation: lo<im<hi -> closing -> opening -> label -> area filter.
    Returns (mask, n_blobs_before_filter)."""
    m = (im > lo) & (im < hi)
    if closing_r:
        m = closing(m, radius=closing_r)
    if opening_r:
        m = opening(m, radius=opening_r)
    lab, n = label_blobs(m)
    if area_range is not None:
        m = filter_blobs(lab, area=area_range)
    return m, n


# Linear vs non-linear boundary (L-6.10, Lx-6b.9): LDA draws a straight line/hyperplane;
# fine if the classes are roughly Gaussian with the same covariance, poor for curved /
# multi-modal class shapes. Minimum distance ignores variance; parametric uses it.


# =============================================================================
# 13. GEOMETRIC TRANSFORMATIONS                      (L-7a, Lx-7)
# =============================================================================
def T_translation(tx, ty):
    """3x3 homogeneous translation (x,y) = (col,row)."""
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def T_rotation(angle_deg):
    """3x3 rotation about the origin. angle in DEGREES, counter-clockwise in a
    y-UP system (image y-down: appears clockwise)."""
    a = math.radians(angle_deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def T_scaling(sx, sy=None):
    """3x3 scaling."""
    sy = sx if sy is None else sy
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])


def T_shear(shx=0.0, shy=0.0):
    """3x3 shear: x' = x + shx*y ; y' = y + shy*x."""
    return np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1.0]])


def compose(*mats):
    """compose(A, B, C) = A @ B @ C  -> C is applied FIRST (rightmost first)."""
    out = np.eye(mats[0].shape[0])
    for m in mats:
        out = out @ m
    return out


def rotation_about(angle_deg, center):
    """Rotate about a point: T(c) R T(-c)."""
    cx, cy = center
    return compose(T_translation(cx, cy), T_rotation(angle_deg), T_translation(-cx, -cy))


def apply_to_points(pts, M):
    """Apply 3x3 matrix to (N,2) points (x,y). Returns (N,2)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (M @ h.T).T[:, :2]


def euclidean_tf(rotation_deg=0.0, translation=(0, 0)):
    """skimage EuclideanTransform (rotation in DEGREES here, converted)."""
    return transform.EuclideanTransform(rotation=math.radians(rotation_deg), translation=translation)


def similarity_tf(scale=1.0, rotation_deg=0.0, translation=(0, 0)):
    """skimage SimilarityTransform (rotation in DEGREES here)."""
    return transform.SimilarityTransform(scale=scale, rotation=math.radians(rotation_deg), translation=translation)


def matrix_transform_pts(pts, M):
    """skimage.transform.matrix_transform wrapper (same as apply_to_points)."""
    return transform.matrix_transform(np.asarray(pts, float), M)


def warp_image(im, tform, output_shape=None, order=1):
    """Transform an image FORWARD with tform (skimage.warp needs the inverse map,
    this wrapper passes tform.inverse). Backward mapping + (bi)linear interpolation."""
    return transform.warp(im, tform.inverse, output_shape=output_shape, order=order)


def bilinear_interpolate(im, r, c):
    """Bilinear interpolation of gray image at float position (row r, col c).
    f = (1-dr)(1-dc) f00 + (1-dr)dc f01 + dr(1-dc) f10 + dr dc f11"""
    r0, c0 = int(math.floor(r)), int(math.floor(c))
    r1, c1 = min(r0 + 1, im.shape[0] - 1), min(c0 + 1, im.shape[1] - 1)
    dr, dc = r - r0, c - c0
    return ((1 - dr) * (1 - dc) * im[r0, c0] + (1 - dr) * dc * im[r0, c1]
            + dr * (1 - dc) * im[r1, c0] + dr * dc * im[r1, c1])


def backward_map_image(im, M, out_shape=None, fill=0.0):
    """Manual BACKWARD mapping with bilinear interpolation. M = 3x3 FORWARD matrix
    acting on (x=col, y=row). For every output pixel: p_in = M^-1 p_out, then interpolate."""
    out_shape = out_shape or im.shape
    Minv = np.linalg.inv(M)
    out = np.full(out_shape, fill, dtype=float)
    for r in range(out_shape[0]):
        for c in range(out_shape[1]):
            x, y, _ = Minv @ np.array([c, r, 1.0])
            if 0 <= y <= im.shape[0] - 1 and 0 <= x <= im.shape[1] - 1:
                out[r, c] = bilinear_interpolate(im, y, x)
    return out


def rotate_image(im, angle_deg, center=None, resize=False, mode="constant", cval=0):
    """skimage.transform.rotate (angle DEG counter-clockwise, center=(x=col,y=row))."""
    return transform.rotate(im, angle_deg, center=center, resize=resize, mode=mode, cval=cval)


def swirl_image(im, center=None, strength=10, radius=100):
    """skimage swirl."""
    return transform.swirl(im, center=center, strength=strength, radius=radius)


def blend_images(a, b, alpha=0.5):
    """alpha*a + (1-alpha)*b (float)."""
    return alpha * img_as_float(a) + (1 - alpha) * img_as_float(b)


def transformed_corners(shape_rc, M):
    """Where the 4 image corners (x,y) end up; returns (corners, min_xy, max_xy)."""
    h, w = shape_rc[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    ct = apply_to_points(corners, M)
    return ct, ct.min(axis=0), ct.max(axis=0)


def centering_offset(ref_shape_rc, corners_t):
    """Extra translation (x,y) that centres the transformed image's bounding box in a
    canvas of ref_shape (rows, cols)."""
    c_min, c_max = corners_t.min(axis=0), corners_t.max(axis=0)
    ref_h, ref_w = ref_shape_rc[:2]
    return np.array([(ref_w - (c_max[0] - c_min[0])) / 2 - c_min[0],
                     (ref_h - (c_max[1] - c_min[1])) / 2 - c_min[1]])


# =============================================================================
# 14. IMAGE (LANDMARK) REGISTRATION                  (L-7b, Lx-7)
# =============================================================================
def load_points(path):
    """Load a .mat landmark file -> (N,2) float array (x,y)."""
    mat = loadmat(path)
    key = [k for k in mat if not k.startswith("__")][0]
    return np.asarray(mat[key], float)


def objective_F(src, dst):
    """Landmark objective  F = sum_i ||src_i - dst_i||^2  (sum of squared distances)."""
    return float(np.sum((np.asarray(src, float) - np.asarray(dst, float)) ** 2))


def landmark_distance(src, dst, i=0):
    """Euclidean distance between landmark i in src and dst."""
    return float(np.linalg.norm(np.asarray(src, float)[i] - np.asarray(dst, float)[i]))


def optimal_translation(src, dst):
    """Translation minimizing F: t = mean(dst) - mean(src). Returns (t, F_after)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    t = dst.mean(axis=0) - src.mean(axis=0)
    return t, objective_F(src + t, dst)


def delta_F_translation(src, dst, t):
    """Change in F when translating src by t: 2 t.sum(src-dst) + N |t|^2."""
    src, dst, t = np.asarray(src, float), np.asarray(dst, float), np.asarray(t, float)
    return float(2 * t @ np.sum(src - dst, axis=0) + len(src) * t @ t)


def optimal_rigid(src, dst):
    """Optimal rotation + translation (Kabsch/SVD, no scaling): dst ~ R src + t.
    Returns (3x3 matrix, F_after)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cd - R @ cs
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = R, t
    return M, objective_F(apply_to_points(src, M), dst)


def estimate_transform(src, dst, kind="similarity"):
    """Least-squares landmark transform src -> dst. kind: 'euclidean' (rigid),
    'similarity' (+scale), 'affine'. Works with old (.estimate) and new (.from_estimate)
    scikit-image. Returns the transform object (.params = 3x3, .inverse)."""
    cls = {"euclidean": transform.EuclideanTransform,
           "similarity": transform.SimilarityTransform,
           "affine": transform.AffineTransform}[kind]
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if hasattr(cls, "from_estimate"):
        return cls.from_estimate(src, dst)
    t = cls()
    t.estimate(src, dst)
    return t


def register_landmarks_and_warp(moving_img, src, dst, kind="similarity", output_shape=None):
    """Estimate transform from moving landmarks (src) to fixed landmarks (dst), warp the
    moving image into the fixed frame. Returns (tform, warped, F_before, F_after)."""
    t = estimate_transform(src, dst, kind)
    warped = warp_image(moving_img, t, output_shape=output_shape or moving_img.shape[:2])
    return t, warped, objective_F(src, dst), objective_F(apply_to_points(src, t.params), dst)


def plot_landmarks(src, dst, labels=("Reference", "Template"), invert_y=True):
    """Plot two landmark sets (image coords => y axis inverted)."""
    fig, ax = plt.subplots()
    ax.plot(np.asarray(src)[:, 0], np.asarray(src)[:, 1], "-or", label=labels[0])
    ax.plot(np.asarray(dst)[:, 0], np.asarray(dst)[:, 1], "-og", label=labels[1])
    if invert_y:
        ax.invert_yaxis()
    ax.legend()
    plt.show()


def place_landmarks(im, n):
    """Click n landmarks with the mouse (needs interactive backend, e.g. %matplotlib qt)."""
    plt.imshow(im)
    return np.array(plt.ginput(n))


# Landmark types (L-7b.2): anatomical (clearly defined biological points), mathematical
# (e.g. max curvature), pseudo-landmarks (between others / outline points), semi-landmarks.
# General registration pipeline (L-7b.8/L-10.2): fixed + moving -> transform model ->
# similarity metric -> optimizer -> interpolate/resample -> evaluate.


# =============================================================================
# 15. HOUGH TRANSFORM AND PATH TRACING (DYNAMIC PROGRAMMING)   (L-8)
# =============================================================================
def hough_rho(points, theta_deg):
    """rho = x cos(theta) + y sin(theta) for every point (x,y) at the given theta(s)."""
    pts = np.atleast_2d(np.asarray(points, float))
    th = np.radians(np.atleast_1d(theta_deg))
    return pts[:, 0:1] * np.cos(th)[None, :] + pts[:, 1:2] * np.sin(th)[None, :]


def points_on_hough_crossing(points, rho, theta_deg, n=2):
    """Which data points have curves through (rho, theta)? n closest."""
    r = hough_rho(points, theta_deg)[:, 0]
    idx = np.argsort(np.abs(r - rho))[:n]
    return idx, r


def plot_hough_curves(points, rho=None, theta_deg=None):
    """Sinograms of points in Hough space; optionally mark a (theta,rho) crossing."""
    th = np.arange(0, 181)
    r = hough_rho(points, th)
    for p, row in zip(np.asarray(points), r):
        plt.plot(th, row, label=f"({p[0]:g},{p[1]:g})")
    if rho is not None:
        plt.plot(theta_deg, rho, "ko")
    plt.xlabel("theta [deg]")
    plt.ylabel("rho")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.show()


def line_to_hough(a, b):
    """Slope-intercept y=a x+b  ->  normal form (rho, theta_deg) with
    x cos(theta) + y sin(theta) = rho, theta in (0,180)."""
    n = math.sqrt(1 + a * a)
    sin_t, cos_t = 1 / n, -a / n
    return b * sin_t, math.degrees(math.atan2(sin_t, cos_t))


def hough_to_line(rho, theta_deg):
    """Normal form -> slope-intercept (a, b): y = -cot(theta) x + rho/sin(theta)."""
    t = math.radians(theta_deg)
    return -math.cos(t) / math.sin(t), rho / math.sin(t)


def general_to_normal(A, B, C):
    """General form A x + B y + C = 0 -> (rho, theta_deg) with rho >= 0."""
    n = math.hypot(A, B)
    A, B, C = A / n, B / n, C / n
    rho = -C
    if rho < 0:
        A, B, rho = -A, -B, -rho
    return rho, math.degrees(math.atan2(B, A))


def hough_lines(edge_binary_img, n_theta=360, n_peaks=5):
    """skimage Hough line transform. Returns (accumulator, thetas, rhos, peaks[(acc, theta, rho)])."""
    thetas = np.linspace(-np.pi / 2, np.pi / 2, n_theta, endpoint=False)
    acc, th, rh = transform.hough_line(edge_binary_img, theta=thetas)
    a, t, r = transform.hough_line_peaks(acc, th, rh, num_peaks=n_peaks)
    return acc, th, rh, list(zip(a, np.degrees(t), r))


def accumulator_image(cost, parents=3):
    """DP accumulator, top -> bottom. A[0]=cost[0]; A[r,c]=cost[r,c]+min(A[r-1, c-1..c+1])
    (parents=3: up-left, up, up-right; parents=1: only straight up). Returns A (float)."""
    cost = np.asarray(cost, float)
    R, C = cost.shape
    A = np.zeros_like(cost)
    A[0] = cost[0]
    k = 1 if parents == 3 else 0
    for r in range(1, R):
        for c in range(C):
            lo, hi = max(c - k, 0), min(c + k + 1, C)
            A[r, c] = cost[r, c] + A[r - 1, lo:hi].min()
    return A


def backtrace_image(cost, parents=3):
    """For each pixel: column offset (-1,0,+1) of the best parent in the row above
    (the 'backtracing image'; first row = 0)."""
    A = accumulator_image(cost, parents)
    R, C = A.shape
    k = 1 if parents == 3 else 0
    B = np.zeros(A.shape, int)
    for r in range(1, R):
        for c in range(C):
            lo, hi = max(c - k, 0), min(c + k + 1, C)
            B[r, c] = (lo + int(np.argmin(A[r - 1, lo:hi]))) - c
    return A, B


def trace_path(cost, parents=3):
    """Optimal top->bottom path. Returns (columns per row list, total cost)."""
    A, B = backtrace_image(cost, parents)
    R = A.shape[0]
    c = int(np.argmin(A[-1]))
    path = [c]
    for r in range(R - 1, 0, -1):
        c = c + B[r, c]
        path.append(int(c))
    return path[::-1], float(A[-1].min())


def path_cost(cost, path_cols):
    """Cost of a given path (one column per row)."""
    return float(sum(cost[r, c] for r, c in enumerate(path_cols)))


def trace_path_left_right(cost, parents=3):
    """Optimal left->right path (transposes, traces, returns rows per column)."""
    return trace_path(np.asarray(cost).T, parents)


def cost_image_from_gradient(im, bright_path=False):
    """Typical cost image: low cost where the structure is. Edge magnitude inverted:
    cost = max - magnitude (path follows edges). For a bright path: cost = 1 - gray."""
    g = to_gray(im)
    if bright_path:
        return 1.0 - g
    mag = prewitt_edges(g)[2]
    return mag.max() - mag


def polar_unwrap(im, center, r_max, n_angles=360, n_radii=None):
    """Unwrap around a centre (row,col): rows = radius, cols = angle. A circle becomes a
    ~horizontal line => trace a left-right path, then map back (circular structures)."""
    n_radii = n_radii or int(r_max)
    ang = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    rad = np.linspace(0, r_max, n_radii)
    rr = center[0] + rad[:, None] * np.sin(ang)[None, :]
    cc = center[1] + rad[:, None] * np.cos(ang)[None, :]
    return ndi.map_coordinates(im.astype(float), [rr, cc], order=1, mode="nearest")


# Image as graph (L-8.6): pixels = nodes, edges between 4/8-neighbours, edge/node weights
# from the cost image (low where the wanted structure is). Pre-processing for path tracing:
# smoothing, gradient/edge image, invert so the structure has LOW cost.


# =============================================================================
# 16. ADVANCED (3D / INTENSITY BASED) REGISTRATION   (L-10, Lx-9)
# =============================================================================
def ssd_metric(a, b, mask=None):
    """Sum of squared differences (same modality, same intensity scale)."""
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.sum((np.asarray(a, float) - np.asarray(b, float)) ** 2))


def ncc_metric(a, b, mask=None):
    """Normalized (cross) correlation coefficient of two images (optionally inside a mask).
    Use for same modality with linear intensity relation."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    return float(np.sum(a * b) / den) if den else float("nan")


def entropy(values_or_probs, bins=None, base=2):
    """Shannon entropy H = -sum p log p.  Give a probability vector, or raw values + bins."""
    v = np.asarray(values_or_probs, float).ravel()
    if bins is not None:
        v, _ = np.histogram(v, bins=bins)
    p = v / v.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(base))


def joint_histogram(a, b, bins=64):
    """Joint histogram (2D) of two images at the same positions."""
    return np.histogram2d(np.asarray(a).ravel(), np.asarray(b).ravel(), bins=bins)[0]


def mutual_information(a, b, bins=64):
    """MI = H(A) + H(B) - H(A,B). Use for DIFFERENT modalities (e.g. T1 vs T2, CT vs MR)."""
    j = joint_histogram(a, b, bins)
    pj = j / j.sum()
    pa, pb = pj.sum(1), pj.sum(0)
    nz = pj > 0
    return float(np.sum(pj[nz] * np.log2(pj[nz] / (pa[:, None] * pb[None, :])[nz])))


def choose_similarity_metric(modalities_same=True, linear_intensity_relation=True):
    """Text rule: same modality & same intensities -> SSD; same modality, linear
    relation -> NCC; different modalities -> mutual information."""
    if modalities_same and linear_intensity_relation:
        return "NCC (or SSD if intensities identical)"
    if modalities_same:
        return "SSD"
    return "Mutual information (joint-histogram based)"


def gradient_descent(grad, x0, lr, n_steps, history=True):
    """x_{k+1} = x_k - lr * grad(x_k). grad is a function. Returns list of x (or last x)."""
    x = np.asarray(x0, float)
    xs = [x.copy()]
    for _ in range(n_steps):
        x = x - lr * np.asarray(grad(x), float)
        xs.append(x.copy())
    return xs if history else x


def gaussian_pyramid(im, levels=3, sigma=1.0):
    """Multi-resolution pyramid: smooth (Gaussian) + downsample by 2, repeat. Coarse -> fine
    registration: start at the coarsest level (fast, avoids local minima)."""
    out = [im]
    for _ in range(levels - 1):
        sm = filters.gaussian(out[-1], sigma=sigma)
        out.append(sm[::2, ::2] if sm.ndim == 2 else sm[::2, ::2, ::2])
    return out


def Rx(deg):
    """3D rotation about x (pitch)."""
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def Ry(deg):
    """3D rotation about y (roll/yaw depending on convention)."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def Rz(deg):
    """3D rotation about z (yaw)."""
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def affine_4x4(R=None, t=(0, 0, 0), scale=(1, 1, 1), shear=None):
    """4x4 homogeneous 3D affine: T @ R @ S (@ shear). Combine with `compose`."""
    M = np.eye(4)
    S = np.diag(list(scale) + [1.0])
    Rm = np.eye(4)
    if R is not None:
        Rm[:3, :3] = R
    T = np.eye(4)
    T[:3, 3] = t
    M = T @ Rm @ S
    if shear is not None:
        M = M @ np.asarray(shear)
    return M


def imshow_orthogonal_view(volume, origin=None, title=None):
    """Axial / coronal / sagittal slices through a 3D volume (numpy array or sitk.Image)."""
    data = sitk.GetArrayFromImage(volume) if (sitk is not None and isinstance(volume, sitk.Image)) else np.asarray(volume)
    if origin is None:
        origin = np.array(data.shape) // 2
    peak = np.max(data)
    data = data / peak if peak != 0 else data
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(data[origin[0], :, :], cmap="gray"); axes[0].set_title("Axial")
    axes[1].imshow(data[:, origin[1], :], cmap="gray"); axes[1].set_title("Coronal")
    axes[2].imshow(data[:, :, origin[2]], cmap="gray"); axes[2].set_title("Sagittal")
    for a in axes:
        a.set_axis_off()
    if title:
        fig.suptitle(title)
    plt.show()


def rotate_volume(image, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, translation=(0, 0, 0)):
    """SimpleITK: rotate/translate a volume around its centre (yaw about z, then pitch
    about x, then roll about y), linear interpolation. Returns sitk.Image."""
    R = Ry(roll_deg) @ Rx(pitch_deg) @ Rz(yaw_deg)
    tf = sitk.AffineTransform(3)
    center_idx = (np.asarray(image.GetSize(), float) - 1.0) / 2.0
    tf.SetCenter(image.TransformContinuousIndexToPhysicalPoint(center_idx))
    tf.SetMatrix(R.T.flatten())
    tf.SetTranslation(translation)
    return sitk.Resample(image, tf, sitk.sitkLinear, 0.0, image.GetPixelID())


def brain_like_mask(volume_array, closing_r=5, erosion_r=3):
    """Otsu -> closing(ball) -> erosion(ball) mask of a 3D volume (exam Q: binary mask)."""
    t = filters.threshold_otsu(volume_array)
    m = volume_array > t
    m = morphology.closing(m, morphology.ball(closing_r))
    m = morphology.erosion(m, morphology.ball(erosion_r))
    return m, t


def register_sitk(fixed, moving, metric="mattes", transform_kind="rigid", levels=(4, 2, 1),
                  smoothing=(2, 1, 0), lr=1.0, iterations=100, verbose=True):
    """SimpleITK image-to-image registration pipeline:
    metric ('mse' same modality | 'corr' NCC | 'mattes' mutual information),
    transform ('rigid' | 'affine'), gradient descent, multi-resolution pyramid.
    Returns (final_transform, resampled_moving, final_metric_value)."""
    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)
    reg = sitk.ImageRegistrationMethod()
    if metric == "mse":
        reg.SetMetricAsMeanSquares()
    elif metric == "corr":
        reg.SetMetricAsCorrelation()
    else:
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=lr, numberOfIterations=iterations,
                                      convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(list(levels))
    reg.SetSmoothingSigmasPerLevel(list(smoothing))
    init = (sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                              sitk.CenteredTransformInitializerFilter.GEOMETRY)
            if transform_kind == "rigid" else
            sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                              sitk.CenteredTransformInitializerFilter.GEOMETRY))
    reg.SetInitialTransform(init, inPlace=False)
    final = reg.Execute(fixed, moving)
    out = sitk.Resample(moving, fixed, final, sitk.sitkLinear, 0.0, moving.GetPixelID())
    if verbose:
        print("Final metric:", reg.GetMetricValue(), "| stop:", reg.GetOptimizerStopConditionDescription())
    return final, out, reg.GetMetricValue()


# Strategy (L-10.11): 2D->3D (slice to volume), within-object (same patient, different time),
# between-object (patient to atlas: affine/non-rigid), moving image = the one that is
# transformed/resampled; fixed image = the reference. Rigid = 6 DOF in 3D (3 rot+3 trans),
# affine = 12 DOF.


# =============================================================================
# 17. FACE DETECTION - VIOLA JONES                   (L-11)
# =============================================================================
def integral_image(im):
    """Integral image II(r,c) = sum of im[:r+1,:c+1]. Returned PADDED with a zero row/col
    on top/left: ii[r,c] = sum of im[:r,:c] (shape (H+1,W+1)) so rect sums need no edge cases."""
    ii = np.zeros((im.shape[0] + 1, im.shape[1] + 1))
    ii[1:, 1:] = np.cumsum(np.cumsum(np.asarray(im, float), axis=0), axis=1)
    return ii


def rect_sum(ii, r, c, h, w):
    """Sum of pixels in rectangle with top-left (r,c), height h, width w, using the
    padded integral image:  D - B - C + A  (4 lookups)."""
    return ii[r + h, c + w] - ii[r, c + w] - ii[r + h, c] + ii[r, c]


def haar_2rect_h(ii, r, c, h, w):
    """Two-rectangle feature, left half WHITE minus right half BLACK (w = total width)."""
    half = w // 2
    return rect_sum(ii, r, c, h, half) - rect_sum(ii, r, c + half, h, half)


def haar_2rect_v(ii, r, c, h, w):
    """Two-rectangle feature, top half WHITE minus bottom half BLACK (h = total height)."""
    half = h // 2
    return rect_sum(ii, r, c, half, w) - rect_sum(ii, r + half, c, half, w)


def haar_3rect(ii, r, c, h, w):
    """Three-rectangle (horizontal): outer thirds minus middle third (w = total width)."""
    t = w // 3
    return rect_sum(ii, r, c, h, t) + rect_sum(ii, r, c + 2 * t, h, t) - rect_sum(ii, r, c + t, h, t)


def haar_4rect(ii, r, c, h, w):
    """Four-rectangle (checkerboard): TL + BR minus TR + BL (h,w = total size)."""
    hh, hw = h // 2, w // 2
    return (rect_sum(ii, r, c, hh, hw) + rect_sum(ii, r + hh, c + hw, hh, hw)
            - rect_sum(ii, r, c + hw, hh, hw) - rect_sum(ii, r + hh, c, hh, hw))


def weak_classifier(feature_value, threshold, polarity=1):
    """h(x) = 1 if polarity*f(x) < polarity*threshold else 0. (a single Haar feature + threshold,
    only slightly better than random)."""
    return (polarity * feature_value < polarity * threshold).astype(int) if isinstance(feature_value, np.ndarray) \
        else int(polarity * feature_value < polarity * threshold)


def adaboost_alpha(error):
    """Weight of a weak classifier: alpha = ln((1-e)/e)."""
    return math.log((1 - error) / error)


def strong_classifier(weak_outputs, alphas):
    """AdaBoost vote: 1 if sum(alpha_t h_t) >= 0.5 * sum(alpha_t) else 0."""
    h, a = np.asarray(weak_outputs, float), np.asarray(alphas, float)
    return int(np.sum(a * h) >= 0.5 * np.sum(a))


def cascade_classify(window_features, stages):
    """Attentional cascade: stages = list of functions window -> bool. Reject as soon as
    one stage says 'no' (most windows are rejected by the cheap early stages)."""
    for s in stages:
        if not s(window_features):
            return False
    return True


def sliding_windows(im, win=(24, 24), step=4, scales=(1.0,)):
    """Yield (r, c, scale, window) for a moving-window search (detect faces at all
    positions and scales; windows are scaled instead of the image in Viola-Jones)."""
    for s in scales:
        h, w = int(win[0] * s), int(win[1] * s)
        for r in range(0, im.shape[0] - h + 1, step):
            for c in range(0, im.shape[1] - w + 1, step):
                yield r, c, s, im[r:r + h, c:c + w]


# =============================================================================
# 18. STATISTICAL SHAPE MODELS / ACTIVE SHAPE MODELS    (L-12)
# =============================================================================
def shape_to_vector(points, order="xy_interleaved"):
    """(N,2) landmarks -> 2N vector. 'xy_interleaved' = (x1,y1,x2,y2,..);
    'x_then_y' = (x1..xN, y1..yN) (Cootes). A shape = ONE point in 2N-dim space."""
    p = np.asarray(points, float)
    return p.ravel() if order == "xy_interleaved" else np.concatenate([p[:, 0], p[:, 1]])


def vector_to_shape(vec, order="xy_interleaved"):
    """Inverse of shape_to_vector."""
    v = np.asarray(vec, float)
    return v.reshape(-1, 2) if order == "xy_interleaved" else np.stack([v[:len(v) // 2], v[len(v) // 2:]], axis=1)


def center_shape(points):
    """Subtract centroid."""
    p = np.asarray(points, float)
    return p - p.mean(axis=0)


def procrustes_align(shape, ref, scale=True):
    """Align shape to ref with translation + rotation (+ scale): least-squares (Procrustes).
    Returns aligned (N,2) shape."""
    a = center_shape(shape)
    b = center_shape(ref)
    U, S, Vt = np.linalg.svd(a.T @ b)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    s = S.sum() / np.sum(a ** 2) if scale else 1.0
    return s * a @ R + np.asarray(ref, float).mean(axis=0)


def align_all_shapes(shapes, n_iter=10, scale=True):
    """Generalised Procrustes: align all to the mean iteratively. shapes (S,N,2).
    Returns (aligned shapes (S,N,2), mean shape (N,2))."""
    S = np.asarray(shapes, float)
    mean = center_shape(S[0])
    for _ in range(n_iter):
        S = np.array([procrustes_align(s, mean, scale) for s in S])
        new_mean = S.mean(axis=0)
        new_mean = center_shape(new_mean)
        new_mean /= np.linalg.norm(new_mean)
        if np.allclose(new_mean, mean / max(np.linalg.norm(mean), 1e-12), atol=1e-9):
            mean = new_mean
            break
        mean = new_mean * np.sqrt(np.sum(center_shape(S[0]) ** 2))
    return S, S.mean(axis=0)


def shape_pca(shapes):
    """PCA of (aligned) shapes (S,N,2): returns mean vector, eigenvalues (desc),
    eigenvectors as COLUMNS P (2N, k). x = mean + P b."""
    X = np.array([shape_to_vector(s) for s in shapes])
    mean = X.mean(axis=0)
    C = np.cov(X - mean, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    o = np.argsort(vals)[::-1]
    return mean, vals[o], vecs[:, o]


def synthesize_shape(mean, P, b):
    """x = mean + P[:, :len(b)] @ b  ->  (N,2) shape (generative model)."""
    b = np.asarray(b, float)
    return vector_to_shape(mean + P[:, :len(b)] @ b)


def constrain_b(b, eigvals, k=3.0):
    """Clamp each shape parameter to +-k*sqrt(lambda_i) (plausible shapes only)."""
    lim = k * np.sqrt(np.maximum(eigvals[:len(b)], 0))
    return np.clip(b, -lim, lim)


def fit_shape_params(x_vec, mean, P, eigvals=None, n_modes=None, k=3.0):
    """Project a shape onto the model: b = P^T (x - mean); optional constraint.
    This is the 'analysis' step of analysis-by-synthesis."""
    Pm = P[:, :n_modes] if n_modes else P
    b = Pm.T @ (np.asarray(x_vec, float) - mean)
    return constrain_b(b, eigvals, k) if eigvals is not None else b


def shape_variance_explained(eigvals):
    """Fraction of total shape variance per mode."""
    return eigvals / eigvals.sum()


def fit_asm_to_target(target_pts, mean, P, eigvals, n_modes=None, k=3.0):
    """Simplest ASM fit: project target landmark positions on model & constrain
    (the image-search step that proposes target_pts - gradient or local profile model - is
    NOT included). Returns fitted (N,2) shape."""
    b = fit_shape_params(shape_to_vector(target_pts), mean, P, eigvals, n_modes, k)
    return synthesize_shape(mean, P, b)


# Shapes (L-12): point correspondence = landmark i is the SAME anatomical point in all
# shapes; Eigenfaces / shape + appearance models = PCA on vectors (pixels or landmarks);
# strong priors problem: model can only produce shapes seen in training (+-3 sd); fitting
# to new shapes outside the training variation is impossible.
# Fitting: (a) move landmarks along the normal to the strongest gradient, then project;
# (b) match local grey-level profiles (Mahalanobis distance) per landmark, then project.


# =============================================================================
# 19. HELP / INDEX / TIPS
# =============================================================================
def help_index(keyword=None):
    """Print all functions grouped by topic with a one-line description.
    help_index('otsu') only shows functions whose name/doc contains the keyword."""
    path = __file__
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    funcs = [(n.lineno, n.name, (ast.get_docstring(n) or "").split("\n")[0])
             for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    sections = [(src[:m.start()].count("\n") + 1, m.group(1).strip())
                for m in re.finditer(r"^# =+\n# (\d+\. .+?)\n# =+", src, re.M)]
    cur = None
    for ln, name, doc in funcs:
        sec = [s for s in sections if s[0] <= ln]
        sec_name = sec[-1][1] if sec else ""
        if keyword and keyword.lower() not in (name + " " + doc + " " + sec_name).lower():
            continue
        if sec_name != cur:
            print(f"\n=== {sec_name} ===")
            cur = sec_name
        print(f"  {name:<32s} {doc}")


def exam_tips():
    """Pitfalls collected from the practice exams."""
    print("""
EXAM PITFALLS (from your practice notebooks)
 1. Coordinates: numpy is [row, col]; exam may use 1-based -> pixel_value(im, r, c, one_based=True).
    Points / landmarks / skimage transforms are (x=col, y=row).
 2. Domain! float [0,1] vs ubyte [0,255]. A threshold of 0.3 on rgb2gray (float) is NOT 0.3 on a
    uint8 image. threshold_ubyte(im, t) expects t in the SAME domain as im. Don't reuse a
    function that divides the threshold by 255 on an already-float image.
 3. rgb2gray / rescale / resize return FLOAT. img_as_ubyte only works for values in [0,1].
 4. Never subtract uint8 images directly (wraps around) -> abs_diff / subtract_images (float).
 5. PNGs may have an alpha channel -> read_image() drops it (im[..., :3]).
 6. Histogram stretch: min/max wanted values are given on 0-255 -> divide by 255 first.
    Mean of stretched image = same linear map of old mean: stretched_mean_formula().
 7. Otsu on a linearly stretched image gives the same (linearly mapped) threshold.
 8. Morphology border rules: erosion border_value=1, dilation border_value=0 (read the question).
    Opening = erosion then dilation with SAME SE; disk(r) has size 2r+1 (r = RADIUS).
 9. np.std default ddof=0; sample std = ddof=1 -> numbers differ slightly (class_stats ddof=).
10. Min-distance threshold = midpoint of class means; parametric = where the weighted Gaussians
    cross (gaussian_crossings). Mean +- 3 sd is a typical class range.
11. Foreground: 'below the threshold' (dark objects) -> im < t. clear_border before labelling when asked.
12. BLOB connectivity: 4 -> measure.label(connectivity=1); 8 -> connectivity=2. Filling holes
    changes the perimeter.
13. PCA: sign of eigenvectors is arbitrary (names/indices stay the same). sklearn PCA subtracts
    the mean itself; project NEW images with the FITTED pca (pca.transform), never refit.
    np.linalg.eig is NOT sorted -> sort by eigenvalue descending (pca_eig does it).
14. Prewitt/Sobel in skimage are normalised (1/3, 1/4) and can be negative -> use np.abs for max.
    prewitt_h = horizontal edges (change along rows).
15. Frame rate: pipelined -> 1/max(times); sequential -> 1/sum; MB = 1e6 bytes in the exam solution.
16. Landmark registration: estimate_transform(src=moving, dst=fixed); skimage.warp needs the
    INVERSE map (warp_image handles it). Canvas may need an extra translation (centering_offset).
17. Rotation in skimage transforms is in RADIANS (my wrappers euclidean_tf / similarity_tf take degrees).
18. DICE = 2|A&B|/(|A|+|B|);  scipy distance.dice = 1 - DICE.
19. LDA: w = Sigma^-1 (mu2-mu1); b = 0.5 (mu1+mu2)^T w; y = w^T x - b; y>0 -> class 2.
20. Hough: rho = x cos(theta) + y sin(theta); crossing curves = points on the same line.
21. DP path: A[r,c] = cost[r,c] + min(A[r-1, c-1..c+1]); start at min of last row; backtrace.
22. Always sanity check results with a quick plot; print shapes/dtypes/min/max (image_info).
""")


# =============================================================================
# 20. SELF-TEST  (python exam_toolbox.py)
# =============================================================================
def _selftest():
    import matplotlib
    matplotlib.use("Agg")
    plt.show = lambda *a, **k: None          # no windows during the test
    warnings.simplefilter("ignore")
    ok = lambda name: print(f"  ok  {name}")
    rng = np.random.default_rng(0)

    # --- images
    g = (rng.random((60, 80)) * 255).astype(np.uint8)
    rgb = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
    image_info(g)
    assert pixel_value(g, 1, 1, one_based=True) == g[0, 0]
    assert 0 <= to_gray(rgb).min() and to_gray(rgb).max() <= 1
    assert rescale_to_width(rgb, 40).shape[1] == 40
    compute_histogram(g, plot=False)
    ok("images")

    # --- PCA
    X = rng.random((50, 5)) @ rng.random((5, 5))
    r = pca_eig(X, scale=True)
    assert np.isclose(r["explained"].sum(), 1)
    p = PCA().fit(standardize(X))
    assert np.allclose(np.abs(p.explained_variance_ratio_), r["explained"])
    assert np.isclose(covariance(X[:, 0], X[:, 1]), np.cov(X[:, 0], X[:, 1])[0, 1])
    ok("pca")

    # --- camera (exam answers from notebook)
    assert round(object_size_in_pixels(400, 1100, 10, 5.4, 6480), 1) == round((400 * 10) / (1100 * 5.4 / 6480), 1)
    assert round(ccd_size_from_fov(35, 20), 3) == 12.612
    assert abs(real_diameter_from_pixel_area(416248, 8, 3200, 100, 52, 6, 2400) - 2 * math.sqrt(416248 * 6.25e-6 / math.pi) * 100 / 52) < 1e-9
    assert abs(thin_lens(f=10, g=110) - 1 / (1 / 10 - 1 / 110)) < 1e-9
    ok("camera")

    # --- compression
    assert run_length_encode([5, 5, 5, 2, 2, 7]) == [[(5, 3), (2, 2), (7, 1)]]
    sq = np.zeros((6, 6), bool); sq[2:5, 2:5] = True
    s, codes, pts = chain_code(sq)
    assert s == (2, 2) and len(codes) == 8 and codes == [0, 0, 6, 6, 4, 4, 2, 2], codes
    ok("compression")

    # --- change detection
    assert max_fps(2359296 / 30e6, 0.054) == 12
    bg = estimate_background([np.zeros((3, 3)), np.ones((3, 3))], 0.8)
    assert np.allclose(bg, 0.2)
    ok("change detection")

    # --- pixelwise
    st = histogram_stretch(g, 10 / 255, 200 / 255) * 255
    assert np.isclose(st.min(), 10) and np.isclose(st.max(), 200)
    assert np.isclose(stretched_mean_formula(g.astype(float), 10, 200), st.mean())
    t, m = otsu_segment(to_gray(rgb))
    assert 0 < t < 1
    assert np.allclose(gamma_map_ubyte(np.array([255.0]), 1.12), 255)
    ok("pixelwise")

    # --- colour
    H, S, I = rgb_to_hsi(np.array([[[255, 0, 0]]], np.uint8))
    assert np.isclose(H[0, 0], 0) and np.isclose(S[0, 0], 1) and np.isclose(I[0, 0], 1 / 3)
    Hh, Ss, Ii = rgb_pixel_to_hsi(0, 255, 0)
    assert np.isclose(Hh, 120)
    assert rgb_threshold(rgb, r=(None, 100), b=(100, None)).shape == rgb.shape[:2]
    assert hsv_threshold(rgb, s=(0.7, None)).dtype == bool
    ok("colour")

    # --- image PCA
    Xi = rng.random((10, 16 * 16 * 3))
    pca, sc = image_pca(Xi, 5)
    assert sc.shape == (10, 5)
    q = project_to_pca(pca, Xi[3])
    idx, _ = closest_in_pca(sc, q, 1)
    assert idx[0] == 3
    syn = synthesize(Xi.mean(0), pca, [1, 0, 0])
    assert syn.shape == Xi[0].shape
    ok("image pca")

    # --- filtering
    f = rng.random((20, 20))
    assert np.allclose(mean_filter(f, 3), ndi.uniform_filter(f, 3), atol=1e-9)
    assert rank_filter_img(f, 3, "difference").min() >= 0
    a = rng.random(100)
    assert np.isclose(ncc_vectors(a, a * 3 + 2), 1)
    tm, pos = template_match(f, f[5:10, 5:10])
    assert pos == (5, 5)
    ok("filtering")

    # --- morphology
    m = np.zeros((30, 30), bool); m[5:20, 5:20] = True; m[10, 10] = False; m[25, 25] = True
    assert closing(m, radius=2)[10, 10]
    assert not opening(m, radius=2)[25, 25]
    ok("morphology")

    # --- blobs
    lab, n = label_blobs(m)
    assert n == 2
    feats = blob_features(lab)
    assert max(f_["area"] for f_ in feats) > 200
    assert count_blobs_where(lab, area=(100, None)) == 1
    TP, FP, FN, TN = confusion_counts([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (TP, FP, FN, TN) == (2, 1, 1, 1)
    assert np.isclose(rates(TP, FP, FN, TN)["sensitivity"], 2 / 3)
    A_, B_ = np.zeros((5, 5), bool), np.zeros((5, 5), bool)
    A_[:3], B_[:3] = True, True
    assert dice_score(A_, B_) == 1 and np.isclose(1 - distance.dice(A_.ravel(), B_.ravel()), 1)
    ok("blob/eval")

    # --- classification (numbers from the cow/sheep exam question)
    cows = [26, 46, 33, 23, 35, 28, 21, 30, 38, 43]
    sheep = [67, 27, 40, 60, 39, 45, 27, 67, 43, 50, 37, 100]
    means, thr = min_distance_thresholds(cows, sheep)
    assert np.isclose(thr[0], (np.mean(cows) + np.mean(sheep)) / 2)
    (mc, sc_), (ms, ss) = class_stats(cows, sheep)
    assert np.isclose(norm.pdf(38, mc, sc_), 0.0390, atol=1e-3) and np.isclose(norm.pdf(38, ms, ss), 0.0167, atol=1e-3)
    cr = gaussian_crossings(mc, sc_, ms, ss)
    assert any(abs(c - gaussian_crossing_numeric(mc, sc_, ms, ss)) < 0.01 for c in cr)
    w, b = lda_two_class([24, 3], [30, 7], [[2, 0], [0, 2]])
    assert np.allclose(w, [3, 2]) and b == 91 and lda_y([23, 5], w, b) == -12
    sc2 = lda_class_scores([23, 5], [[24, 3], [30, 7]], [[2, 0], [0, 2]])
    assert np.isclose(sc2[1] - sc2[0], -12)   # notebook: y1=137.25, y2=125.25 (without ln prior)
    Xl = np.vstack([rng.normal(0, 1, (100, 2)), rng.normal(4, 1, (100, 2))]); yl = np.r_[np.zeros(100), np.ones(100)]
    mdl = lda_fit(Xl, yl)
    assert np.mean(lda_predict(mdl, Xl) == yl) > 0.95
    assert min_distance_classify_image(np.array([[1, 9]]), [0, 10]).tolist() == [[0, 1]]
    ok("classification / LDA")

    # --- geometry
    M = compose(T_translation(2, 3), T_rotation(90))
    assert np.allclose(apply_to_points([[1, 0]], M), [[2, 4]])
    imf = rng.random((10, 10))
    assert np.isclose(bilinear_interpolate(imf, 2.5, 3.5), imf[2:4, 3:5].mean())
    bm = backward_map_image(imf, T_translation(1, 0), imf.shape)
    assert np.allclose(bm[:, 1:], imf[:, :-1])
    ok("geometry")

    # --- registration
    src = np.array([[3, 3], [4, 2], [7, 3.]]); dst = np.array([[6, 7], [3, 7], [2, 2.]])
    t_ = np.array([-2, 5.])
    assert np.isclose(objective_F(src + t_, dst) - objective_F(src, dst), delta_F_translation(src, dst, t_))
    tt, Fa = optimal_translation(src, dst)
    assert np.allclose(tt, dst.mean(0) - src.mean(0))
    Mr, Fr = optimal_rigid(src, dst)
    assert Fr <= objective_F(src, dst)
    pts = np.array([[0, 0], [1, 0], [0, 1], [2, 2.]])
    tf = similarity_tf(2.0, 30, (5, -1))
    est = estimate_transform(pts, apply_to_points(pts, tf.params), "similarity")
    assert np.allclose(est.params, tf.params, atol=1e-6)
    ok("registration")

    # --- Hough / DP (numbers from the notebook)
    pts = np.array([(7, 13), (9, 10), (6, 10), (6, 8), (3, 6)], float)
    idx, rr_ = points_on_hough_crossing(pts, 0.29, 151, 2)
    assert set(idx) == {0, 4}
    rho, th = line_to_hough(1.0, 2.0)
    a_, b_ = hough_to_line(rho, th)
    assert np.isclose(a_, 1.0) and np.isclose(b_, 2.0)
    I3 = np.array([[246, 244, 36], [40, 23, 108], [55, 200, 234.]])
    Gm = gamma_map_ubyte(I3, 1.12)
    A = accumulator_image(Gm)
    path, c = trace_path(Gm)
    assert c == A[-1].min() and path_cost(Gm, path) == c
    ok("hough / dynamic programming")

    # --- advanced registration
    a = rng.random((10, 10)); assert np.isclose(ncc_metric(a, 2 * a + 1), 1)
    assert np.isclose(entropy([0.5, 0.5]), 1.0)
    assert mutual_information(a, a) > mutual_information(a, rng.random((10, 10)))
    xs = gradient_descent(lambda x: 2 * x, [4.0], 0.25, 3)
    assert np.allclose(xs[-1], [0.5])
    assert len(gaussian_pyramid(rng.random((32, 32)), 3)) == 3
    vol = rng.random((20, 20, 20))
    if sitk is not None:
        img = sitk.GetImageFromArray(vol)
        rv = rotate_volume(img, 10, -30)
        assert rv.GetSize() == img.GetSize()
    assert np.allclose(Rz(90) @ [1, 0, 0], [0, 1, 0])
    ok("advanced registration")

    # --- Viola Jones
    im = np.arange(36, dtype=float).reshape(6, 6)
    ii = integral_image(im)
    assert rect_sum(ii, 1, 2, 3, 2) == im[1:4, 2:4].sum()
    assert haar_2rect_h(ii, 0, 0, 2, 4) == im[0:2, 0:2].sum() - im[0:2, 2:4].sum()
    assert haar_4rect(ii, 0, 0, 4, 4) == im[:2, :2].sum() + im[2:4, 2:4].sum() - im[:2, 2:4].sum() - im[2:4, :2].sum()
    assert strong_classifier([1, 0, 1], [1, 1, 1]) == 1
    assert len(list(sliding_windows(np.zeros((30, 30)), (24, 24), 4))) == 4
    ok("viola jones")

    # --- shapes
    base = np.array([[0, 0], [2, 0], [2, 1], [0, 1.]])
    shp = []
    for _ in range(12):
        th_ = rng.normal(0, 0.1)
        R = np.array([[np.cos(th_), -np.sin(th_)], [np.sin(th_), np.cos(th_)]])
        shp.append((base * (1 + rng.normal(0, 0.05)) + rng.normal(0, 0.02, base.shape)) @ R + rng.normal(0, 1, 2))
    aligned, mean_s = align_all_shapes(shp)
    mean_v, ev, P = shape_pca(aligned)
    assert np.isclose(shape_variance_explained(ev).sum(), 1)
    s0 = synthesize_shape(mean_v, P, [0.0])
    assert s0.shape == (4, 2)
    fit = fit_asm_to_target(aligned[0], mean_v, P, ev, n_modes=3)
    assert fit.shape == (4, 2)
    ok("shape models")

    help_index("otsu")
    print("\nALL SELF-TESTS PASSED")


if __name__ == "__main__":
    _selftest()