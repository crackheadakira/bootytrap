"""Images and samplers of a dispatch capture, for tools/spirv_workgroup_interp.py to sample.

A capture (BOOTYTRAP_CAPTURE_DISPATCH) lists in dispatch.txt every image and sampler the dispatch's tables name:

    image <table value> type <T# type> format <T# format> <w>x<h>x<d> layers <first>+<count> mip <first>
          dxgi <DXGI format> <file per layer | ->
    sampler <bindless index> <S# words>

A table value is the bindless index | (dimension + 1) << 24 (bindless ImageDimension: 2D 0, 2D array 1, 3D 2, 1D 3).
`--serve` replays ask the waiting game for the values they miss (`image <hex>` in need.txt), which appends them.
Each file holds one layer of the view's first mip, linear in the resource's DXGI format (a 3D image's file holds
all its slices). The translated shaders reach an image through the bindless arrays of set 0 by the index the
descriptor hash table gives; `Bindless` stands for one such array and hands out references by index.

Texels are decoded by DXGI format, except an R32_UINT resource read through a 5_9_9_9 view (the console's
R9G9B9E5 cast, which the runtime keeps as R32_UINT). Only the dumped mip exists, so every level of detail samples
it. Sampling follows the S#: point or linear per axis, wrap, mirror or clamp addressing (the border modes clamp).
"""

import numpy as np

# T# image types (docs: GFX10 SQ_RSRC_IMG_*)
IMG_1D, IMG_2D, IMG_3D, IMG_CUBE, IMG_1D_ARRAY, IMG_2D_ARRAY = 8, 9, 10, 11, 12, 13
GFX10_5_9_9_9_FLOAT = 132
DXGI_R32_UINT = 42
SRGB_DXGI = {29, 91}


def _f11(v, mantissa_bits):
    e = (v >> mantissa_bits) & 31
    m = v & ((1 << mantissa_bits) - 1)
    scale = float(1 << mantissa_bits)
    out = np.where(e == 0, m / scale * 2.0 ** -14, (1 + m / scale) * np.power(2.0, e.astype(np.float64) - 15))
    return np.where(e == 31, np.where(m == 0, np.inf, np.nan), out)


def _srgb(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def decode(raw, dxgi, t_format, n):
    """n texels of `raw` as an (n, 4) float64 array (missing channels 0, alpha 1), or None for a format not modelled"""
    def words(k, dtype="<u4"):
        return np.frombuffer(raw[: n * k * np.dtype(dtype).itemsize], dtype).reshape(n, k)

    out = np.zeros((n, 4))
    out[:, 3] = 1.0
    if dxgi == DXGI_R32_UINT and t_format == GFX10_5_9_9_9_FLOAT or dxgi == 67:
        v = words(1)[:, 0].astype(np.int64)
        s = np.power(2.0, ((v >> 27) & 31) - 24)
        out[:, 0], out[:, 1], out[:, 2] = (v & 511) * s, ((v >> 9) & 511) * s, ((v >> 18) & 511) * s
        return out
    simple = {
        2: ("<f4", 4, 1.0), 6: ("<f4", 3, 1.0), 10: ("<f2", 4, 1.0), 11: ("<u2", 4, 65535.0), 16: ("<f4", 2, 1.0),
        28: ("u1", 4, 255.0), 29: ("u1", 4, 255.0), 34: ("<f2", 2, 1.0), 35: ("<u2", 2, 65535.0), 41: ("<f4", 1, 1.0),
        42: ("<u4", 1, 1.0), 49: ("u1", 2, 255.0), 54: ("<f2", 1, 1.0), 56: ("<u2", 1, 65535.0), 57: ("<u2", 1, 1.0),
        61: ("u1", 1, 255.0), 62: ("u1", 1, 1.0),
    }
    if dxgi in simple:
        dtype, k, scale = simple[dxgi]
        v = words(k, dtype).astype(np.float64) / scale
        out[:, :k] = v
        if dxgi in SRGB_DXGI:
            out[:, :3] = _srgb(out[:, :3])
        return out
    if dxgi in (87, 91):  # B8G8R8A8
        v = words(4, "u1").astype(np.float64) / 255.0
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = v[:, 2], v[:, 1], v[:, 0], v[:, 3]
        if dxgi in SRGB_DXGI:
            out[:, :3] = _srgb(out[:, :3])
        return out
    if dxgi == 24:  # R10G10B10A2_UNORM
        v = words(1)[:, 0].astype(np.int64)
        out[:, 0], out[:, 1], out[:, 2] = (v & 1023) / 1023, ((v >> 10) & 1023) / 1023, ((v >> 20) & 1023) / 1023
        out[:, 3] = (v >> 30) / 3
        return out
    if dxgi == 26:  # R11G11B10_FLOAT
        v = words(1)[:, 0].astype(np.int64)
        out[:, 0], out[:, 1], out[:, 2] = _f11(v & 2047, 6), _f11((v >> 11) & 2047, 6), _f11((v >> 22) & 1023, 5)
        return out
    return None


# SPIR-V (Dim, arrayed) -> the bindless ImageDimension the table value carries; a cube is a 2D array
DIMENSION = {("2D", False): 0, ("2D", True): 1, ("Cube", False): 1, ("Cube", True): 1, ("3D", False): 2,
             ("1D", False): 3, ("1D", True): 3}


def table_value(index, dim, arrayed):
    return index | (DIMENSION.get((dim, arrayed), 0) + 1) << 24


class Image:
    def __init__(self, dump, fields, files):
        self.value = int(fields[0])
        self.index = self.value & 0xFFFFFF
        self.type = int(fields[2])
        self.format = int(fields[4])
        self.w, self.h, self.d = (int(x) for x in fields[5].split("x"))
        self.dxgi = int(fields[fields.index("dxgi") + 1]) if "dxgi" in fields else None
        self.files = [None if f == "-" else f"{dump}/{f}" for f in files]
        self._layers = {}

    def layer(self, i):
        """The decoded layer (or a 3D image's slices) as a (d, h, w, 4) array; None when not dumped or modelled"""
        if i not in self._layers:
            data = None
            f = self.files[i] if i < len(self.files) else None
            if f and self.dxgi is not None:
                raw = open(f, "rb").read()
                depth = self.d if self.type == IMG_3D else 1
                n = self.w * self.h * depth
                texels = decode(raw, self.dxgi, self.format, n) if len(raw) >= n else None
                if texels is not None and texels.shape[0] == n:
                    data = texels.reshape(depth, self.h, self.w, 4)
            self._layers[i] = data
        return self._layers[i]


class Capture:
    def __init__(self, dump):
        self.images = []
        self.samplers = {}
        self.missing = set()
        for line in open(f"{dump}/dispatch.txt"):
            p = line.split()
            if not p:
                continue
            if p[0] == "image":
                head = p[1:]
                if len(head) < 6 or head[1] != "type":
                    continue  # `image <value> (no key)`
                files = [x for x in head[head.index("dxgi") + 2:]] if "dxgi" in head else []
                files = [x for x in files if x.endswith(".bin") or x == "-"]
                self.images.append(Image(dump, head, files))
            elif p[0] == "sampler":
                self.samplers[int(p[1])] = [int(x, 16) for x in p[2:6]]

    def image(self, index, dim, arrayed):
        value = table_value(index, dim, arrayed)
        for img in self.images:
            if img.value == value:
                return img
        self.missing.add(value)
        return None


class ImageRef:
    __slots__ = ("array", "index")

    def __init__(self, array, index):
        self.array, self.index = array, index

    def __repr__(self):
        return f"image(binding {self.array.binding}[{self.index}])"


class SamplerRef:
    __slots__ = ("array", "index")

    def __init__(self, array, index):
        self.array, self.index = array, index

    def __repr__(self):
        return f"sampler(binding {self.array.binding}[{self.index}])"


class Bindless:
    """One bindless array of set 0: images of one dimension, or the samplers"""

    def __init__(self, capture, binding, kind, dim=None, arrayed=False):
        self.capture, self.binding, self.kind, self.dim, self.arrayed = capture, binding, kind, dim, arrayed

    def __len__(self):
        return 1 << 24

    def __getitem__(self, i):
        return SamplerRef(self, i) if self.kind == "sampler" else ImageRef(self, i)

    def __setitem__(self, i, v):
        raise TypeError("a bindless array is not written")


# S# fields (GFX10 SQ_IMG_SAMP): CLAMP_X/Y/Z in word 0, XY_MAG/XY_MIN/Z filters in word 2
def sampler_state(words):
    if not words:
        return (2, 2, 2), 1
    clamp = (words[0] & 7, (words[0] >> 3) & 7, (words[0] >> 6) & 7)
    mag = (words[2] >> 20) & 3
    return clamp, 1 if mag in (1, 3) else 0


def _address(i, n, mode):
    if mode == 0:  # wrap
        return i % n
    if mode in (1, 3, 5, 7):  # mirror
        p = i % (2 * n)
        return p if p < n else 2 * n - 1 - p
    return min(max(i, 0), n - 1)


def texel(img, layer, x, y, z):
    data = img.layer(layer)
    if data is None:
        return None
    return data[z, y, x]


def sample(img, sampler_words, coords, layer=0):
    """Filtered sample at normalized `coords` (2 or 3 floats); None when the image is missing"""
    if img is None:
        return None
    clamp, linear = sampler_state(sampler_words)
    dims = [img.w, img.h] + ([img.d] if img.type == IMG_3D else [])
    coords = list(coords[: len(dims)])
    axes = []
    for k, (c, n) in enumerate(zip(coords, dims)):
        if not np.isfinite(c):
            c = 0.0
        u = c * n - (0.5 if linear else 0.0)
        i0 = int(np.floor(u))
        f = u - i0 if linear else 0.0
        axes.append([(_address(i0, n, clamp[k]), 1.0 - f), (_address(i0 + 1, n, clamp[k]), f)] if linear
                    else [(_address(i0, n, clamp[k]), 1.0)])
    acc = np.zeros(4)
    xs, ys = axes[0], axes[1] if len(axes) > 1 else [(0, 1.0)]
    zs = axes[2] if len(axes) > 2 else [(0, 1.0)]
    for x, wx in xs:
        for y, wy in ys:
            for z, wz in zs:
                w = wx * wy * wz
                if w == 0.0:
                    continue
                t = texel(img, layer, x, y, z)
                if t is None:
                    return None
                acc += w * t
    return acc
