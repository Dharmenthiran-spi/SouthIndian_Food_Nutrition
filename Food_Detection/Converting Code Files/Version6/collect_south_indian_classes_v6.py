"""Version 6 South Indian & Banana-Leaf 30-Class Image Collector.

Collects clean, natural, non-synthetic real-world photos for the 30 new classes
(IDs 203..232) defined in SPEC.md §3.2 using:
  1. Wikimedia Commons API (commons.wikimedia.org/w/api.php)
  2. Openverse API (api.openverse.org/v1/images/)
  3. DuckDuckGo Search (duckduckgo_search, best-effort with rate-limit backoff)
  4. Bing Image Downloader (bing_image_downloader)

Applies strict quality filtering (RGB decode, min 224x224, size >= 6000 bytes,
aspect ratio <= 2.5, watermark/text-banner/collage/flat-border rejection) and
exact MD5 + pure Pillow/NumPy perceptual hash (dHash & pHash, Hamming <= 5)
deduplication within each class, across all 30 classes, and against V5 images.

Saves clean RGB JPEGs to:
  Food_Detection/DataSet/RawData/Version6_SouthIndian/{cid:03d}_{slug}/
and writes:
  Food_Detection/DataSet/RawData/Version6_SouthIndian/collection_manifest.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import socket
import sys
import time
from typing import Any
import urllib.parse
import urllib.request
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps
import requests

try:
    from duckduckgo_search import DDGS
except Exception:
    DDGS = None

try:
    from bing_image_downloader import downloader as bing_downloader
except Exception:
    bing_downloader = None


ROOT_DIR = Path(__file__).resolve().parents[3]
V5_USED_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version5 Used Data"
RAW_V6_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version6_SouthIndian"
TMP_DIR = RAW_V6_DIR / "_tmp_downloads"
V5_HASH_CACHE = RAW_V6_DIR / "_v5_hash_cache.json"

USER_AGENT = (
    "YoloFoodInspectionV6Collector/1.0 "
    "(SouthIndianFoodResearchDataset; Python-requests)"
)

BLOCKED_DOMAINS = (
    "shutterstock.com",
    "istockphoto.com",
    "alamy.com",
    "dreamstime.com",
    "123rf.com",
    "depositphotos.com",
    "vecteezy.com",
    "gettyimages.com",
    "stock.adobe.com",
    "ftcdn.net",
    "freepik.com",
    "pngtree.com",
    "canstockphoto.com",
    "bigstockphoto.com",
    "cleanpng.com",
    "favpng.com",
    "vectorstock.com",
    "pngitem.com",
    "kisspng.com",
    "clipart",
    "alamyimages.com",
    "wallpapercave.com",
    "wallpaperaccess.com",
    "stockcake.com",
)

BAD_TEXT_KEYWORDS = (
    "clipart",
    "vector",
    "icon",
    "logo",
    "infographic",
    "diagram",
    "cartoon",
    "illustration",
    "drawing",
    "sketch",
    "wallpaper",
    "nutrition facts",
    "menu card",
    "template",
    "banner",
    "poster",
    "silhouette",
    "svg",
    "gemini_generated",
    "ai_generated",
    "ai-generated",
    "midjourney",
    "dall-e",
    "stable-diffusion",
    "nightcafe",
    "houseboat",
    "backwaters",
    "favicon",
    "avatar",
)

GENERIC_STOPWORDS = {
    "kerala",
    "tamil",
    "south",
    "indian",
    "andhra",
    "karnataka",
    "bowl",
    "plate",
    "food",
    "dish",
    "sadya",
    "sweet",
    "snack",
    "crispy",
    "style",
    "recipe",
    "street",
    "traditional",
    "authentic",
    "restaurant",
    "homemade",
    "breakfast",
    "onam",
    "wedding",
    "temple",
    "leaf",
    "file",
}

BING_LEGACY_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.11 (KHTML, like Gecko) Chrome/23.0.1271.64 Safari/537.11",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Charset": "ISO-8859-1,utf-8;q=0.7,*;q=0.3",
    "Accept-Encoding": "none",
    "Accept-Language": "en-US,en;q=0.8",
    "Connection": "keep-alive",
}


@dataclass(frozen=True)
class ClassSpec:
    cid: int
    name: str
    slug: str
    queries: tuple[str, ...]


NEW_CLASSES_V6: tuple[ClassSpec, ...] = (
    ClassSpec(
        203,
        "Pickle",
        "pickle",
        (
            "indian mango pickle bowl",
            "south indian avakkai pickle",
            "indian lime pickle achar",
            "kerala mango pickle sadya",
            "garlic pickle indian food",
            "nellikai gooseberry pickle indian",
            "maavadu mango pickle tamil",
            "indian achar pickle jar bowl",
        ),
    ),
    ClassSpec(
        204,
        "Inji puli",
        "inji_puli",
        (
            "inji puli kerala sadya",
            "puli inji recipe",
            "injipuli ginger tamarind chutney",
            "puli inji kerala",
            "inji puli bowl",
            "ginger tamarind pickle kerala",
            "sadya puli inji",
        ),
    ),
    ClassSpec(
        205,
        "Banana chips",
        "banana_chips",
        (
            "kerala banana chips upperi",
            "nendran banana chips bowl",
            "yellow salted banana chips indian",
            "crispy banana chips plantain",
            "kaya varuthathu kerala banana chips",
            "south indian banana chips snack",
            "plantain chips kerala",
        ),
    ),
    ClassSpec(
        206,
        "Sharkara varatti",
        "sharkara_varatti",
        (
            "sharkara varatti kerala",
            "sarkara upperi jaggery banana chips",
            "jaggery coated banana chips kerala",
            "sharkara upperi sadya",
            "sharkara varatti bowl",
            "kerala jaggery plantain chips",
            "sarkkara varatti",
        ),
    ),
    ClassSpec(
        207,
        "Pachadi",
        "pachadi",
        (
            "kerala pineapple pachadi",
            "cucumber pachadi kerala sadya",
            "mango pachadi south indian",
            "beetroot pachadi kerala",
            "vendakka pachadi kerala",
            "kerala pachadi bowl",
            "south indian curd pachadi",
        ),
    ),
    ClassSpec(
        208,
        "Pulissery",
        "pulissery",
        (
            "kerala pulissery curry",
            "mambazha pulissery mango",
            "mor kuzhambu tamil",
            "more kulambu south indian",
            "pineapple pulissery kerala",
            "vellarikka pulissery",
            "majjiga pulusu mor kuzhambu",
            "kalan pulissery kerala",
        ),
    ),
    ClassSpec(
        209,
        "Vathal kuzhambu",
        "vathal_kuzhambu",
        (
            "vathal kuzhambu tamil",
            "vatha kulambu south indian",
            "sundakkai vathal kuzhambu",
            "manathakkali vathal kuzhambu",
            "poondu vathal kuzhambu",
            "vatha kuzhambu bowl",
            "kara kuzhambu vathal",
        ),
    ),
    ClassSpec(
        210,
        "Erissery",
        "erissery",
        (
            "mathanga erissery kerala",
            "pumpkin erissery sadya",
            "erissery kerala curry",
            "chena erissery yam",
            "kaya erissery kerala",
            "vanpayar mathanga erissery",
            "kerala erissery bowl",
        ),
    ),
    ClassSpec(
        211,
        "Olan",
        "olan",
        (
            "kerala olan sadya",
            "ash gourd olan kerala",
            "olan curry coconut milk",
            "kumbalanga olan kerala",
            "olan kerala dish bowl",
            "onam sadya olan",
            "white pumpkin olan cowpeas",
        ),
    ),
    ClassSpec(
        212,
        "Keerai poriyal",
        "keerai_poriyal",
        (
            "keerai poriyal tamil",
            "spinach poriyal south indian",
            "cheera thoran kerala",
            "amaranth leaves stir fry poriyal",
            "arai keerai poriyal",
            "palak poriyal coconut",
            "murungai keerai poriyal",
        ),
    ),
    ClassSpec(
        213,
        "Potato poriyal",
        "potato_poriyal",
        (
            "urulai kilangu poriyal",
            "potato poriyal south indian",
            "urulai roast tamil",
            "potato fry south indian curry leaves",
            "urulaikizhangu varuval",
            "aloo poriyal coconut",
            "cheppankizhangu potato fry tamil",
        ),
    ),
    ClassSpec(
        214,
        "Vazhakkai varuval",
        "vazhakkai_varuval",
        (
            "vazhakkai varuval tamil",
            "raw banana fry south indian",
            "vazhakkai podimas fry",
            "plantain roast vazhakkai fry",
            "raw banana tawa fry indian",
            "kaya varuval kerala",
            "aratikaya fry andhra",
        ),
    ),
    ClassSpec(
        215,
        "Podi",
        "podi",
        (
            "idli podi gunpowder south indian",
            "idli milagai podi sesame oil",
            "paruppu podi south indian",
            "south indian spice podi bowl",
            "chutney podi powder",
            "ellu podi milagai podi",
            "gunpowder idli podi plate",
        ),
    ),
    ClassSpec(
        216,
        "Uttapam",
        "uttapam",
        (
            "onion uttapam south indian",
            "tomato onion uttapam",
            "uthappam dosa south indian",
            "vegetable uttapam plate",
            "mini uttapam chutney",
            "south indian uttapam breakfast",
            "rava uttapam onion",
        ),
    ),
    ClassSpec(
        217,
        "Paniyaram",
        "paniyaram",
        (
            "kuzhi paniyaram south indian",
            "kara paniyaram chutney",
            "sweet paniyaram jaggery",
            "paddu appe south indian",
            "masala paniyaram plate",
            "guliyappa paddu paniyaram",
            "crispy kuzhi paniyaram",
        ),
    ),
    ClassSpec(
        218,
        "Rava dosa",
        "rava_dosa",
        (
            "crispy rava dosa south indian",
            "onion rava dosa restaurant",
            "sooji rava dosa plate",
            "rava masala dosa chutney",
            "lacy rava dosa",
            "onion rava masala dosa",
            "crispy semolina dosa",
        ),
    ),
    ClassSpec(
        219,
        "Pesarattu",
        "pesarattu",
        (
            "pesarattu andhra dosa",
            "green moong dal dosa pesarattu",
            "mla pesarattu upma",
            "onion pesarattu dosa",
            "andhra pesarattu ginger chutney",
            "crispy pesarattu plate",
            "moong dal pesarattu",
        ),
    ),
    ClassSpec(
        220,
        "Tamarind rice",
        "tamarind_rice",
        (
            "puliyodharai tamarind rice",
            "pulihora andhra tamarind rice",
            "iyengar puliyogare rice",
            "temple puliyodharai",
            "south indian tamarind rice peanuts",
            "puliyogare karnataka",
            "tamarind rice bowl",
        ),
    ),
    ClassSpec(
        221,
        "Coconut rice",
        "coconut_rice",
        (
            "thengai sadam coconut rice",
            "south indian coconut rice",
            "kobbari annam coconut rice",
            "coconut rice cashews curry leaves",
            "thengai choru tamil",
            "south indian coconut rice bowl",
            "nariyal chawal coconut rice",
        ),
    ),
    ClassSpec(
        222,
        "Bisibelebath",
        "bisibelebath",
        (
            "bisi bele bath karnataka",
            "bisibelebath boondi ghee",
            "bisi bele bhath bowl",
            "karnataka bisi bele bath",
            "bisibelebath plate",
            "bisi bele bath raita",
            "authentic bisibelebath",
        ),
    ),
    ClassSpec(
        223,
        "Kothu parotta",
        "kothu_parotta",
        (
            "kothu parotta tamil",
            "egg kothu parotta",
            "chicken kothu parotta",
            "madurai kothu parotta",
            "veg kothu parotta",
            "kottu roti parotta",
            "kothu parotta salna",
        ),
    ),
    ClassSpec(
        224,
        "Curd vada",
        "curd_vada",
        (
            "thayir vadai south indian",
            "curd vada bowl",
            "dahi vada boondi coriander",
            "perugu vada andhra",
            "thayir vada restaurant",
            "south indian curd vada",
            "mosaru vade karnataka",
        ),
    ),
    ClassSpec(
        225,
        "Set dosa",
        "set_dosa",
        (
            "set dosa karnataka",
            "sponge set dosa sagu",
            "set dosa chutney plate",
            "bengaluru set dosa",
            "soft sponge dosa stack",
            "set masala dosa",
            "udupi set dosa",
        ),
    ),
    ClassSpec(
        226,
        "Mirchi bajji",
        "mirchi_bajji",
        (
            "mirchi bajji andhra",
            "stuffed mirchi bajji",
            "milagai bajji tamil",
            "green chilli bajji fritters",
            "hyderabadi mirchi bajji",
            "mirapakaya bajji plate",
            "cut mirchi bajji street food",
        ),
    ),
    ClassSpec(
        227,
        "Punugulu",
        "punugulu",
        (
            "punugulu andhra snack",
            "vijayawada punugulu chutney",
            "crispy punugulu fritters",
            "idli batter punugulu",
            "challapalli punugulu",
            "andhra punugulu plate",
            "punukulu snack",
        ),
    ),
    ClassSpec(
        228,
        "Pappu",
        "pappu",
        (
            "andhra tomato pappu",
            "palakura pappu andhra dal",
            "mamidikaya pappu mango dal",
            "mudda pappu andhra",
            "dosakaya pappu bowl",
            "andhra pappu rice ghee",
            "gongura pappu andhra",
        ),
    ),
    ClassSpec(
        229,
        "Rava kesari",
        "rava_kesari",
        (
            "rava kesari south indian",
            "kesari bath karnataka",
            "pineapple kesari rava",
            "sooji kesari halwa bowl",
            "saffron rava kesari",
            "kesari bhath plate",
            "wedding rava kesari",
        ),
    ),
    ClassSpec(
        230,
        "Mysore pak",
        "mysore_pak",
        (
            "mysore pak sweet",
            "ghee mysore pak cubes",
            "soft mysore pak",
            "krishna sweets mysore pak",
            "traditional porous mysore pak",
            "south indian mysore pak",
            "mysore pak plate",
        ),
    ),
    ClassSpec(
        231,
        "Unniyappam",
        "unniyappam",
        (
            "unniyappam kerala sweet",
            "kerala unniyappam banana",
            "neyyappam unniyappam",
            "traditional unniyappam",
            "crispy unniyappam bowl",
            "karthigai appam unniyappam",
            "unni appam kerala",
        ),
    ),
    ClassSpec(
        232,
        "Kozhukattai",
        "kozhukattai",
        (
            "kozhukattai south indian",
            "pidi kozhukattai",
            "pooranam kozhukattai modak",
            "ukadiche modak kozhukattai",
            "ammini kozhukattai",
            "steamed kozhukattai plate",
            "kara kozhukattai",
        ),
    ),
)


# Precompute 32x32 orthogonal DCT-II matrix for pure NumPy pHash
def _build_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    c[0, :] *= np.sqrt(1.0 / n)
    c[1:, :] *= np.sqrt(2.0 / n)
    return c.astype(np.float64)


_DCT_32 = _build_dct_matrix(32)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bits_to_uint64(bits_bool: np.ndarray) -> int:
    packed = np.packbits(bits_bool.astype(np.uint8).ravel(), bitorder="big")
    return int.from_bytes(packed.tobytes(), byteorder="big")


def compute_dhash(
    pil_img: Image.Image,
    hash_size: int = 8,
    resampling: Image.Resampling = Image.Resampling.LANCZOS,
) -> int:
    """64-bit difference hash in pure Pillow + NumPy."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), resampling)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    return _bits_to_uint64(diff)


def compute_dhash_bilinear(pil_img: Image.Image, hash_size: int = 8) -> int:
    """64-bit BILINEAR difference hash in pure Pillow + NumPy."""
    return compute_dhash(pil_img, hash_size=hash_size, resampling=Image.Resampling.BILINEAR)


def compute_phash(
    pil_img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4
) -> int:
    """64-bit DCT perceptual hash in pure Pillow + NumPy."""
    n = hash_size * highfreq_factor
    gray = pil_img.convert("L").resize((n, n), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    dct_mat = _DCT_32 if n == 32 else _build_dct_matrix(n)
    dct = dct_mat @ arr @ dct_mat.T
    low = dct[:hash_size, :hash_size]
    ac = low.ravel()[1:]  # exclude DC term
    med = float(np.median(ac))
    bits = low.ravel() > med
    return _bits_to_uint64(bits)


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def bytes_md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_blocked_url_or_title(url: str, title: str = "") -> bool:
    u_low = (url or "").lower()
    t_low = (title or "").lower()
    parsed = urlparse(u_low)
    host = parsed.netloc
    for dom in BLOCKED_DOMAINS:
        if dom in host or dom in u_low:
            return True
    if u_low.endswith((".svg", ".gif", ".ico", ".bmp", ".tiff")):
        return True
    for kw in BAD_TEXT_KEYWORDS:
        if kw in t_low or kw in parsed.path.lower():
            return True
    return False


def passes_visual_quality(rgb_img: Image.Image) -> tuple[bool, str]:
    """Reject tiny, extreme aspect, blank/flat-border, collage-grid, or text-banner images."""
    w, h = rgb_img.size
    if w < 224 or h < 224:
        return False, "small_resolution"
    aspect = max(w / h, h / w)
    if aspect > 2.5:
        return False, "extreme_aspect"

    # Downsample slightly for fast consistent structural checks
    small = rgb_img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    gray = arr.mean(axis=2)

    if float(gray.std()) < 16.0:
        return False, "low_variance"

    # Reject near-grayscale / line-art diagrams
    channel_spread = np.mean(np.std(arr, axis=2))
    if float(channel_spread) < 4.5:
        return False, "monochrome_or_lineart"

    # Reject studio white-cutout / blank void graphics
    white_frac = float(np.mean((arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)))
    black_frac = float(np.mean((arr[:, :, 0] < 10) & (arr[:, :, 1] < 10) & (arr[:, :, 2] < 10)))
    if white_frac > 0.55 or black_frac > 0.55:
        return False, "excessive_blank_bg"

    # Flat border check (outer 5% strips = 11 px on 224x224)
    b = 11
    strips = [gray[:b, :], gray[-b:, :], gray[:, :b], gray[:, -b:]]
    flat_strips = sum(1 for s in strips if float(s.std()) < 4.5)
    if flat_strips >= 3 or (
        float(strips[0].std()) < 4.0 and float(strips[1].std()) < 4.0
    ) or (
        float(strips[2].std()) < 4.0 and float(strips[3].std()) < 4.0
    ):
        return False, "flat_borders"

    # Interior collage grid divider check (uniform white/black lines spanning >= 90% of interior)
    row_std = np.std(gray[12:-12, :], axis=1)
    row_mean = np.mean(gray[12:-12, :], axis=1)
    col_std = np.std(gray[:, 12:-12], axis=0)
    col_mean = np.mean(gray[:, 12:-12], axis=0)
    h_dividers = int(np.sum((row_std < 6.0) & ((row_mean > 242) | (row_mean < 12))))
    v_dividers = int(np.sum((col_std < 6.0) & ((col_mean > 242) | (col_mean < 12))))
    if h_dividers >= 2 or v_dividers >= 2:
        return False, "collage_divider"

    # Top/bottom or embedded white-box text banner strip heuristic
    for start_r in range(0, 160, 14):
        band = gray[start_r : start_r + 28, 12:-12]
        white_b = float(np.mean(band > 244))
        dark_b = float(np.mean(band < 95))
        if white_b > 0.58 and dark_b > 0.08:
            return False, "text_banner"
    for band, adj, is_top in ((gray[:28, :], gray[28:34, :], True), (gray[-28:, :], gray[-34:-28, :], False)):
        band_std = float(band.std())
        boundary_jump = float(np.abs(band[-2:].mean() - adj[:2].mean())) if is_top else float(np.abs(band[:2].mean() - adj[-2:].mean()))
        extreme_bw = float(np.mean((band > 240) | (band < 18)))
        if band_std > 60.0 and extreme_bw > 0.78 and boundary_jump > 35.0:
            return False, "text_banner"

    return True, "ok"


def decode_and_validate_bytes(raw_bytes: bytes) -> tuple[Image.Image | None, str]:
    if len(raw_bytes) < 6000:
        return None, "too_small_bytes"
    try:
        bio = io.BytesIO(raw_bytes)
        with Image.open(bio) as im:
            im.verify()
        bio.seek(0)
        with Image.open(bio) as im2:
            im2 = ImageOps.exif_transpose(im2)
            rgb = im2.convert("RGB")
    except Exception:
        return None, "corrupt_decode"

    ok, reason = passes_visual_quality(rgb)
    if not ok:
        return None, reason
    return rgb, "ok"


class HashIndex:
    """Maintains exact MD5 and vectorized LANCZOS+BILINEAR dHash / pHash index for Hamming<=threshold dedup."""

    def __init__(self, hamming_thresh: int = 5) -> None:
        self.hamming_thresh = hamming_thresh
        self.md5s: set[str] = set()
        self.phashes: list[int] = []
        self.dhashes: list[int] = []
        self.dhashes_bilinear: list[int] = []
        self._d_arr: np.ndarray | None = None
        self._db_arr: np.ndarray | None = None
        self._p_arr: np.ndarray | None = None
        self._dirty: bool = False

    def _sync_arrays(self) -> None:
        if not self._dirty:
            return
        if self.dhashes:
            self._d_arr = np.array(self.dhashes, dtype=np.uint64)
            self._db_arr = np.array(self.dhashes_bilinear, dtype=np.uint64)
            self._p_arr = np.array(self.phashes, dtype=np.uint64)
        else:
            self._d_arr = None
            self._db_arr = None
            self._p_arr = None
        self._dirty = False

    def is_duplicate(
        self,
        md5_hex: str,
        dhash_val: int,
        phash_val: int,
        dhash_bilinear_val: int | None = None,
    ) -> str | None:
        if md5_hex in self.md5s:
            return "md5"
        self._sync_arrays()
        if self._d_arr is None or self._p_arr is None:
            return None
        t = self.hamming_thresh
        dxor = np.bitwise_xor(self._d_arr, np.uint64(dhash_val)).view(np.uint8).reshape(-1, 8)
        if int(_POPCOUNT_LUT[dxor].sum(axis=1).min()) <= t:
            return "dhash"
        if dhash_bilinear_val is not None and self._db_arr is not None:
            dbxor = np.bitwise_xor(self._db_arr, np.uint64(dhash_bilinear_val)).view(np.uint8).reshape(-1, 8)
            if int(_POPCOUNT_LUT[dbxor].sum(axis=1).min()) <= t:
                return "dhash"
        pxor = np.bitwise_xor(self._p_arr, np.uint64(phash_val)).view(np.uint8).reshape(-1, 8)
        if int(_POPCOUNT_LUT[pxor].sum(axis=1).min()) <= t:
            return "phash"
        return None

    def add(
        self,
        md5_hex: str,
        dhash_val: int,
        phash_val: int,
        dhash_bilinear_val: int | None = None,
    ) -> None:
        self.md5s.add(md5_hex)
        self.dhashes.append(dhash_val)
        self.dhashes_bilinear.append(dhash_val if dhash_bilinear_val is None else dhash_bilinear_val)
        self.phashes.append(phash_val)
        self._dirty = True


def load_v5_hash_index(hamming_thresh: int = 5) -> HashIndex:
    """Load or build MD5+dHash+pHash index of read-only V5 images."""
    idx = HashIndex(hamming_thresh=hamming_thresh)
    if V5_HASH_CACHE.exists():
        try:
            data = json.loads(V5_HASH_CACHE.read_text(encoding="utf-8"))
            for row in data.get("entries", []):
                idx.add(
                    row["md5"],
                    int(row["dhash"]),
                    int(row["phash"]),
                    int(row["dhash_bilinear"]) if "dhash_bilinear" in row else None,
                )
            print(f"Loaded cached V5 hash index: {len(idx.md5s)} entries", flush=True)
            return idx
        except Exception:
            pass

    entries: list[dict[str, Any]] = []
    if V5_USED_DIR.exists():
        print("Indexing read-only V5 images for cross-dataset dedup (one-time)...", flush=True)
        n_seen = 0
        for split in ("train", "val", "test"):
            img_dir = V5_USED_DIR / "images" / split
            if not img_dir.exists():
                continue
            for p in img_dir.iterdir():
                if not p.is_file() or p.stem.startswith("v4_rot_"):
                    continue
                try:
                    m = file_md5(p)
                    with Image.open(p) as im:
                        try:
                            im.draft("L", (64, 64))
                        except Exception:
                            pass
                        gray = im.convert("L")
                        dh = compute_dhash(gray)
                        dh_bi = compute_dhash_bilinear(gray)
                        ph = compute_phash(gray)
                    idx.add(m, dh, ph, dh_bi)
                    entries.append({"md5": m, "dhash": dh, "dhash_bilinear": dh_bi, "phash": ph})
                    n_seen += 1
                    if n_seen % 3000 == 0:
                        print(f"  ...indexed {n_seen} V5 images", flush=True)
                except Exception:
                    continue
        RAW_V6_DIR.mkdir(parents=True, exist_ok=True)
        V5_HASH_CACHE.write_text(
            json.dumps({"count": len(entries), "entries": entries}),
            encoding="utf-8",
        )
        print(f"Indexed {len(entries)} V5 base images.", flush=True)
    return idx


def _dish_tokens(spec: ClassSpec) -> set[str]:
    tokens: set[str] = set()
    for text in (spec.name, *spec.queries):
        for w in re.findall(r"[a-z]+", text.lower()):
            if len(w) >= 4 and w not in GENERIC_STOPWORDS:
                tokens.add(w)
    return tokens


def _matches_dish(text: str, tokens: set[str]) -> bool:
    low = (text or "").lower().replace("_", " ").replace("-", " ")
    return any(tok in low for tok in tokens)


def fetch_wikimedia_urls(
    session: requests.Session, query: str, dish_tokens: set[str], limit: int = 30
) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": min(50, limit),
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": 1024,
        "format": "json",
    }
    try:
        resp = session.get(
            "https://commons.wikimedia.org/w/api.php", params=params, timeout=12
        )
        if resp.status_code != 200:
            return urls
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            title = str(page.get("title", ""))
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime", "")).lower()
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            w = int(info.get("width", 0) or 0)
            h = int(info.get("height", 0) or 0)
            if w < 224 or h < 224:
                continue
            u = str(info.get("thumburl") or info.get("url") or "")
            if not u or is_blocked_url_or_title(u, title):
                continue
            if not _matches_dish(title + " " + u, dish_tokens):
                continue
            urls.append((u, title))
    except Exception:
        pass
    return urls


def fetch_openverse_urls(
    session: requests.Session, query: str, dish_tokens: set[str], limit: int = 20
) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    try:
        resp = session.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": min(20, limit), "page": 1},
            timeout=12,
        )
        if resp.status_code != 200:
            return urls
        results = resp.json().get("results", [])
        for item in results:
            u = str(item.get("url", ""))
            title = str(item.get("title", ""))
            w = int(item.get("width", 0) or 0)
            h = int(item.get("height", 0) or 0)
            if w and h and (w < 224 or h < 224):
                continue
            if not u or is_blocked_url_or_title(u, title):
                continue
            if not _matches_dish(title + " " + u, dish_tokens):
                continue
            urls.append((u, title))
    except Exception:
        pass
    return urls


def fetch_ddg_urls(query: str, limit: int = 25) -> tuple[list[tuple[str, str]], bool]:
    if DDGS is None:
        return [], False
    urls: list[tuple[str, str]] = []
    try:
        with DDGS(timeout=8) as ddgs:
            results = list(ddgs.images(query, max_results=limit))
        for item in results:
            u = str(item.get("image", ""))
            title = str(item.get("title", ""))
            w = int(item.get("width", 0) or 0)
            h = int(item.get("height", 0) or 0)
            if w and h and (w < 224 or h < 224):
                continue
            if u and not is_blocked_url_or_title(u, title):
                urls.append((u, title))
        return urls, False
    except Exception as exc:
        return [], ("Ratelimit" in str(exc))


def fetch_bing_direct_urls(query: str, limit: int = 50) -> list[tuple[str, str]]:
    """Query Bing Image async endpoint using legacy browser headers matching bing_image_downloader."""
    import html as html_mod

    urls: list[tuple[str, str]] = []
    seen_u: set[str] = set()
    for first in (0, 35):
        if len(urls) >= limit:
            break
        try:
            params = urllib.parse.urlencode(
                {
                    "q": query,
                    "first": first,
                    "count": 35,
                    "adlt": "moderate",
                    "qft": "",
                }
            )
            req = urllib.request.Request(
                "https://www.bing.com/images/async?" + params,
                None,
                headers=BING_LEGACY_HEADERS,
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                html_txt = resp.read().decode("utf-8", errors="ignore")
            if not html_txt:
                break
            matches = re.findall(r"murl&quot;:&quot;(.*?)&quot;", html_txt)
            if not matches:
                break
            for raw_u in matches:
                u = html_mod.unescape(raw_u).replace(" ", "%20")
                if u in seen_u or is_blocked_url_or_title(u):
                    continue
                seen_u.add(u)
                urls.append((u, ""))
                if len(urls) >= limit:
                    break
        except Exception:
            break
    return urls


def download_image_bytes(
    session: requests.Session, url: str, timeout: int = 10
) -> bytes | None:
    try:
        resp = session.get(
            url,
            timeout=timeout,
            stream=True,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )
        if resp.status_code != 200:
            return None
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        if ctype and not ("image" in ctype or "octet-stream" in ctype):
            return None
        chunks: list[bytes] = []
        total = 0
        max_bytes = 12 * 1024 * 1024
        for chunk in resp.iter_content(chunk_size=32768):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                return None
        return b"".join(chunks)
    except Exception:
        return None


def collect_class_images(
    spec: ClassSpec,
    target_per_class: int,
    min_per_class: int,
    global_index: HashIndex,
    v5_index: HashIndex,
    session: requests.Session,
    stats: dict[str, Any],
    use_bing_downloader_fallback: bool = True,
) -> dict[str, Any]:
    cls_dir = RAW_V6_DIR / f"{spec.cid:03d}_{spec.slug}"
    cls_dir.mkdir(parents=True, exist_ok=True)

    # Load existing valid images on resume
    existing_files = sorted(cls_dir.glob("*.jpg"))
    valid_existing: list[Path] = []
    for p in existing_files:
        try:
            raw = p.read_bytes()
            rgb, reason = decode_and_validate_bytes(raw)
            if rgb is None:
                p.unlink(missing_ok=True)
                continue
            m = bytes_md5(raw)
            dh = compute_dhash(rgb)
            dh_bi = compute_dhash_bilinear(rgb)
            ph = compute_phash(rgb)
            dup = global_index.is_duplicate(m, dh, ph, dh_bi) or v5_index.is_duplicate(m, dh, ph, dh_bi)
            if dup is not None:
                p.unlink(missing_ok=True)
                continue
            global_index.add(m, dh, ph, dh_bi)
            valid_existing.append(p)
        except Exception:
            p.unlink(missing_ok=True)

    saved_count = len(valid_existing)
    next_idx = 1
    if valid_existing:
        nums = []
        for p in valid_existing:
            m_num = re.search(r"_(\d+)\.jpg$", p.name)
            if m_num:
                nums.append(int(m_num.group(1)))
        next_idx = (max(nums) + 1) if nums else (saved_count + 1)

    cls_stats = {
        "cid": spec.cid,
        "name": spec.name,
        "slug": spec.slug,
        "dir": cls_dir.relative_to(ROOT_DIR).as_posix(),
        "resumed": saved_count,
        "downloaded": 0,
        "sources": {"wikimedia": 0, "openverse": 0, "ddg": 0, "bing": 0, "bing_dl": 0},
        "rejected": {},
        "dedup_skipped": {"md5": 0, "dhash": 0, "phash": 0, "v5_dup": 0},
    }

    if saved_count >= target_per_class:
        cls_stats["final_count"] = saved_count
        return cls_stats

    seen_urls: set[str] = set()
    dish_tokens = _dish_tokens(spec)
    ddg_enabled = stats.get("ddg_enabled", DDGS is not None)

    def try_save_bytes(raw_bytes: bytes, source_name: str) -> bool:
        nonlocal saved_count, next_idx
        if saved_count >= target_per_class:
            return False
        raw_md5 = bytes_md5(raw_bytes)
        if raw_md5 in global_index.md5s:
            cls_stats["dedup_skipped"]["md5"] += 1
            return False
        if raw_md5 in v5_index.md5s:
            cls_stats["dedup_skipped"]["v5_dup"] += 1
            return False

        rgb, reason = decode_and_validate_bytes(raw_bytes)
        if rgb is None:
            cls_stats["rejected"][reason] = cls_stats["rejected"].get(reason, 0) + 1
            return False

        # Save encoded JPEG into memory buffer so saved MD5 matches final file
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="JPEG", quality=92)
        jpg_bytes = out_buf.getvalue()
        jpg_md5 = bytes_md5(jpg_bytes)
        dh = compute_dhash(rgb)
        dh_bi = compute_dhash_bilinear(rgb)
        ph = compute_phash(rgb)

        dup_global = global_index.is_duplicate(jpg_md5, dh, ph, dh_bi)
        if dup_global is not None:
            cls_stats["dedup_skipped"][dup_global] += 1
            return False
        dup_v5 = v5_index.is_duplicate(jpg_md5, dh, ph, dh_bi)
        if dup_v5 is not None:
            cls_stats["dedup_skipped"]["v5_dup"] += 1
            return False

        global_index.add(raw_md5, dh, ph, dh_bi)
        global_index.md5s.add(jpg_md5)
        out_path = cls_dir / f"v6_{spec.slug}_{next_idx:03d}.jpg"
        out_path.write_bytes(jpg_bytes)
        next_idx += 1
        saved_count += 1
        cls_stats["downloaded"] += 1
        cls_stats["sources"][source_name] += 1
        return True

    # Pass 1: Interleave queries across Wikimedia Commons, Openverse, Bing direct, and DDG
    for qi, query in enumerate(spec.queries):
        if saved_count >= target_per_class:
            break

        candidates: list[tuple[str, str]] = []  # (url, source_tag)

        # Wikimedia Commons (high precision, clean CC photos)
        for u, _ in fetch_wikimedia_urls(session, query, dish_tokens, limit=25):
            if u not in seen_urls:
                seen_urls.add(u)
                candidates.append((u, "wikimedia"))

        # Openverse (clean CC photos)
        for u, _ in fetch_openverse_urls(session, query, dish_tokens, limit=20):
            if u not in seen_urls:
                seen_urls.add(u)
                candidates.append((u, "openverse"))

        # Bing Image Async (legacy headers matching bing_image_downloader)
        for u, _ in fetch_bing_direct_urls(query, limit=45):
            if u not in seen_urls:
                seen_urls.add(u)
                candidates.append((u, "bing"))

        # DuckDuckGo (best effort; disable globally if rate-limited)
        if ddg_enabled and qi < 2:
            ddg_res, rate_limited = fetch_ddg_urls(query, limit=20)
            if rate_limited:
                ddg_enabled = False
                stats["ddg_enabled"] = False
            else:
                for u, _ in ddg_res:
                    if u not in seen_urls:
                        seen_urls.add(u)
                        candidates.append((u, "ddg"))

        if candidates:
            with ThreadPoolExecutor(max_workers=6) as pool:
                fetched = list(
                    pool.map(
                        lambda item: (item[1], download_image_bytes(session, item[0], timeout=7)),
                        candidates,
                    )
                )
            for src_tag, raw in fetched:
                if saved_count >= target_per_class:
                    break
                if raw is None:
                    continue
                try_save_bytes(raw, src_tag)

    # Pass 2: bing_image_downloader fallback if still under target
    if (
        use_bing_downloader_fallback
        and bing_downloader is not None
        and saved_count < max(min_per_class + 10, target_per_class)
    ):
        for qi, query in enumerate(spec.queries):
            if saved_count >= target_per_class:
                break
            q_tmp = TMP_DIR / f"{spec.slug}_q{qi}"
            if q_tmp.exists():
                shutil.rmtree(q_tmp, ignore_errors=True)
            q_tmp.mkdir(parents=True, exist_ok=True)
            try:
                bing_downloader.download(
                    query,
                    limit=35,
                    output_dir=str(q_tmp),
                    adult_filter_off=False,
                    force_replace=True,
                    timeout=6,
                    verbose=False,
                )
                for img_f in sorted(q_tmp.rglob("*")):
                    if saved_count >= target_per_class:
                        break
                    if not img_f.is_file():
                        continue
                    try_save_bytes(img_f.read_bytes(), "bing_dl")
            except Exception:
                pass
            finally:
                if q_tmp.exists():
                    shutil.rmtree(q_tmp, ignore_errors=True)

    cls_stats["final_count"] = saved_count
    return cls_stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect 30 South Indian food classes for Version 6."
    )
    parser.add_argument("--target-per-class", type=int, default=70)
    parser.add_argument("--min-per-class", type=int, default=50)
    parser.add_argument("--hamming-thresh", type=int, default=5)
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional subset of class slugs or names to collect.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    socket.setdefaulttimeout(8)
    args = parse_args(argv)
    RAW_V6_DIR.mkdir(parents=True, exist_ok=True)

    v5_index = load_v5_hash_index(hamming_thresh=args.hamming_thresh)
    global_index = HashIndex(hamming_thresh=args.hamming_thresh)

    selected = list(NEW_CLASSES_V6)
    if args.classes:
        wanted = {c.strip().lower() for c in args.classes}
        # Pre-seed global_index with already-collected classes not in wanted
        for sp in NEW_CLASSES_V6:
            if sp.slug.lower() not in wanted and sp.name.lower() not in wanted:
                cdir = RAW_V6_DIR / f"{sp.cid:03d}_{sp.slug}"
                if cdir.exists():
                    for p in cdir.glob("*.jpg"):
                        try:
                            with Image.open(p) as im:
                                rgb = im.convert("RGB")
                                global_index.add(
                                    file_md5(p),
                                    compute_dhash(rgb),
                                    compute_phash(rgb),
                                    compute_dhash_bilinear(rgb),
                                )
                        except Exception:
                            pass
        selected = [
            sp
            for sp in NEW_CLASSES_V6
            if sp.slug.lower() in wanted or sp.name.lower() in wanted
        ]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    report_classes: list[dict[str, Any]] = []
    under_min: list[str] = []

    print("=" * 72)
    print(
        f"Collecting {len(selected)} South Indian classes "
        f"(target={args.target_per_class}, min={args.min_per_class})"
    )
    print("=" * 72)
    shared_state = {"ddg_enabled": DDGS is not None}

    for idx_i, spec in enumerate(selected, 1):
        t0 = time.time()
        cls_stats = collect_class_images(
            spec=spec,
            target_per_class=args.target_per_class,
            min_per_class=args.min_per_class,
            global_index=global_index,
            v5_index=v5_index,
            session=session,
            stats=shared_state,
        )
        dt = time.time() - t0
        cnt = cls_stats["final_count"]
        status = "OK" if cnt >= args.min_per_class else "LOW"
        if cnt < args.min_per_class:
            under_min.append(f"{spec.cid}:{spec.name}={cnt}")
        print(
            f"[{idx_i:2d}/{len(selected)}] {spec.cid} {spec.name:18s} -> "
            f"{cnt:3d} imgs [{status}] ({dt:.1f}s) src={cls_stats['sources']}"
        )
        report_classes.append(cls_stats)

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    # Save manifest (merging if partial --classes run)
    manifest_path = RAW_V6_DIR / "collection_manifest.json"
    existing_by_cid: dict[int, dict[str, Any]] = {}
    if args.classes and manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in prev.get("classes", []):
                existing_by_cid[int(row["cid"])] = row
        except Exception:
            pass
    for row in report_classes:
        existing_by_cid[int(row["cid"])] = row

    all_rows = [existing_by_cid[k] for k in sorted(existing_by_cid)]
    manifest = {
        "target_per_class": args.target_per_class,
        "min_per_class": args.min_per_class,
        "hamming_thresh": args.hamming_thresh,
        "total_classes": len(all_rows),
        "total_images": sum(int(r["final_count"]) for r in all_rows),
        "under_min_classes": under_min,
        "classes": all_rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 72)
    print(
        f"Collection complete: {manifest['total_images']} images across "
        f"{manifest['total_classes']} classes."
    )
    if under_min:
        print(f"WARNING: Under min ({args.min_per_class}): {under_min}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
