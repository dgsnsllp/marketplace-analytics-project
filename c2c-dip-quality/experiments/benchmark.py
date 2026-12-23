"""
experiments/benchmark.py — Makale Deney Seti ve Akademik Metrik Üretici
-----------------------------------------------------------------------
Bu betik:
  1. `sample_images/` klasöründe hazır ürün görselleri varsa onları kullanır;
     yoksa 8 farklı C2C ürün kategorisini temsil eden, zengin dokulu, etiketli
     ve yüksek çözünürlüklü (640x640) sentetik referans görüntüler üretir.
  2. Her temiz referans görüntüye gerçekçi C2C bozulmaları uygular:
     - Düşük pozlama (γ = 2.2)
     - Sarı ampul (tungsten) renk kayması
     - Hafif Gaussian odak bulanıklığı (σ = 1.1)
     - %45 kalitede JPEG sıkıştırma artifaktı
  3. Adaptif saf DIP iyileştirme boru hattını çalıştırır ve temiz referansla
     kıyaslayarak akademik makale metriklerini hesaplar:
     - Girdi / Çıktı Kalite Skoru (0–100)
     - Bozulmuş / İyileştirilmiş PSNR (dB)
     - Bozulmuş / İyileştirilmiş SSIM
     - Shannon Entropisi Değişimi (H_in -> H_out)
     - Laplacian Netlik Artışı (%)
     - Ortalama İşlem Süresi (ms)
  4. Sonuçları hem konsola Markdown tablosu olarak basar hem de
     `experiments/results_table.csv` dosyasına ve görsel üçlü kıyaslamalara
     (`experiments/outputs/`) kaydeder.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dip_core.diagnostics import (
    analyze_image_quality,
    compute_shannon_entropy,
    imread_unicode,
    imwrite_unicode,
)
from dip_core.enhancer import adaptive_enhance


SAMPLE_DIR = os.path.join(PROJECT_ROOT, "sample_images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "outputs")
RESULTS_CSV_PATH = os.path.join(PROJECT_ROOT, "experiments", "results_table.csv")


# ----------------------------------------------------------------------
# 1. Yüksek Çözünürlüklü 8 Referans Ürün Görüntüsü Üreticisi (640x640)
# ----------------------------------------------------------------------
def _make_studio_canvas(size: int = 640, top_val: int = 178, bot_val: int = 148) -> np.ndarray:
    """Dengeli nötr stüdyo arka planı (μ ≈ 140) ve masa yüzeyi degrade katmanı üretir."""
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    rows = np.linspace(top_val, bot_val, size, dtype=np.float32).reshape(-1, 1)
    gray_bg = np.repeat(rows, size, axis=1)
    canvas[:, :, 0] = np.clip(gray_bg, 0, 255).astype(np.uint8)
    canvas[:, :, 1] = np.clip(gray_bg, 0, 255).astype(np.uint8)
    canvas[:, :, 2] = np.clip(gray_bg, 0, 255).astype(np.uint8)
    cv2.rectangle(canvas, (0, int(size * 0.72)), (size, size), (138, 138, 140), -1)
    cv2.line(canvas, (0, int(size * 0.72)), (size, int(size * 0.72)), (112, 112, 116), 2)
    return canvas


def _add_label_card(img: np.ndarray, code: str, title: str, spec: str) -> None:
    """Ürünün altına yüksek frekanslı metin ve barkod etiket detayları ekler."""
    h, w = img.shape[:2]
    cv2.rectangle(img, (34, h - 102), (w - 34, h - 24), (248, 248, 248), -1)
    cv2.rectangle(img, (34, h - 102), (w - 34, h - 24), (120, 120, 125), 2)
    cv2.putText(img, f"{code} | {title}", (52, h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 32, 36), 2, cv2.LINE_AA)
    cv2.putText(img, spec, (52, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (85, 90, 96), 1, cv2.LINE_AA)
    # Mini barkod çizgileri (yüksek frekans kenar testi)
    bx = w - 150
    for i in range(28):
        thick = 2 if (i * 7 + 3) % 3 == 0 else 1
        cv2.line(img, (bx + i * 4, h - 88), (bx + i * 4, h - 38), (35, 35, 35), thick)


def _generate_synthetic_reference_set(sample_dir: str) -> List[Tuple[str, str]]:
    """8 farklı C2C ürün kategorisi için zengin dokulu 640x640 referans görseller üretir."""
    os.makedirs(sample_dir, exist_ok=True)
    generated: List[Tuple[str, str]] = []

    # 1. Running Sneaker (Örgü doku + taban dişleri)
    img = _make_studio_canvas()
    cv2.ellipse(img, (315, 455), (210, 24), 0, 0, 360, (145, 145, 150), -1)
    pts_upper = np.array([[135, 415], [160, 250], [275, 225], [355, 290], [505, 355], [510, 415]], np.int32)
    cv2.fillPoly(img, [pts_upper], (175, 92, 52))
    # Örgü mesh deseni
    for x in range(150, 490, 14):
        cv2.line(img, (x, 255), (x + 25, 410), (205, 130, 88), 1)
    for y in range(260, 410, 14):
        cv2.line(img, (150, y), (495, y), (145, 72, 38), 1)
    # Beyaz orta taban + dişler
    cv2.rectangle(img, (130, 410), (515, 444), (242, 242, 244), -1)
    cv2.rectangle(img, (130, 410), (515, 444), (70, 70, 75), 2)
    for x in range(140, 505, 18):
        cv2.rectangle(img, (x, 444), (x + 10, 454), (40, 42, 48), -1)
    for i in range(4):
        cv2.line(img, (295 + i * 24, 260 + i * 16), (332 + i * 22, 286 + i * 14), (245, 245, 245), 5)
    _add_label_card(img, "REF-01", "ROAD RUNNING SNEAKER", "Breathable Knit Mesh | Size 42 EU | Rubber Outsole")
    p1 = os.path.join(sample_dir, "01_running_sneaker.png")
    imwrite_unicode(p1, img)
    generated.append(("01_running_sneaker", p1))

    # 2. Chronograph Watch (Metalik kadran + ince dakika çizgileri)
    img = _make_studio_canvas()
    cv2.rectangle(img, (255, 70), (385, 500), (62, 74, 92), -1)
    for y in range(85, 490, 22):
        cv2.line(img, (268, y), (268, y + 10), (195, 175, 145), 2)
        cv2.line(img, (372, y), (372, y + 10), (195, 175, 145), 2)
    cv2.circle(img, (320, 285), 148, (185, 190, 196), -1)
    cv2.circle(img, (320, 285), 148, (80, 85, 92), 4)
    cv2.circle(img, (320, 285), 128, (42, 54, 72), -1)
    for deg in range(0, 360, 6):
        rad = np.deg2rad(deg)
        r_in = 104 if deg % 30 == 0 else 116
        thick = 3 if deg % 30 == 0 else 1
        x1, y1 = int(320 + r_in * np.cos(rad)), int(285 + r_in * np.sin(rad))
        x2, y2 = int(320 + 124 * np.cos(rad)), int(285 + 124 * np.sin(rad))
        cv2.line(img, (x1, y1), (x2, y2), (235, 238, 242), thick, cv2.LINE_AA)
    cv2.circle(img, (275, 285), 28, (28, 36, 50), -1)
    cv2.circle(img, (365, 285), 28, (28, 36, 50), -1)
    cv2.line(img, (320, 285), (320, 185), (245, 245, 245), 5, cv2.LINE_AA)
    cv2.line(img, (320, 285), (398, 260), (225, 185, 70), 4, cv2.LINE_AA)
    cv2.circle(img, (320, 285), 9, (220, 220, 225), -1)
    _add_label_card(img, "REF-02", "CHRONOGRAPH WATCH", "Sapphire Glass | 100M Water Resistant | 42mm Steel")
    p2 = os.path.join(sample_dir, "02_chronograph_watch.png")
    imwrite_unicode(p2, img)
    generated.append(("02_chronograph_watch", p2))

    # 3. Espresso Machine (Fırçalanmış çelik + basınç göstergesi + ızgara)
    img = _make_studio_canvas()
    # Fırçalanmış paslanmaz çelik gövde
    for x in range(165, 475):
        tone = int(175 + 22 * np.sin((x - 165) / 48.0))
        cv2.line(img, (x, 105), (x, 465), (tone, tone + 2, tone + 4), 1)
    cv2.rectangle(img, (165, 105), (475, 465), (75, 78, 82), 3)
    cv2.rectangle(img, (190, 225), (450, 415), (48, 50, 54), -1)
    # Basınç göstergesi
    cv2.circle(img, (320, 165), 42, (242, 242, 242), -1)
    cv2.circle(img, (320, 165), 42, (60, 62, 65), 3)
    for a in range(-150, 31, 20):
        rad = np.deg2rad(a)
        cv2.line(img, (int(320 + 28 * np.cos(rad)), int(165 + 28 * np.sin(rad))),
                 (int(320 + 36 * np.cos(rad)), int(165 + 36 * np.sin(rad))), (50, 50, 50), 2)
    cv2.line(img, (320, 165), (346, 148), (45, 55, 210), 3, cv2.LINE_AA)
    # Portafiltre ve fincan
    cv2.rectangle(img, (275, 225), (365, 272), (110, 115, 120), -1)
    cv2.rectangle(img, (365, 240), (470, 260), (35, 35, 38), -1)
    cv2.rectangle(img, (285, 335), (355, 405), (235, 232, 225), -1)
    # Damlama ızgarası
    for x in range(185, 455, 12):
        cv2.line(img, (x, 422), (x, 456), (60, 62, 66), 3)
    _add_label_card(img, "REF-03", "BARISTA ESPRESSO MAKER", "15-Bar Italian Pump | PID Thermal Control | Steel")
    p3 = os.path.join(sample_dir, "03_espresso_machine.png")
    imwrite_unicode(p3, img)
    generated.append(("03_espresso_machine", p3))

    # 4. Ceramic Mug Set (Geometrik seramik desen + renk kontrastı)
    img = _make_studio_canvas()
    cv2.ellipse(img, (320, 442), (160, 26), 0, 0, 360, (222, 218, 212), -1)
    cv2.ellipse(img, (320, 442), (160, 26), 0, 0, 360, (120, 118, 114), 2)
    cv2.ellipse(img, (440, 315), (48, 65), 0, -90, 90, (70, 128, 124), 16)
    cv2.rectangle(img, (210, 200), (430, 435), (72, 132, 128), -1)
    cv2.ellipse(img, (320, 200), (110, 24), 0, 0, 360, (238, 235, 228), -1)
    cv2.ellipse(img, (320, 200), (96, 16), 0, 0, 360, (68, 48, 36), -1)
    # Geometrik şeritler
    for y in range(250, 405, 32):
        for x in range(220, 420, 24):
            pts = np.array([[x, y], [x + 12, y - 14], [x + 24, y]], np.int32)
            cv2.polylines(img, [pts], False, (235, 226, 205), 3, cv2.LINE_AA)
    _add_label_card(img, "REF-04", "ARTISAN CERAMIC MUG", "350ml Glazed Stoneware | Dishwasher & Oven Safe")
    p4 = os.path.join(sample_dir, "04_ceramic_mug_set.png")
    imwrite_unicode(p4, img)
    generated.append(("04_ceramic_mug_set", p4))

    # 5. Canvas Backpack (Çapraz kanvas doku + deri kayışlar + dikişler)
    img = _make_studio_canvas()
    cv2.rectangle(img, (185, 135), (455, 460), (88, 118, 96), -1)
    for x in range(190, 455, 10):
        cv2.line(img, (x, 140), (x, 455), (76, 104, 84), 1)
    for y in range(140, 458, 10):
        cv2.line(img, (190, y), (450, y), (98, 128, 106), 1)
    cv2.rectangle(img, (185, 135), (455, 460), (45, 62, 50), 3)
    # Üst kapak & ön cep
    cv2.rectangle(img, (182, 130), (458, 245), (70, 96, 78), -1)
    cv2.rectangle(img, (215, 285), (425, 435), (74, 102, 82), -1)
    cv2.rectangle(img, (215, 285), (425, 435), (215, 210, 195), 2)
    # Deri kayışlar & metal tokalar
    for sx in (242, 378):
        cv2.rectangle(img, (sx, 145), (sx + 24, 345), (56, 84, 132), -1)
        cv2.rectangle(img, (sx - 3, 250), (sx + 27, 276), (190, 195, 200), 3)
    cv2.rectangle(img, (286, 170), (354, 212), (236, 228, 210), -1)
    cv2.putText(img, "24L", (298, 199), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (45, 58, 48), 2)
    _add_label_card(img, "REF-05", "CANVAS ROLL-TOP BACKPACK", "Water-Resistant Waxed Canvas | 16in Laptop Sleeve")
    p5 = os.path.join(sample_dir, "05_canvas_backpack.png")
    imwrite_unicode(p5, img)
    generated.append(("05_canvas_backpack", p5))

    # 6. Studio Headphones (Akustik ızgara + kafa bandı)
    img = _make_studio_canvas()
    cv2.ellipse(img, (320, 290), (155, 165), 0, 185, 355, (52, 56, 64), 26)
    cv2.ellipse(img, (320, 290), (155, 165), 0, 190, 350, (92, 98, 108), 8)
    for cx in (175, 465):
        cv2.ellipse(img, (cx, 350), (54, 92), 0, 0, 360, (44, 48, 54), -1)
        cv2.ellipse(img, (cx, 350), (38, 70), 0, 0, 360, (82, 88, 96), -1)
        for dy in range(-50, 52, 10):
            for dx in range(-22, 24, 10):
                if (dx / 26.0) ** 2 + (dy / 56.0) ** 2 <= 1.0:
                    cv2.circle(img, (cx + dx, 350 + dy), 2, (32, 34, 38), -1)
        cv2.ellipse(img, (cx, 350), (54, 92), 0, 0, 360, (175, 180, 188), 3)
    _add_label_card(img, "REF-06", "STUDIO ANC HEADPHONES", "50-Hour Battery | LDAC Hi-Res | Acoustic Mesh Cups")
    p6 = os.path.join(sample_dir, "06_studio_headphones.png")
    imwrite_unicode(p6, img)
    generated.append(("06_studio_headphones", p6))

    # 7. Denim Jacket (Diyagonal kot dokusu + kontrast dikişler)
    img = _make_studio_canvas()
    body = np.array([[160, 145], [245, 115], [395, 115], [480, 145], [515, 445], [440, 455], [425, 285],
                     [425, 460], [215, 460], [215, 285], [200, 455], [125, 445]], np.int32)
    mask = np.zeros((640, 640), dtype=np.uint8)
    cv2.fillPoly(mask, [body], 255)
    denim = np.full((640, 640, 3), (128, 86, 58), dtype=np.uint8)
    for k in range(-640, 1280, 7):
        cv2.line(denim, (k, 0), (k + 640, 640), (146, 102, 72), 2)
    img[mask == 255] = denim[mask == 255]
    # Kontrast dikişler, düğmeler ve cepler
    cv2.line(img, (320, 130), (320, 458), (85, 165, 215), 3)
    for py in (225,):
        for px in (235, 345):
            cv2.rectangle(img, (px, py), (px + 62, py + 72), (112, 74, 48), -1)
            cv2.rectangle(img, (px, py), (px + 62, py + 72), (85, 165, 215), 2)
            cv2.circle(img, (px + 31, py + 22), 5, (195, 198, 204), -1)
    for by in range(170, 435, 58):
        cv2.circle(img, (320, by), 7, (185, 190, 198), -1)
        cv2.circle(img, (320, by), 7, (65, 68, 72), 1)
    _add_label_card(img, "REF-07", "SELVEDGE DENIM JACKET", "14oz 100% Cotton Twill | Copper Rivets | Regular Fit")
    p7 = os.path.join(sample_dir, "07_denim_jacket.png")
    imwrite_unicode(p7, img)
    generated.append(("07_denim_jacket", p7))

    # 8. Vintage Camera (Eş merkezli optik lens halkaları + gövde dokusu)
    img = _make_studio_canvas()
    cv2.rectangle(img, (125, 175), (515, 440), (54, 56, 62), -1)
    cv2.rectangle(img, (125, 175), (515, 232), (195, 198, 204), -1)
    cv2.rectangle(img, (240, 135), (400, 178), (185, 188, 195), -1)
    # Gövde deri pütür dokusu
    for y in range(240, 432, 8):
        for x in range(134, 506, 8):
            cv2.circle(img, (x, y), 1, (76, 78, 84), -1)
    # Optik lens eş merkezli halkaları
    cv2.circle(img, (325, 325), 112, (190, 194, 200), -1)
    cv2.circle(img, (325, 325), 98, (36, 38, 44), -1)
    cv2.circle(img, (325, 325), 78, (64, 68, 76), 4)
    cv2.circle(img, (325, 325), 62, (28, 34, 48), -1)
    cv2.circle(img, (325, 325), 42, (92, 74, 52), -1)
    cv2.circle(img, (325, 325), 24, (22, 24, 30), -1)
    cv2.circle(img, (306, 304), 10, (220, 238, 248), -1)
    cv2.circle(img, (345, 346), 5, (140, 210, 185), -1)
    cv2.putText(img, "50mm f/1.8", (142, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 42, 46), 2)
    _add_label_card(img, "REF-08", "CLASSIC RANGEFINDER CAMERA", "50mm f/1.8 Prime Lens | Full-Metal Mechanical Body")
    p8 = os.path.join(sample_dir, "08_vintage_camera.png")
    imwrite_unicode(p8, img)
    generated.append(("08_vintage_camera", p8))

    return generated


def load_or_create_reference_images(sample_dir: str = SAMPLE_DIR) -> List[Tuple[str, np.ndarray]]:
    """`sample_images/` doluysa mevcut görüntüleri okur, boşsa 8 referans ürün görseli üretir."""
    os.makedirs(sample_dir, exist_ok=True)
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
    existing = sorted(
        [f for f in os.listdir(sample_dir) if f.lower().endswith(valid_exts)]
    )

    if not existing:
        pairs = _generate_synthetic_reference_set(sample_dir)
        return [(name, imread_unicode(path)) for name, path in pairs]

    loaded: List[Tuple[str, np.ndarray]] = []
    for fname in existing[:12]:
        full_p = os.path.join(sample_dir, fname)
        img = imread_unicode(full_p)
        loaded.append((os.path.splitext(fname)[0], img))
    return loaded


# ----------------------------------------------------------------------
# 2. Gerçekçi C2C Bozulma Simülasyonu (Düşük Pozlama + Sarı Ampul + Bulanıklık + JPEG %45)
# ----------------------------------------------------------------------
def apply_c2c_degradation(clean_bgr: np.ndarray) -> np.ndarray:
    """
    Ev ortamında cep telefonuyla çekilip C2C uygulamasına yüklenen ilan fotoğrafı bozulması:
      1. Düşük pozlama: γ = 2.2
      2. Sarı ampul (tungsten) renk sıcaklığı kayması
      3. Hafif Gaussian odak bulanıklığı (σ = 1.1)
      4. %45 kalitede kayıplı JPEG sıkıştırma
    """
    # 1. Düşük pozlama (γ = 2.2)
    idx = np.arange(256, dtype=np.float64) / 255.0
    lut_dark = np.clip(np.round((idx ** 2.2) * 255.0), 0, 255).astype(np.uint8)
    degraded = cv2.LUT(clean_bgr, lut_dark).astype(np.float64)

    # 2. Sarı ampul (tungsten) renk kayması (BGR sırası: B azalt, G hafif koru, R artır)
    degraded[:, :, 0] *= 0.76  # B
    degraded[:, :, 1] *= 1.02  # G
    degraded[:, :, 2] *= 1.18  # R
    degraded_u8 = np.clip(degraded, 0, 255).astype(np.uint8)

    # 3. Hafif Gaussian odak bulanıklığı
    degraded_u8 = cv2.GaussianBlur(degraded_u8, (0, 0), sigmaX=1.35)

    # 4. %45 kalitede JPEG sıkıştırma artifaktı
    ok, jpg_buf = cv2.imencode(".jpg", degraded_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    if not ok:
        raise RuntimeError("JPEG sıkıştırma kodlaması başarısız.")
    compressed = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    return compressed


def _save_triplet_figure(name: str, clean: np.ndarray, degraded: np.ndarray, enhanced: np.ndarray) -> str:
    """Makale figürü için [Temiz Referans | Bozulmuş C2C | Adaptif DIP Çıktı] üçlüsünü kaydeder."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    h, w = clean.shape[:2]
    banner_h = 36
    panels = []
    for title, frame in [
        ("Temiz Referans (Ground Truth)", clean),
        ("Bozulmus C2C Girdi", degraded),
        ("Adaptif DIP Cikti (Sifir AI)", enhanced),
    ]:
        panel = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
        panel[:banner_h, :] = (28, 32, 42)
        panel[banner_h:, :] = frame
        cv2.putText(panel, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 1, cv2.LINE_AA)
        panels.append(panel)
    sep = np.full((h + banner_h, 6, 3), (255, 255, 255), dtype=np.uint8)
    triplet = np.hstack([panels[0], sep, panels[1], sep, panels[2]])
    out_path = os.path.join(OUTPUT_DIR, f"{name}_comparison.jpg")
    imwrite_unicode(out_path, triplet, jpg_quality=92)
    return out_path


# ----------------------------------------------------------------------
# 3. Ana Deney Çalıştırıcı ve Akademik Tablo Üretici
# ----------------------------------------------------------------------
def run_benchmark() -> pd.DataFrame:
    references = load_or_create_reference_images(SAMPLE_DIR)
    records: List[Dict[str, Any]] = []

    for name, clean_bgr in references:
        degraded_bgr = apply_c2c_degradation(clean_bgr)

        # Teşhis + Adaptif İyileştirme işlem süresini ölç (ms)
        t0 = time.perf_counter()
        diag_in = analyze_image_quality(degraded_bgr)
        enhanced_bgr, pipeline_log = adaptive_enhance(degraded_bgr, diag_report=diag_in)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        diag_out = analyze_image_quality(enhanced_bgr)

        # Referanslı akademik metrikler: PSNR (dB) ve SSIM
        deg_psnr = float(peak_signal_noise_ratio(clean_bgr, degraded_bgr, data_range=255))
        enh_psnr = float(peak_signal_noise_ratio(clean_bgr, enhanced_bgr, data_range=255))

        deg_ssim = float(structural_similarity(clean_bgr, degraded_bgr, channel_axis=-1, data_range=255))
        enh_ssim = float(structural_similarity(clean_bgr, enhanced_bgr, channel_axis=-1, data_range=255))

        h_in = compute_shannon_entropy(degraded_bgr)
        h_out = compute_shannon_entropy(enhanced_bgr)

        lap_in = diag_in["laplacian_var"]
        lap_out = diag_out["laplacian_var"]
        lap_gain_pct = ((lap_out - lap_in) / lap_in * 100.0) if lap_in > 0 else 0.0

        applied_steps = sum(1 for s in pipeline_log if s.get("applied"))
        _save_triplet_figure(name, clean_bgr, degraded_bgr, enhanced_bgr)

        records.append(
            {
                "image_name": name,
                "gate_status": diag_in["gate_status"],
                "applied_steps": applied_steps,
                "input_quality_score": round(diag_in["quality_score"], 2),
                "output_quality_score": round(diag_out["quality_score"], 2),
                "degraded_psnr_db": round(deg_psnr, 2),
                "enhanced_psnr_db": round(enh_psnr, 2),
                "degraded_ssim": round(deg_ssim, 4),
                "enhanced_ssim": round(enh_ssim, 4),
                "entropy_in": round(h_in, 4),
                "entropy_out": round(h_out, 4),
                "laplacian_in": round(lap_in, 2),
                "laplacian_out": round(lap_out, 2),
                "laplacian_gain_pct": round(lap_gain_pct, 1),
                "processing_time_ms": round(elapsed_ms, 2),
            }
        )

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(RESULTS_CSV_PATH), exist_ok=True)
    df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")

    # Konsola Akademik Markdown Tablosu Bas
    print("\n" + "=" * 112)
    print("  C2C ILAN GORSEL KALITE DENETIM VE ADAPTIF IYILESTIRME — DENEYSEL SONUCLAR (SIFIR AI / SAF DIP)")
    print("=" * 112)
    header = (
        "| Görsel | Kapı | Kalite (Girdi→Çıktı) | PSNR dB (Bozuk→İyi) | SSIM (Bozuk→İyi) "
        "| Entropi (H_in→H_out) | Laplacian Artışı | Süre (ms) |"
    )
    sep_row = "|---|---|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep_row)

    for _, r in df.iterrows():
        print(
            f"| {r['image_name']} | {r['gate_status']} "
            f"| {r['input_quality_score']:.1f} → {r['output_quality_score']:.1f} "
            f"| {r['degraded_psnr_db']:.2f} → {r['enhanced_psnr_db']:.2f} "
            f"| {r['degraded_ssim']:.4f} → {r['enhanced_ssim']:.4f} "
            f"| {r['entropy_in']:.2f} → {r['entropy_out']:.2f} "
            f"| {r['laplacian_gain_pct']:+.1f}% "
            f"| {r['processing_time_ms']:.1f} |"
        )

    # Ortalama (Mean) özet satırı
    print(
        f"| **ORTALAMA (n={len(df)})** | - "
        f"| **{df['input_quality_score'].mean():.1f} → {df['output_quality_score'].mean():.1f}** "
        f"| **{df['degraded_psnr_db'].mean():.2f} → {df['enhanced_psnr_db'].mean():.2f}** "
        f"| **{df['degraded_ssim'].mean():.4f} → {df['enhanced_ssim'].mean():.4f}** "
        f"| **{df['entropy_in'].mean():.2f} → {df['entropy_out'].mean():.2f}** "
        f"| **{df['laplacian_gain_pct'].mean():+.1f}%** "
        f"| **{df['processing_time_ms'].mean():.1f}** |"
    )
    print("=" * 112)
    print(f"CSV Kaydedildi    : {RESULTS_CSV_PATH}")
    print(f"Gorsel Ucluler    : {OUTPUT_DIR}")
    print("=" * 112 + "\n")
    return df


if __name__ == "__main__":
    run_benchmark()
