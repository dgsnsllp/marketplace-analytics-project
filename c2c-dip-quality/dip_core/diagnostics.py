"""
dip_core/diagnostics.py — Referanssız Görüntü Kalite Teşhisi & Kalite Kapısı
----------------------------------------------------------------------------
Yapay zeka / derin öğrenme içermeyen, yalnızca OpenCV, NumPy ve SciPy matris
istatistikleriyle çalışan referanssız (No-Reference) kalite denetim modülü.

Hesaplanan 5 Fiziksel Metrik:
  1. Netlik / Bulanıklık (laplacian_var) : 3x3 Laplacian çekirdeği varyansı
  2. Pozlama / Parlaklık (mean_brightness, skewness) : Ortalama yoğunluk & histogram çarpıklığı
  3. Dinamik Aralık / Kontrast (rms_contrast) : Piksel yoğunluklarının standart sapması
  4. Renk Sıcaklığı Sapması (color_cast_score) : CIE LAB (a, b) kanallarının (128, 128) merkezinden Öklid uzaklığı
  5. Gürültü / Sıkıştırma Tahmini (noise_level) : Görüntü ile 3x3 medyan filtrelenmiş hali arasındaki mutlak farkların MAD değeri

Karar Kapısı (Quality Gate):
  - REJECTED          : laplacian_var < 25 veya mean_brightness < 25
  - NEEDS_ENHANCEMENT : Kusurlu metrikler tespit edildi, adaptif iyileştirme gerekli
  - OPTIMAL           : Görsel yüksek kaliteli, gereksiz filtreleme uygulanmaz
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import cv2
import numpy as np
from scipy.stats import skew


# Kalite Kapısı ve Teşhis Eşikleri (Akademik Konfigürasyon Sabitleri)
REJECT_LAPLACIAN_THRESHOLD: float = 25.0
REJECT_BRIGHTNESS_THRESHOLD: float = 25.0

LOW_BRIGHTNESS_THRESHOLD: float = 110.0
HIGH_BRIGHTNESS_THRESHOLD: float = 175.0
COLOR_CAST_THRESHOLD: float = 6.0
LOW_CONTRAST_THRESHOLD: float = 40.0
LOW_SHARPNESS_THRESHOLD: float = 160.0
NOISE_THRESHOLD: float = 1.5
OPTIMAL_SCORE_THRESHOLD: float = 82.0


def imread_unicode(path: str) -> np.ndarray:
    """Türkçe karakter içeren Windows dosya yollarında BGR görüntüyü güvenle okur."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {path}")
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Görüntü decode edilemedi: {path}")
    return img


def imwrite_unicode(path: str, image: np.ndarray, jpg_quality: int = 95) -> bool:
    """Türkçe karakter içeren Windows dosya yollarına görüntüyü güvenle yazar."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".png"
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image, encode_params)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf)
    return True


def compute_shannon_entropy(image_or_gray: np.ndarray) -> float:
    """
    Gri seviye histogram üzerinden Shannon Entropisini (bit/piksel) hesaplar:
        H = - sum(p_i * log2(p_i)),  p_i > 0
    """
    if image_or_gray.ndim == 3:
        gray = cv2.cvtColor(image_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_or_gray
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    entropy = float(-np.sum(probs * np.log2(probs)))
    return round(entropy, 4)


def _describe_color_cast(mean_a: float, mean_b: float, cast_score: float) -> str:
    """CIE LAB a ve b eksenlerinden insan-okunur renk kayması yönünü belirler."""
    if cast_score <= COLOR_CAST_THRESHOLD:
        return "Nötr (Dengeli Beyaz)"
    da = mean_a - 128.0
    db = mean_b - 128.0
    directions: List[str] = []
    if abs(db) >= 4.0:
        directions.append("Sarı/Sıcak Ampul Kayması" if db > 0 else "Mavi/Soğuk Kayma")
    if abs(da) >= 4.0:
        directions.append("Kırmızı/Magenta Kayması" if da > 0 else "Yeşil/Floresan Kayması")
    return " + ".join(directions) if directions else "Hafif Renk Sapması"


def analyze_image_quality(image: np.ndarray) -> Dict[str, Any]:
    """
    Yüklenen bir BGR görüntüsü üzerinde 5 fiziksel DIP kalite metriğini,
    0–100 Genel İlan Kalite Skorunu ve 3 durumlu Karar Kapısını hesaplar.

    Parameters
    ----------
    image : np.ndarray
        OpenCV BGR formatında uint8 görüntü matrisi (H, W, 3) veya gri (H, W).

    Returns
    -------
    dict
        Fiziksel metrikler, alt skorlar, `quality_score`, `gate_status`,
        `gate_message` ve `detected_defects` listesi.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Geçerli bir NumPy görüntü matrisi bekleniyor.")

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        gray = image
    else:
        bgr = image
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    gray_f64 = gray.astype(np.float64)

    # 1. Netlik / Bulanıklık (3x3 Laplacian çekirdeği varyansı)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    laplacian_var = float(laplacian.var())

    # 2. Pozlama / Parlaklık (aritmetik ortalama ve histogram çarpıklığı)
    mean_brightness = float(np.mean(gray_f64))
    skewness_val = float(skew(gray_f64.ravel())) if np.std(gray_f64) > 1e-6 else 0.0

    # 3. Dinamik Aralık / Kontrast (RMS kontrast = standart sapma)
    rms_contrast = float(np.std(gray_f64))

    # 4. Renk Sıcaklığı Sapması (CIE LAB a ve b kanallarının 128 merkezinden Öklid uzaklığı)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    mean_a = float(np.mean(lab[:, :, 1]))
    mean_b = float(np.mean(lab[:, :, 2]))
    color_cast_score = float(math.hypot(mean_a - 128.0, mean_b - 128.0))
    color_cast_direction = _describe_color_cast(mean_a, mean_b, color_cast_score)

    # 5. Gürültü / Sıkıştırma Tahmini (3x3 medyan farkının Medyan Mutlak Sapması - MAD)
    median_filtered = cv2.medianBlur(gray, 3)
    abs_diff = np.abs(gray_f64 - median_filtered.astype(np.float64))
    median_of_diff = float(np.median(abs_diff))
    noise_mad = float(np.median(np.abs(abs_diff - median_of_diff)))
    # Homojen görüntülerde abs_diff medyanı 0'a yakın olabilir; 75. yüzdelik sıkıştırma/bloklama hassasiyeti ekler
    noise_level = round(float(noise_mad + 0.35 * median_of_diff), 4)

    # Ek bilgi: Shannon Entropisi
    shannon_entropy = compute_shannon_entropy(gray)

    # ------------------------------------------------------------------
    # 0–100 Genel İlan Kalite Skoru (Alt Skorların Ağırlıklı Toplamı)
    # ------------------------------------------------------------------
    # Netlik alt skoru (%30): log-doyum eğrisi (laplacian_var >= 280 -> ~100)
    sharpness_score = min(100.0, (math.log1p(laplacian_var) / math.log1p(280.0)) * 100.0)
    if laplacian_var < REJECT_LAPLACIAN_THRESHOLD:
        sharpness_score *= 0.4

    # Pozlama alt skoru (%25): ideal parlaklık μ=132 etrafında Gauss çanı
    exposure_score = 100.0 * math.exp(-0.5 * ((mean_brightness - 132.0) / 42.0) ** 2)

    # Kontrast alt skoru (%20): ideal RMS kontrast 55-75 bandı
    if rms_contrast < 55.0:
        contrast_score = (rms_contrast / 55.0) * 100.0
    elif rms_contrast <= 85.0:
        contrast_score = 100.0
    else:
        contrast_score = max(50.0, 100.0 - (rms_contrast - 85.0) * 1.2)

    # Renk Nötrlüğü alt skoru (%15)
    color_score = max(0.0, 100.0 * (1.0 - color_cast_score / 26.0))

    # Düşük Gürültü alt skoru (%10)
    noise_score = max(0.0, 100.0 * (1.0 - noise_level / 8.0))

    quality_score = round(
        0.30 * sharpness_score
        + 0.25 * exposure_score
        + 0.20 * contrast_score
        + 0.15 * color_score
        + 0.10 * noise_score,
        2,
    )

    # ------------------------------------------------------------------
    # Kusur Tespiti ve 3 Durumlu Karar Kapısı (Quality Gate)
    # ------------------------------------------------------------------
    detected_defects: List[str] = []

    if laplacian_var < REJECT_LAPLACIAN_THRESHOLD:
        detected_defects.append(f"Aşırı hareket/odak bulanıklığı (Laplacian={laplacian_var:.1f} < {REJECT_LAPLACIAN_THRESHOLD})")
    elif laplacian_var < LOW_SHARPNESS_THRESHOLD:
        detected_defects.append(f"Düşük kenar netliği / sıkıştırma bulanıklığı (Laplacian={laplacian_var:.1f})")

    if mean_brightness < REJECT_BRIGHTNESS_THRESHOLD:
        detected_defects.append(f"Zifiri karanlık çekim (Parlaklık={mean_brightness:.1f} < {REJECT_BRIGHTNESS_THRESHOLD})")
    elif mean_brightness < LOW_BRIGHTNESS_THRESHOLD:
        detected_defects.append(f"Yetersiz pozlama / karanlık ortam (μ={mean_brightness:.1f})")
    elif mean_brightness > HIGH_BRIGHTNESS_THRESHOLD:
        detected_defects.append(f"Aşırı pozlama / patlamış ışık (μ={mean_brightness:.1f})")

    if rms_contrast < LOW_CONTRAST_THRESHOLD:
        detected_defects.append(f"Dar dinamik aralık / düşük kontrast (RMS={rms_contrast:.1f})")

    if color_cast_score > COLOR_CAST_THRESHOLD:
        detected_defects.append(f"{color_cast_direction} (ΔE_ab={color_cast_score:.1f})")

    if noise_level > NOISE_THRESHOLD:
        detected_defects.append(f"Yüksek gürültü / JPEG sıkıştırma artifaktı (MAD={noise_level:.2f})")

    if laplacian_var < REJECT_LAPLACIAN_THRESHOLD or mean_brightness < REJECT_BRIGHTNESS_THRESHOLD:
        gate_status = "REJECTED"
        gate_message = "Kurtarılamaz Görsel — Lütfen sabit ışıkta tekrar çekin"
    elif detected_defects or quality_score < OPTIMAL_SCORE_THRESHOLD:
        gate_status = "NEEDS_ENHANCEMENT"
        gate_message = "Kusurlu metrikler tespit edildi — Adaptif DIP iyileştirme hattına yönlendirildi"
    else:
        gate_status = "OPTIMAL"
        gate_message = "Görsel kalite standartlarını karşılıyor — Gereksiz filtreleme uygulanmadı"

    return {
        "laplacian_var": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "skewness": round(skewness_val, 4),
        "rms_contrast": round(rms_contrast, 2),
        "color_cast_score": round(color_cast_score, 2),
        "color_cast_direction": color_cast_direction,
        "lab_a_mean": round(mean_a, 2),
        "lab_b_mean": round(mean_b, 2),
        "noise_level": noise_level,
        "noise_mad": round(noise_mad, 4),
        "shannon_entropy": shannon_entropy,
        "quality_score": quality_score,
        "sub_scores": {
            "sharpness": round(sharpness_score, 1),
            "exposure": round(exposure_score, 1),
            "contrast": round(contrast_score, 1),
            "color_neutrality": round(color_score, 1),
            "low_noise": round(noise_score, 1),
        },
        "gate_status": gate_status,
        "gate_message": gate_message,
        "detected_defects": detected_defects,
    }
