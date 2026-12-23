"""
dip_core/rule_engine.py — Fiziksel Kümeleme Tabanlı Kural Çıkarım ve Teşhis Motoru
-----------------------------------------------------------------------------------
Yapay zeka / derin öğrenme içermez. Yalnızca OpenCV, NumPy, PyWavelets ve
scikit-image kullanılarak 2.500 çok-kategorili ürün görselinden çevrimdışı
çıkarılan `models/cluster_rules.json` fiziksel küme kurallarını uygular.

Bileşenler:
  1. extract_6_physical_features(image):
     - specular_ratio  : Yüksek parlaklık / beyaz stüdyo ve yansıma oranı
     - micro_texture   : 2D Haar Dalgacık (PyWavelets) yüksek frekans doku enerjisi
     - edge_density    : Canny kenar piksel yoğunluğu
     - dark_ratio      : Karanlık / gölge piksel oranı
     - warmth_b        : CIE LAB b kanalının nötr 128 merkezinden sapması (+ sarı, - mavi)
     - chromaticity    : CIE LAB (a, b) renk doygunluk büyüklüğü
  2. assign_cluster(features, rules_data):
     - StandardScaler (scaler_mean, scaler_scale) normalizasyonu + en yakın Öklid merkezi
  3. diagnose_image(image):
     - Sayısal eşiklerle kusur teşhis röntgeni (Pozlama, Renk Sapması, Kontrast,
       Sıkıştırma Bulanıklığı / Gürültü)
  4. apply_cluster_rule(image, params, cluster_id, enabled_steps):
     - 1) Bilateral Filtre (gürültü & JPEG blok temizleme)
     - 2) Doygunluk Korumalı Gray-World Beyaz Dengesi
     - 3) CIE LAB L-Kanalı Adaptif Gamma Düzeltmesi
     - 4) CIE LAB-CLAHE (Yerel Kontrast İyileştirme)
     - 5) Halo Yapmayan İnce Kenar Pekiştirme (L-kanalı sınırlı Unsharp Masking)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pywt

from dip_core.diagnostics import (
    analyze_image_quality,
    compute_shannon_entropy,
)

# Varsayılan kural dosyası yolu
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = PROJECT_ROOT / "models" / "cluster_rules.json"

FEATURE_LABELS_TR: Dict[str, str] = {
    "specular_ratio": "Parlak / Yansıma Oranı",
    "micro_texture": "Mikro Doku Enerjisi (Wavelet)",
    "edge_density": "Kenar Yoğunluğu (Canny)",
    "dark_ratio": "Karanlık / Gölge Oranı",
    "warmth_b": "Renk Sıcaklığı Sapması (LAB b*)",
    "chromaticity": "Renk Doygunluğu (Kromatiklik)",
}

CLUSTER_PROFILES: Dict[int, Dict[str, str]] = {
    0: {
        "name": "Yüksek Aydınlık / Beyaz Stüdyo & Pürüzsüz Yüzey",
        "short_name": "Stüdyo / Pürüzsüz",
        "description": (
            "Yüksek parlak arka plan/yansıma oranı (%71) ve düşük mikro doku enerjisi. "
            "Genellikle beyaz fonlu takı, saat, sade giyim ve pürüzsüz yüzeyli katalog ürünleri."
        ),
        "strategy": (
            "Tam beyaz dengesi (wb_alpha=1.0), nötr hedef parlaklık (gamma=122) ve "
            "aşırı kontrasttan kaçınan dengeli CLAHE + ince kenar koruması."
        ),
    },
    1: {
        "name": "Dengeli Karma Ürün & Orta Doku Profili",
        "short_name": "Karma / Orta Doku",
        "description": (
            "Orta düzey parlaklık (%49) ve belirgin yapısal kenar/doku yoğunluğu. "
            "Ayakkabı, çanta, elektronik cihaz ve günlük karma C2C ürün çekimleri."
        ),
        "strategy": (
            "Gürültü bastırma sonrası tam beyaz dengesi, kontrollü pozlama (gamma=122) ve "
            "doku detaylarını patlatmayan koruyucu keskinleştirme."
        ),
    },
    2: {
        "name": "Yoğun Mikro Doku & Karmaşık Kenar Detayı",
        "short_name": "Yüksek Doku / Detay",
        "description": (
            "Çok yüksek dalgacık mikro dokusu (10.87) ve yüksek Canny kenar yoğunluğu (%14.8). "
            "Kumaş dokuları, mekanik/metal aksamlı ürünler ve karmaşık ev ortamı çekimleri."
        ),
        "strategy": (
            "Doğal renk karakterini korumak için yumuşatılmış beyaz dengesi (wb_alpha=0.7), "
            "daha yüksek hedef parlaklık (gamma=138) ve halo yapmayan doku belirginleştirme."
        ),
    },
    3: {
        "name": "Sıcak Tonlu & Yüksek Kromatiklik (Canlı Renk)",
        "short_name": "Sıcak / Canlı Renk",
        "description": (
            "Güçlü sarı/sıcak renk bileşeni (warmth_b=10.96) ve yüksek doygunluk (18.19). "
            "Ahşap/deri ürünler, sarı oda ışığı altındaki çekimler ve canlı renkli giyim."
        ),
        "strategy": (
            "Ürünün özgün sıcak rengini bozmamak için kısmi beyaz dengesi (wb_alpha=0.7), "
            "aydınlık hedefi (gamma=138) ve doygunluk korumalı LAB işleme."
        ),
    },
    4: {
        "name": "Düşük Işık / Yüksek Karanlık Oranlı Çekimler",
        "short_name": "Düşük Işık / Karanlık",
        "description": (
            "Yüksek karanlık piksel oranı (%45.5) ve düşük parlaklık. "
            "Yetersiz ev aydınlatması, gece çekimleri veya koyu renkli ürün ilanları."
        ),
        "strategy": (
            "Önce Bilateral filtre ile karanlık kumlanmayı temizleme, ardından tam beyaz "
            "dengesi (wb_alpha=1.0) ve güçlü gölge kurtarma (gamma=138). Colab deneyinde "
            "+6.24 dB PSNR ve +0.1331 SSIM ile en yüksek kazanımı sağlayan sınıf."
        ),
    },
}


def load_cluster_rules(rules_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """`models/cluster_rules.json` kural ve ölçekleme dosyasını yükler."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    if not path.exists():
        raise FileNotFoundError(f"Küme kural dosyası bulunamadı: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resize_for_feature_extraction(bgr: np.ndarray, max_side: int = 384) -> np.ndarray:
    """
    Öznitelik ölçeğini (özellikle Canny kenar yoğunluğu ve 2D Haar Wavelet mikro dokusu)
    Colab eğitim setindeki katalog görselleriyle tutarlı tutmak için yalnızca analiz
    kopyasını en uzun kenarı `max_side` piksel olacak şekilde orantılı ölçekler.
    """
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr
    scale = max_side / float(longest)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_6_physical_features(image: np.ndarray) -> Dict[str, float]:
    """
    BGR görüntüden 6 fiziksel piksel özniteliğini saf matris/dalgacık matematiğiyle çıkarır.

    Döndürülen Sözlük Anahtarları:
      - specular_ratio : [0, 1] yüksek parlaklık (L > 220) piksel oranı
      - micro_texture  : 2D Haar Dalgacık (cH, cV, cD) ortalama mutlak detay enerjisi
      - edge_density   : [0, 1] Canny(100, 200) kenar piksel yoğunluğu
      - dark_ratio     : [0, 1] karanlık (gri < 60) piksel oranı
      - warmth_b       : CIE LAB b* kanalı ortalaması - 128.0
      - chromaticity   : CIE LAB sqrt((a*-128)^2 + (b*-128)^2) ortalaması
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Geçerli bir görüntü matrisi bekleniyor.")

    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    work = _resize_for_feature_extraction(bgr, max_side=384)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float64)

    # 1. Specular / yüksek parlaklık oranı
    specular_ratio = float(np.mean(gray > 220))

    # 2. 2D Haar Dalgacık mikro doku enerjisi (PyWavelets)
    _, (cH, cV, cD) = pywt.dwt2(gray.astype(np.float32), "haar")
    micro_texture = float(
        (np.mean(np.abs(cH)) + np.mean(np.abs(cV)) + np.mean(np.abs(cD))) / 3.0
    )

    # 3. Kenar yoğunluğu (Canny)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.mean(edges > 0))

    # 4. Karanlık piksel oranı
    dark_ratio = float(np.mean(gray < 60))

    # 5. Renk sıcaklığı sapması (CIE LAB b* - 128)
    a_off = lab[:, :, 1] - 128.0
    b_off = lab[:, :, 2] - 128.0
    warmth_b = float(np.mean(b_off))

    # 6. Kromatiklik / doygunluk büyüklüğü
    chromaticity = float(np.mean(np.hypot(a_off, b_off)))

    return {
        "specular_ratio": round(specular_ratio, 6),
        "micro_texture": round(micro_texture, 4),
        "edge_density": round(edge_density, 6),
        "dark_ratio": round(dark_ratio, 6),
        "warmth_b": round(warmth_b, 4),
        "chromaticity": round(chromaticity, 4),
    }


def assign_cluster(
    features: Dict[str, float],
    rules_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    6 fiziksel özniteliği `scaler_mean` ve `scaler_scale` ile Z-skor normalize edip
    `cluster_centers` içindeki en yakın Öklid merkezine (Cluster 0..4) atar.
    """
    data = rules_data if rules_data is not None else load_cluster_rules()
    feature_names: List[str] = data["feature_names"]
    scaler_mean = np.asarray(data["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(data["scaler_scale"], dtype=np.float64)
    centers = np.asarray(data["cluster_centers"], dtype=np.float64)

    raw_vec = np.asarray([float(features[k]) for k in feature_names], dtype=np.float64)
    safe_scale = np.where(scaler_scale == 0, 1.0, scaler_scale)
    z_vec = (raw_vec - scaler_mean) / safe_scale

    distances = np.linalg.norm(centers - z_vec[None, :], axis=1)
    cluster_id = int(np.argmin(distances))
    rule_entry = data["rules"][str(cluster_id)]
    profile = CLUSTER_PROFILES.get(
        cluster_id,
        {
            "name": f"Fiziksel Küme {cluster_id}",
            "short_name": f"Küme {cluster_id}",
            "description": "Fiziksel öznitelik uzayında otomatik atanan küme.",
            "strategy": "Küme şampiyonu parametre reçetesi.",
        },
    )

    # Göreli yakınlık güven skoru (en yakın vs ikinci en yakın oranına dayalı açıklayıcı skor)
    sorted_d = np.sort(distances)
    d1 = float(sorted_d[0])
    d2 = float(sorted_d[1]) if len(sorted_d) > 1 else d1 + 1.0
    margin_confidence = round(float(min(99.0, max(50.0, (d2 / (d1 + d2 + 1e-9)) * 100.0))), 1)

    return {
        "cluster_id": cluster_id,
        "cluster_label": f"Cluster {cluster_id}",
        "profile_name": profile["name"],
        "profile_short_name": profile["short_name"],
        "profile_description": profile["description"],
        "profile_strategy": profile["strategy"],
        "euclidean_distance": round(d1, 4),
        "all_distances": {f"Cluster {i}": round(float(d), 4) for i, d in enumerate(distances)},
        "assignment_confidence": margin_confidence,
        "z_scores": {k: round(float(v), 3) for k, v in zip(feature_names, z_vec)},
        "best_params": dict(rule_entry["best_params"]),
        "cluster_stats": {
            "total_images_in_cluster": rule_entry["total_images_in_cluster"],
            "baseline_psnr": rule_entry["baseline_psnr"],
            "enhanced_psnr": rule_entry["enhanced_psnr"],
            "baseline_ssim": rule_entry["baseline_ssim"],
            "enhanced_ssim": rule_entry["enhanced_ssim"],
            "physical_profile_means": dict(rule_entry["physical_profile_means"]),
        },
    }


def diagnose_image(image: np.ndarray) -> Dict[str, Any]:
    """
    Görseldeki kusurları sayısal eşiklerle raporlayan Kusur Teşhis Röntgeni.

    Kontrol Edilen 4 Ana Kusur Ekseni:
      1. Düşük Pozlama / Aşırı Pozlama (Ortalama Parlaklık & Karanlık Oranı)
      2. Sarı Ortam Işığı Sapması / Renk Kayması (CIE LAB b* ve ΔE_ab)
      3. Düşük Kontrast (RMS Kontrast)
      4. Sıkıştırma Bulanıklığı / Gürültü (Laplacian Varyansı & Medyan MAD)
    """
    base = analyze_image_quality(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    dark_ratio = float(np.mean(gray < 60))

    mean_b_val = float(base["mean_brightness"])
    rms_c = float(base["rms_contrast"])
    lap_v = float(base["laplacian_var"])
    cast_s = float(base["color_cast_score"])
    warmth_b = float(base["lab_b_mean"] - 128.0)
    noise_l = float(base["noise_level"])

    checks: List[Dict[str, Any]] = []

    # 1. Pozlama Teşhisi
    if mean_b_val < 25.0:
        checks.append({
            "code": "LOW_EXPOSURE",
            "title": "Düşük Pozlama (Kritik Karanlık)",
            "severity": "critical",
            "detected": True,
            "value_str": f"Parlaklık μ = {mean_b_val:.1f} | Karanlık Oranı = %{dark_ratio * 100:.1f}",
            "threshold_str": "Eşik: μ < 110 (Kritik < 25)",
            "detail": "Görsel aşırı karanlık; gölge bölgeler bilgi kaybı sınırında.",
        })
    elif mean_b_val < 110.0 or dark_ratio > 0.35:
        checks.append({
            "code": "LOW_EXPOSURE",
            "title": "Düşük Pozlama / Yetersiz Işık",
            "severity": "warning",
            "detected": True,
            "value_str": f"Parlaklık μ = {mean_b_val:.1f} | Karanlık Oranı = %{dark_ratio * 100:.1f}",
            "threshold_str": "Eşik: μ < 110 veya Karanlık > %35",
            "detail": "Ortam ışığı yetersiz; LAB L-kanalı adaptif gamma kurtarması önerilir.",
        })
    elif mean_b_val > 215.0:
        checks.append({
            "code": "HIGH_EXPOSURE",
            "title": "Yüksek Parlaklık / Aşırı Pozlama",
            "severity": "info",
            "detected": True,
            "value_str": f"Parlaklık μ = {mean_b_val:.1f}",
            "threshold_str": "Eşik: μ > 215",
            "detail": "Beyaz arka plan veya parlama yüksek; aşırı gamma düşürmeden kontrollü işleme uygulanır.",
        })
    else:
        checks.append({
            "code": "EXPOSURE_OK",
            "title": "Pozlama / Parlaklık Dengesi",
            "severity": "ok",
            "detected": False,
            "value_str": f"Parlaklık μ = {mean_b_val:.1f} | Karanlık = %{dark_ratio * 100:.1f}",
            "threshold_str": "İdeal Aralık: 110 – 215",
            "detail": "Pozlama seviyesi dengeli aralıkta.",
        })

    # 2. Renk Sıcaklığı / Sarı Ortam Işığı Sapması
    if warmth_b > 5.0 or cast_s > 6.0:
        cast_title = (
            "Sarı Ortam Işığı Sapması" if warmth_b > 5.0 else f"Renk Dengesi Sapması ({base['color_cast_direction']})"
        )
        severity = "critical" if cast_s > 14.0 else "warning"
        checks.append({
            "code": "COLOR_CAST",
            "title": cast_title,
            "severity": severity,
            "detected": True,
            "value_str": f"LAB b* Sapması = {warmth_b:+.2f} | ΔE_ab = {cast_s:.2f}",
            "threshold_str": "Eşik: b* > +5.0 veya ΔE_ab > 6.0",
            "detail": "İç mekan ampul/ortam ışığı ürünün gerçek rengini kaydırıyor; doygunluk korumalı Gray-World uygulanmalı.",
        })
    else:
        checks.append({
            "code": "COLOR_OK",
            "title": "Renk Sıcaklığı / Beyaz Dengesi",
            "severity": "ok",
            "detected": False,
            "value_str": f"LAB b* Sapması = {warmth_b:+.2f} | ΔE_ab = {cast_s:.2f}",
            "threshold_str": "İdeal Eşik: ΔE_ab ≤ 6.0",
            "detail": "Beyaz dengesi nötr sınırlarda.",
        })

    # 3. Kontrast Teşhisi
    if rms_c < 40.0:
        checks.append({
            "code": "LOW_CONTRAST",
            "title": "Düşük Kontrast / Dar Dinamik Aralık",
            "severity": "critical" if rms_c < 25.0 else "warning",
            "detected": True,
            "value_str": f"RMS Kontrast = {rms_c:.2f}",
            "threshold_str": "Eşik: RMS < 40.0",
            "detail": "Ton ayrımı zayıf ve görsel puslu görünüyor; LAB-CLAHE yerel kontrast açılımı önerilir.",
        })
    else:
        checks.append({
            "code": "CONTRAST_OK",
            "title": "Dinamik Aralık / Kontrast",
            "severity": "ok",
            "detected": False,
            "value_str": f"RMS Kontrast = {rms_c:.2f}",
            "threshold_str": "İdeal Eşik: RMS ≥ 40.0",
            "detail": "Kontrast seviyesi yeterli dinamik aralığa sahip.",
        })

    # 4. Sıkıştırma Bulanıklığı / Gürültü Teşhisi
    blur_issue = lap_v < 160.0
    noise_issue = noise_l > 1.5
    if blur_issue or noise_issue:
        reasons = []
        if lap_v < 25.0:
            reasons.append("kritik hareket bulanıklığı")
        elif blur_issue:
            reasons.append("sıkıştırma/odak bulanıklığı")
        if noise_issue:
            reasons.append("sensör/JPEG blok gürültüsü")
        checks.append({
            "code": "BLUR_OR_NOISE",
            "title": "Sıkıştırma Bulanıklığı / Gürültü",
            "severity": "critical" if lap_v < 25.0 else "warning",
            "detected": True,
            "value_str": f"Laplacian = {lap_v:.1f} | Gürültü (MAD) = {noise_l:.2f}",
            "threshold_str": "Eşik: Laplacian < 160 veya MAD > 1.5",
            "detail": f"Tespit: {', '.join(reasons)}. Bilateral filtre + halo yapmayan kenar pekiştirme önerilir.",
        })
    else:
        checks.append({
            "code": "SHARPNESS_OK",
            "title": "Kenar Netliği ve Gürültü Seviyesi",
            "severity": "ok",
            "detected": False,
            "value_str": f"Laplacian = {lap_v:.1f} | Gürültü (MAD) = {noise_l:.2f}",
            "threshold_str": "İdeal: Laplacian ≥ 160 ve MAD ≤ 1.5",
            "detail": "Kenar keskinliği yüksek ve gürültü seviyesi düşük.",
        })

    detected_list = [c for c in checks if c["detected"]]

    return {
        **base,
        "dark_ratio": round(dark_ratio, 4),
        "diagnostic_checks": checks,
        "defect_count": len(detected_list),
        "defect_titles": [c["title"] for c in detected_list],
    }


def _saturation_preserving_gray_world(bgr: np.ndarray, wb_alpha: float) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Doygunluk korumalı Gray-World Beyaz Dengesi:
    1. Kanal ortalamalarını gri ortalamaya dengeler (kazançlar [0.72, 1.38] ile sınırlı).
    2. `wb_alpha` (0..1) ile orijinal görüntüyle harmanlar.
    3. HSV doygunluk kanalının orijinal doygunluğu aşırı aşmasını engelleyerek
       yapay renk patlamasını önler.
    """
    alpha = float(np.clip(wb_alpha, 0.0, 1.0))
    if alpha <= 1e-4:
        return bgr.copy(), {"gain_b": 1.0, "gain_g": 1.0, "gain_r": 1.0, "wb_alpha": 0.0}

    img_f = bgr.astype(np.float32)
    means = img_f.mean(axis=(0, 1))
    gray_mean = float(np.mean(means))
    safe_means = np.maximum(means, 1.0)
    gains = np.clip(gray_mean / safe_means, 0.72, 1.38)

    gw = np.clip(img_f * gains[None, None, :], 0.0, 255.0)
    blended = np.clip((1.0 - alpha) * img_f + alpha * gw, 0.0, 255.0).astype(np.uint8)

    # Doygunluk koruması (HSV S kanalı üst tavanı)
    hsv_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_new = cv2.cvtColor(blended, cv2.COLOR_BGR2HSV)
    s_cap = np.clip(hsv_orig[:, :, 1].astype(np.float32) * 1.12 + 8.0, 0.0, 255.0).astype(np.uint8)
    hsv_new[:, :, 1] = np.minimum(hsv_new[:, :, 1], s_cap)
    out = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)

    return out, {
        "gain_b": round(float(gains[0]), 3),
        "gain_g": round(float(gains[1]), 3),
        "gain_r": round(float(gains[2]), 3),
        "wb_alpha": round(alpha, 2),
    }


def _lab_adaptive_gamma(bgr: np.ndarray, gamma_target: float) -> Tuple[np.ndarray, float, float]:
    """
    CIE LAB L-kanalı üzerinde hedef parlaklığa (`gamma_target`) göre adaptif gamma uygular.
    Beyaz stüdyo fonlu görsellerde arka planı grileştirmemek için parlaklık zaten yüksekse
    koyulaştırma katsayısını güvenli aralıkta sınırlar.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    mean_l = float(np.mean(l_ch))
    white_ratio = float(np.mean(l_ch > 220))

    target = float(np.clip(gamma_target, 90.0, 180.0))
    safe_l = float(np.clip(mean_l, 14.0, 244.0))
    raw_gamma = math.log(target / 255.0) / math.log(safe_l / 255.0)

    # Beyaz stüdyo arka planlı (specular/white > %45) görsellerde fonu karartma
    if mean_l > target and white_ratio > 0.45:
        gamma = float(np.clip(raw_gamma, 0.45, 1.08))
    else:
        gamma = float(np.clip(raw_gamma, 0.45, 1.35))

    if abs(gamma - 1.0) < 0.02:
        return bgr.copy(), round(mean_l, 2), 1.0

    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32)
    lut = np.clip(np.round(lut), 0, 255).astype(np.uint8)
    lab[:, :, 0] = cv2.LUT(l_ch, lut)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out, round(mean_l, 2), round(gamma, 3)


def _lab_clahe(bgr: np.ndarray, clahe_clip: float, tile_size: int = 8) -> np.ndarray:
    """CIE LAB L-kanalı üzerinde renk tonunu koruyan adaptif yerel kontrast (CLAHE)."""
    clip = float(np.clip(clahe_clip, 0.5, 5.0))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _halo_free_edge_sharpening(bgr: np.ndarray, unsharp_k: float) -> np.ndarray:
    """
    Halo yapmayan ince kenar pekiştirme:
    Yalnızca CIE LAB L-kanalında ince Gaussian (sigma=1.0) detay farkını çıkarır,
    yüksek genlikli kenar sıçramalarını `tanh` yumuşak doyumuyla sınırlayarak
    parlak/koyu halka (halo) oluşumunu engeller.
    """
    k = float(np.clip(unsharp_k, 0.0, 2.0))
    if k <= 1e-4:
        return bgr.copy()

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_f = lab[:, :, 0].astype(np.float32)
    blurred = cv2.GaussianBlur(l_f, (0, 0), sigmaX=1.0)
    detail = l_f - blurred
    # Yumuşak halo bastırma (yüksek kontrast sınırlarında taşmayı kırpar)
    soft_detail = 18.0 * np.tanh(detail / 18.0)
    sharpened_l = np.clip(l_f + k * soft_detail, 0.0, 255.0).astype(np.uint8)
    lab[:, :, 0] = sharpened_l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _compute_image_metrics(bgr: np.ndarray) -> Dict[str, float]:
    """Öncesi/sonrası kıyaslaması için temel DIP metrik setini hesaplar."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float64)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)

    mean_brightness = float(np.mean(gray_f))
    rms_contrast = float(np.std(gray_f))
    laplacian_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())
    shannon_entropy = compute_shannon_entropy(gray)
    color_cast = float(math.hypot(float(np.mean(lab[:, :, 1])) - 128.0, float(np.mean(lab[:, :, 2])) - 128.0))

    return {
        "brightness": round(mean_brightness, 2),
        "rms_contrast": round(rms_contrast, 2),
        "laplacian_sharpness": round(laplacian_sharpness, 2),
        "shannon_entropy": round(shannon_entropy, 4),
        "color_cast": round(color_cast, 2),
    }


def _pct_delta(before: float, after: float) -> float:
    if abs(before) < 1e-9:
        return 0.0
    return round(((after - before) / abs(before)) * 100.0, 2)


def apply_cluster_rule(
    image: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    cluster_id: Optional[int] = None,
    enabled_steps: Optional[Dict[str, bool]] = None,
    rules_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Temiz 5 adımlı fiziksel küme kuralı iyileştirme boru hattını çalıştırır:
      1. Bilateral Filtre (gürültü/blok temizleme)
      2. Doygunluk Korumalı Gray-World Beyaz Dengesi
      3. CIE LAB L-Kanalı Adaptif Gamma
      4. CIE LAB-CLAHE
      5. Halo Yapmayan İnce Kenar Pekiştirme

    Returns
    -------
    dict
        `enhanced_image` (np.ndarray BGR), `applied_params`, `steps_log`,
        `metrics_before`, `metrics_after`, `deltas`, `elapsed_ms`, `cluster_id`.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Geçerli bir BGR görüntü matrisi bekleniyor.")

    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    data = rules_data if rules_data is not None else load_cluster_rules()

    if params is None:
        if cluster_id is None:
            feats = extract_6_physical_features(bgr)
            assigned = assign_cluster(feats, data)
            cluster_id = assigned["cluster_id"]
            active_params = dict(assigned["best_params"])
        else:
            active_params = dict(data["rules"][str(int(cluster_id))]["best_params"])
    else:
        active_params = dict(params)

    flags = {
        "bilateral": True,
        "white_balance": True,
        "gamma": True,
        "clahe": True,
        "unsharp": True,
    }
    if enabled_steps:
        flags.update({k: bool(v) for k, v in enabled_steps.items()})

    metrics_before = _compute_image_metrics(bgr)
    steps_log: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    cur = bgr

    # Adım 1: Bilateral Filtre
    bilateral_d = int(active_params.get("bilateral_d", 5))
    if flags["bilateral"] and bilateral_d >= 3:
        cur = cv2.bilateralFilter(cur, d=bilateral_d, sigmaColor=40, sigmaSpace=40)
        steps_log.append({
            "step": "1. Bilateral Filtre",
            "applied": True,
            "params": f"d={bilateral_d}, sigmaColor=40, sigmaSpace=40",
            "purpose": "Kenarları koruyarak sensör gürültüsünü ve JPEG blok izlerini temizleme",
        })
    else:
        steps_log.append({
            "step": "1. Bilateral Filtre",
            "applied": False,
            "params": "Devre dışı",
            "purpose": "Kullanıcı/parametre tarafından atlandı",
        })

    # Adım 2: Doygunluk Korumalı Gray-World Beyaz Dengesi
    wb_alpha = float(active_params.get("wb_alpha", 1.0))
    if flags["white_balance"] and wb_alpha > 0.0:
        cur, wb_info = _saturation_preserving_gray_world(cur, wb_alpha)
        steps_log.append({
            "step": "2. Doygunluk Korumalı Gray-World WB",
            "applied": True,
            "params": (
                f"wb_alpha={wb_info['wb_alpha']}, "
                f"kazançlar=(B:{wb_info['gain_b']}, G:{wb_info['gain_g']}, R:{wb_info['gain_r']})"
            ),
            "purpose": "Sarı/soğuk ortam ışığı kaymasını doygunluğu patlatmadan nötrleştirme",
        })
    else:
        steps_log.append({
            "step": "2. Doygunluk Korumalı Gray-World WB",
            "applied": False,
            "params": "Devre dışı",
            "purpose": "Kullanıcı/parametre tarafından atlandı",
        })

    # Adım 3: CIE LAB L-Kanalı Adaptif Gamma
    gamma_target = float(active_params.get("gamma_target", 128))
    if flags["gamma"]:
        cur, l_before, gamma_val = _lab_adaptive_gamma(cur, gamma_target)
        steps_log.append({
            "step": "3. CIE LAB L-Kanalı Adaptif Gamma",
            "applied": abs(gamma_val - 1.0) >= 0.02,
            "params": f"hedef={gamma_target:.0f}, L_önce={l_before:.1f}, γ={gamma_val:.3f}",
            "purpose": "Renk kanallarına dokunmadan pozlama ve gölge dengesini hedefe çekme",
        })
    else:
        steps_log.append({
            "step": "3. CIE LAB L-Kanalı Adaptif Gamma",
            "applied": False,
            "params": "Devre dışı",
            "purpose": "Kullanıcı/parametre tarafından atlandı",
        })

    # Adım 4: CIE LAB-CLAHE
    clahe_clip = float(active_params.get("clahe_clip", 1.2))
    if flags["clahe"] and clahe_clip > 0.0:
        cur = _lab_clahe(cur, clahe_clip, tile_size=8)
        steps_log.append({
            "step": "4. CIE LAB-CLAHE",
            "applied": True,
            "params": f"clipLimit={clahe_clip:.2f}, tileGridSize=(8, 8)",
            "purpose": "Yalnızca parlaklık kanalında yerel kontrastı ve ürün detayını açma",
        })
    else:
        steps_log.append({
            "step": "4. CIE LAB-CLAHE",
            "applied": False,
            "params": "Devre dışı",
            "purpose": "Kullanıcı/parametre tarafından atlandı",
        })

    # Adım 5: Halo Yapmayan İnce Kenar Pekiştirme
    unsharp_k = float(active_params.get("unsharp_k", 0.3))
    if flags["unsharp"] and unsharp_k > 0.0:
        cur = _halo_free_edge_sharpening(cur, unsharp_k)
        steps_log.append({
            "step": "5. Halo Yapmayan İnce Kenar Pekiştirme",
            "applied": True,
            "params": f"unsharp_k={unsharp_k:.2f}, sigma=1.0, tanh_clip=18",
            "purpose": "Sınır halkası oluşturmadan ürün konturlarını ve metin/doku netliğini artırma",
        })
    else:
        steps_log.append({
            "step": "5. Halo Yapmayan İnce Kenar Pekiştirme",
            "applied": False,
            "params": "Devre dışı",
            "purpose": "Kullanıcı/parametre tarafından atlandı",
        })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics_after = _compute_image_metrics(cur)

    deltas = {
        "brightness_pct": _pct_delta(metrics_before["brightness"], metrics_after["brightness"]),
        "rms_contrast_pct": _pct_delta(metrics_before["rms_contrast"], metrics_after["rms_contrast"]),
        "laplacian_sharpness_pct": _pct_delta(
            metrics_before["laplacian_sharpness"], metrics_after["laplacian_sharpness"]
        ),
        "shannon_entropy_pct": _pct_delta(
            metrics_before["shannon_entropy"], metrics_after["shannon_entropy"]
        ),
        "color_cast_pct": _pct_delta(metrics_before["color_cast"], metrics_after["color_cast"]),
        "brightness_diff": round(metrics_after["brightness"] - metrics_before["brightness"], 2),
        "rms_contrast_diff": round(metrics_after["rms_contrast"] - metrics_before["rms_contrast"], 2),
        "laplacian_diff": round(
            metrics_after["laplacian_sharpness"] - metrics_before["laplacian_sharpness"], 2
        ),
        "entropy_diff": round(
            metrics_after["shannon_entropy"] - metrics_before["shannon_entropy"], 4
        ),
    }

    return {
        "enhanced_image": cur,
        "mode": "Koruma Modu (Yüksek PSNR/SSIM)",
        "cluster_id": cluster_id,
        "applied_params": active_params,
        "enabled_steps": flags,
        "steps_log": steps_log,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "deltas": deltas,
        "elapsed_ms": elapsed_ms,
    }


def apply_indoor_dramatic(
    bgr_img: np.ndarray,
    cluster_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Canlı İyileştirme Modu (MSRCR + CLAHE + S-Curve + High-Boost).
    Görsel olarak yüksek netlik, canlı kontrast ve güçlü gölge açılımı hedefler.

    Adımlar:
      1. Multi-Scale Retinex (sigma=[15, 80, 250]), kanal bazlı %1–%99 yüzdelik kırpma
         ile 0–255 normalizasyon ve 0.35 orijinal + 0.65 retinex harmanlama.
      2. CIE LAB L-kanalına CLAHE (clipLimit=2.5, tileGridSize=(8, 8)).
      3. Yumuşak S-Curve kontrast eğrisi (sigmoid k=6.0) ile %50 doğrusal + %50 S-curve LUT.
      4. Hafif Bilateral filtre (d=5, sigma=35) ve ardından High-Boost keskinleştirme
         (addWeighted 1.8 / -0.8, sigma=1.5).
    """
    if bgr_img is None or not isinstance(bgr_img, np.ndarray) or bgr_img.size == 0:
        raise ValueError("Geçerli bir BGR görüntü matrisi bekleniyor.")

    bgr = cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2BGR) if bgr_img.ndim == 2 else bgr_img.copy()
    metrics_before = _compute_image_metrics(bgr)
    t0 = time.perf_counter()

    # 1. Multi-Scale Retinex (sigma=[15, 80, 250]) + %1-%99 kırpma + 0.35/0.65 harman
    img_f = bgr.astype(np.float32) + 1.0
    log_img = np.log10(img_f)
    retinex = np.zeros_like(img_f, dtype=np.float32)
    sigmas = (15, 80, 250)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=float(sigma))
        retinex += log_img - np.log10(np.maximum(blur, 1.0))
    retinex /= float(len(sigmas))

    norm_msr = np.empty_like(retinex, dtype=np.float32)
    for c in range(3):
        ch = retinex[:, :, c]
        lo, hi = np.percentile(ch, [1.0, 99.0])
        if hi - lo < 1e-6:
            norm_msr[:, :, c] = bgr[:, :, c].astype(np.float32)
        else:
            norm_msr[:, :, c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0) * 255.0

    cur = np.clip(
        cv2.addWeighted(bgr.astype(np.float32), 0.35, norm_msr, 0.65, 0.0),
        0.0,
        255.0,
    ).astype(np.uint8)

    # 2. LAB uzayında L kanalına CLAHE (clipLimit=2.5, tileGridSize=(8, 8))
    lab = cv2.cvtColor(cur, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    cur = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 3. Yumuşak S-Curve kontrast eğrisi (sigmoid k=6.0) — %50 orijinal LUT / %50 S-curve
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    sig = 1.0 / (1.0 + np.exp(-6.0 * (x - 0.5)))
    sig_norm = (sig - sig[0]) / (sig[-1] - sig[0])
    lut_curve = 0.5 * x + 0.5 * sig_norm
    lut = np.clip(np.round(lut_curve * 255.0), 0, 255).astype(np.uint8)
    cur = cv2.LUT(cur, lut)

    # 4. Hafif Bilateral filtre (d=5, sigma=35) + High-Boost keskinleştirme (1.8 / -0.8, sigma=1.5)
    cur = cv2.bilateralFilter(cur, d=5, sigmaColor=35, sigmaSpace=35)
    blur_hb = cv2.GaussianBlur(cur, (0, 0), sigmaX=1.5)
    cur = cv2.addWeighted(cur, 1.8, blur_hb, -0.8, 0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics_after = _compute_image_metrics(cur)

    deltas = {
        "brightness_pct": _pct_delta(metrics_before["brightness"], metrics_after["brightness"]),
        "rms_contrast_pct": _pct_delta(metrics_before["rms_contrast"], metrics_after["rms_contrast"]),
        "laplacian_sharpness_pct": _pct_delta(
            metrics_before["laplacian_sharpness"], metrics_after["laplacian_sharpness"]
        ),
        "shannon_entropy_pct": _pct_delta(
            metrics_before["shannon_entropy"], metrics_after["shannon_entropy"]
        ),
        "color_cast_pct": _pct_delta(metrics_before["color_cast"], metrics_after["color_cast"]),
        "brightness_diff": round(metrics_after["brightness"] - metrics_before["brightness"], 2),
        "rms_contrast_diff": round(metrics_after["rms_contrast"] - metrics_before["rms_contrast"], 2),
        "laplacian_diff": round(
            metrics_after["laplacian_sharpness"] - metrics_before["laplacian_sharpness"], 2
        ),
        "entropy_diff": round(
            metrics_after["shannon_entropy"] - metrics_before["shannon_entropy"], 4
        ),
    }

    steps_log = [
        {
            "step": "1. Multi-Scale Retinex (MSRCR)",
            "applied": True,
            "params": "sigma=[15, 80, 250], clip=%1–%99, harman=0.35 orijinal + 0.65 retinex",
            "purpose": "Gölge aydınlatma, dinamik aralık genişletme ve ortam ışığı dengeleme",
        },
        {
            "step": "2. CIE LAB-CLAHE",
            "applied": True,
            "params": "clipLimit=2.5, tileGridSize=(8, 8)",
            "purpose": "Parlaklık kanalında yerel kontrast ve doku detaylarını belirginleştirme",
        },
        {
            "step": "3. Yumuşak S-Curve Kontrast LUT",
            "applied": True,
            "params": "sigmoid k=6.0, harman=%50 doğrusal + %50 S-curve",
            "purpose": "Orta ton canlılığı ve derinlik algısını yumuşak geçişle güçlendirme",
        },
        {
            "step": "4. Bilateral Filtre + High-Boost",
            "applied": True,
            "params": "bilateral(d=5, sigma=35) → addWeighted(1.8, -0.8, sigma=1.5)",
            "purpose": "Gürültüyü bastırarak ürün kenarlarını ve detay keskinliğini öne çıkarma",
        },
    ]

    return {
        "enhanced_image": cur,
        "mode": "Canlı İyileştirme Modu (MSRCR + CLAHE + S-Curve + High-Boost)",
        "cluster_id": cluster_id,
        "applied_params": {
            "msr_sigmas": [15, 80, 250],
            "msr_blend": "0.35/0.65",
            "clahe_clip": 2.5,
            "scurve_k": 6.0,
            "bilateral_d": 5,
            "bilateral_sigma": 35,
            "high_boost": "1.8/-0.8 (sigma=1.5)",
        },
        "enabled_steps": {
            "msrcr": True,
            "clahe": True,
            "scurve": True,
            "bilateral_high_boost": True,
        },
        "steps_log": steps_log,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "deltas": deltas,
        "elapsed_ms": elapsed_ms,
    }


def process_background_classical(
    bgr_img: np.ndarray,
    mode: str = "bokeh",
) -> np.ndarray:
    """
    Klasik OpenCV tabanlı arka plan işleme (GrabCut + Morfoloji + Yumuşak Geçiş).

    Parameters
    ----------
    bgr_img : np.ndarray
        uint8 BGR görüntü matrisi.
    mode : str
        "bokeh" -> Arka planı GaussianBlur(25x25) ile bulanıklaştırır ve hafif soldurur (alpha=0.88).
        "white" -> Arka planı temiz stüdyo açık gri-beyaz (RGB 245, 245, 245) zeminle değiştirir.

    Returns
    -------
    np.ndarray
        Ön plan ve arka planı yumuşak alpha maskesiyle birleştirilmiş uint8 BGR görsel.
    """
    if bgr_img is None or not isinstance(bgr_img, np.ndarray) or bgr_img.size == 0:
        raise ValueError("Geçerli bir BGR görüntü matrisi bekleniyor.")

    bgr = cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2BGR) if bgr_img.ndim == 2 else bgr_img.copy()
    if mode not in ("bokeh", "white"):
        return bgr

    h, w = bgr.shape[:2]
    max_side = max(h, w)

    # Büyük fotoğraflarda GrabCut hızını korumak için yalnızca maske hesabı max 720px üzerinde yapılır
    if max_side > 720:
        scale = 720.0 / float(max_side)
        work_w = max(32, int(round(w * scale)))
        work_h = max(32, int(round(h * scale)))
        work_bgr = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_bgr = bgr
        work_h, work_w = h, w

    gc_mask = np.zeros((work_h, work_w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    margin_x = max(1, int(round(work_w * 0.06)))
    margin_y = max(1, int(round(work_h * 0.06)))
    rect_w = max(2, work_w - 2 * margin_x)
    rect_h = max(2, work_h - 2 * margin_y)
    rect = (margin_x, margin_y, rect_w, rect_h)

    try:
        cv2.grabCut(
            work_bgr,
            gc_mask,
            rect,
            bgd_model,
            fgd_model,
            iterCount=5,
            mode=cv2.GC_INIT_WITH_RECT,
        )
        fg_binary = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
    except cv2.error:
        fg_binary = np.zeros((work_h, work_w), dtype=np.uint8)

    # Güvenlik: aşırı homojen görüntülerde ön plan neredeyse boş dönerse merkez elips yedeği kullan
    if float(np.mean(fg_binary > 0)) < 0.02:
        fg_binary = np.zeros((work_h, work_w), dtype=np.uint8)
        cv2.ellipse(
            fg_binary,
            (work_w // 2, work_h // 2),
            (max(1, int(work_w * 0.40)), max(1, int(work_h * 0.40))),
            0,
            0,
            360,
            255,
            -1,
        )

    if (work_h, work_w) != (h, w):
        fg_binary = cv2.resize(fg_binary, (w, h), interpolation=cv2.INTER_LINEAR)
        _, fg_binary = cv2.threshold(fg_binary, 127, 255, cv2.THRESH_BINARY)

    # Morfolojik kapama ve açma (MORPH_ELLIPSE, 7x7)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_CLOSE, kernel)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, kernel)

    # Yumuşak geçiş (feathering: GaussianBlur 15x15)
    alpha = cv2.GaussianBlur(fg_clean, (15, 15), 0).astype(np.float32) / 255.0
    alpha_3ch = alpha[:, :, None]

    if mode == "bokeh":
        bg_blur = cv2.GaussianBlur(bgr, (25, 25), 0)
        background = cv2.convertScaleAbs(bg_blur, alpha=0.88, beta=0)
    else:
        background = np.full_like(bgr, 245, dtype=np.uint8)

    blended = alpha_3ch * bgr.astype(np.float32) + (1.0 - alpha_3ch) * background.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def apply_background_postprocess(
    orig_bgr: np.ndarray,
    enh_result: Dict[str, Any],
    bg_mode: str,
) -> Dict[str, Any]:
    """
    İyileştirilmiş sonuç sözlüğü üzerine klasik arka plan işlemini (`bokeh` veya `white`)
    uygular, metrikleri, deltaları, işlem günlüğünü ve toplam süreyi günceller.
    """
    if bg_mode not in ("bokeh", "white"):
        return enh_result

    t0 = time.perf_counter()
    processed_bgr = process_background_classical(enh_result["enhanced_image"], mode=bg_mode)
    bg_ms = (time.perf_counter() - t0) * 1000.0

    metrics_before = enh_result["metrics_before"]
    metrics_after = _compute_image_metrics(processed_bgr)
    deltas = {
        "brightness_pct": _pct_delta(metrics_before["brightness"], metrics_after["brightness"]),
        "rms_contrast_pct": _pct_delta(metrics_before["rms_contrast"], metrics_after["rms_contrast"]),
        "laplacian_sharpness_pct": _pct_delta(
            metrics_before["laplacian_sharpness"], metrics_after["laplacian_sharpness"]
        ),
        "shannon_entropy_pct": _pct_delta(
            metrics_before["shannon_entropy"], metrics_after["shannon_entropy"]
        ),
        "color_cast_pct": _pct_delta(metrics_before["color_cast"], metrics_after["color_cast"]),
        "brightness_diff": round(metrics_after["brightness"] - metrics_before["brightness"], 2),
        "rms_contrast_diff": round(metrics_after["rms_contrast"] - metrics_before["rms_contrast"], 2),
        "laplacian_diff": round(
            metrics_after["laplacian_sharpness"] - metrics_before["laplacian_sharpness"], 2
        ),
        "entropy_diff": round(
            metrics_after["shannon_entropy"] - metrics_before["shannon_entropy"], 4
        ),
    }

    steps_log = list(enh_result["steps_log"])
    next_idx = len(steps_log) + 1
    if bg_mode == "bokeh":
        steps_log.append({
            "step": f"{next_idx}. Arka Planı Yumuşat (Bokeh)",
            "applied": True,
            "params": "GrabCut(%6, iter=5) → MORPH_ELLIPSE(7×7) → Feather(15×15) → Blur(25×25, α=0.88)",
            "purpose": "Ön plandaki ürünü koruyarak dağınık arka planı optik bokeh etkisiyle yumuşatma",
        })
    else:
        steps_log.append({
            "step": f"{next_idx}. Stüdyo Beyaz Zemin",
            "applied": True,
            "params": "GrabCut(%6, iter=5) → MORPH_ELLIPSE(7×7) → Feather(15×15) → Zemin RGB(245,245,245)",
            "purpose": "Ürünü arka plandan ayırarak temiz stüdyo zeminine yerleştirme",
        })

    updated = dict(enh_result)
    updated["enhanced_image"] = processed_bgr
    updated["bg_mode"] = bg_mode
    updated["steps_log"] = steps_log
    updated["metrics_after"] = metrics_after
    updated["deltas"] = deltas
    updated["elapsed_ms"] = round(float(enh_result["elapsed_ms"]) + bg_ms, 2)
    return updated
