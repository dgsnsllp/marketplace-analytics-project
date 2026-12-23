"""
dip_core/enhancer.py — Adaptif Parametreli Saf Matris İyileştirme Boru Hattı
----------------------------------------------------------------------------
Yapay zeka veya derin öğrenme kullanmadan, yalnızca OpenCV ve NumPy matris
operatörleriyle çalışan, her görselin kendi piksel istatistiklerinden dinamik
parametre türeten 5 aşamalı iyileştirme motoru:

  1. Gray-World Beyaz Dengesi (Renk sıcaklığı sapması düzeltme)
  2. Otomatik Gamma Düzeltmesi — LUT: γ = ln(132/255) / ln(μ/255)
  3. Kenar Koruyucu Gürültü Temizleme (Adaptif Bilateral Filter)
  4. Adaptif Yerel Kontrast (CIE LAB L-Kanalında Dinamik clipLimit ∈ [1.5, 3.0] CLAHE)
  5. Detay Geri Kazanımı (Dinamik k ∈ [0.4, 1.4] Unsharp Masking)

Her adımın uygulanıp uygulanmadığı, tetikleyici eşik ve hesaplanan matematiksel
parametre şeffaf bir `pipeline_log` listesi olarak döndürülür.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dip_core.diagnostics import (
    COLOR_CAST_THRESHOLD,
    HIGH_BRIGHTNESS_THRESHOLD,
    LOW_BRIGHTNESS_THRESHOLD,
    NOISE_THRESHOLD,
    analyze_image_quality,
)


TARGET_MEAN_BRIGHTNESS: float = 132.0


def _apply_gray_world(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Gray-World varsayımıyla B, G, R kanallarının ortalamalarını ortak gri ortalamaya
    eşitler. Aşırı doygunluğu önlemek için kazanç katsayıları [0.65, 1.55] aralığında sınırlar.
    """
    img_f = img_bgr.astype(np.float64)
    mean_b = max(1.0, float(np.mean(img_f[:, :, 0])))
    mean_g = max(1.0, float(np.mean(img_f[:, :, 1])))
    mean_r = max(1.0, float(np.mean(img_f[:, :, 2])))
    gray_mean = (mean_b + mean_g + mean_r) / 3.0

    gain_b = float(np.clip(gray_mean / mean_b, 0.65, 1.55))
    gain_g = float(np.clip(gray_mean / mean_g, 0.65, 1.55))
    gain_r = float(np.clip(gray_mean / mean_r, 0.65, 1.55))

    out = np.empty_like(img_f)
    out[:, :, 0] = img_f[:, :, 0] * gain_b
    out[:, :, 1] = img_f[:, :, 1] * gain_g
    out[:, :, 2] = img_f[:, :, 2] * gain_r
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    return out_u8, {
        "gain_r": round(gain_r, 4),
        "gain_g": round(gain_g, 4),
        "gain_b": round(gain_b, 4),
        "gray_mean": round(gray_mean, 2),
    }


def _apply_auto_gamma(
    img_bgr: np.ndarray,
    current_mean: float,
    target_mean: float = TARGET_MEAN_BRIGHTNESS,
) -> Tuple[np.ndarray, float]:
    """
    Otomatik Gamma Düzeltmesi:
        γ = ln(μ_hedef / 255) / ln(μ / 255)
    256 elemanlı Look-Up Table (LUT) ile O(N) hızında uygulanır.
    """
    safe_mean = float(np.clip(current_mean, 8.0, 247.0))
    gamma = math.log(target_mean / 255.0) / math.log(safe_mean / 255.0)
    gamma = float(np.clip(gamma, 0.35, 2.50))

    indices = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.round((indices ** gamma) * 255.0), 0, 255).astype(np.uint8)
    out_u8 = cv2.LUT(img_bgr, lut)
    return out_u8, round(gamma, 4)


def _apply_adaptive_bilateral(img_bgr: np.ndarray, noise_level: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Kenarları koruyarak gürültüyü ve JPEG bloklamasını temizleyen adaptif Bilateral Filter."""
    d = 5
    sigma_color = round(float(np.clip(18.0 + noise_level * 12.0, 20.0, 65.0)), 1)
    sigma_space = round(float(np.clip(15.0 + noise_level * 8.0, 18.0, 55.0)), 1)
    out_u8 = cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return out_u8, {"d": d, "sigmaColor": sigma_color, "sigmaSpace": sigma_space}


def _apply_adaptive_clahe(img_bgr: np.ndarray, rms_contrast: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    CIE LAB renk uzayında yalnızca L (parlaklık) kanalına `rms_contrast` ile ters
    orantılı dinamik `clipLimit ∈ [1.5, 3.0]` ile CLAHE uygular (renk tonunu korur).
    """
    clip_limit = round(float(np.clip(3.0 - ((rms_contrast - 25.0) / 35.0) * 1.5, 1.5, 3.0)), 2)
    tile_grid = (8, 8)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    lab_merged = cv2.merge((l_eq, a_ch, b_ch))
    out_u8 = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)
    return out_u8, {"clipLimit": clip_limit, "tileGridSize": tile_grid}


def _apply_adaptive_unsharp(img_bgr: np.ndarray, laplacian_var: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Bulanıklık derecesine göre dinamik ağırlık katsayısı k ∈ [0.4, 1.4] ile
    Gaussian Unsharp Masking uygular:
        I_out = (1 + k) * I - k * GaussianBlur(I, sigma=1.5)
    """
    k = round(float(np.clip(1.4 - ((laplacian_var - 30.0) / 290.0) * 1.0, 0.4, 1.4)), 3)
    sigma = 1.5
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma)
    out_u8 = cv2.addWeighted(img_bgr, 1.0 + k, blurred, -k, 0)
    return out_u8, {"k": k, "sigma": sigma}


def adaptive_enhance(
    image: np.ndarray,
    diag_report: Optional[Dict[str, Any]] = None,
    force: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Teşhis raporuna göre görüntüyü adaptif 5 aşamalı saf DIP boru hattından geçirir.

    Parameters
    ----------
    image : np.ndarray
        OpenCV BGR görüntü matrisi.
    diag_report : dict, optional
        `analyze_image_quality(image)` çıktısı. Verilmezse içeride hesaplanır.
    force : bool
        True ise `OPTIMAL` görsellerde bile aşama eşiklerini değerlendirir (varsayılan False).

    Returns
    -------
    (enhanced_image, pipeline_log)
        İyileştirilmiş BGR görüntü ve her adımın şeffaf parametre günlüğü.
    """
    report = diag_report if diag_report is not None else analyze_image_quality(image)
    gate_status = report.get("gate_status", "NEEDS_ENHANCEMENT")
    pipeline_log: List[Dict[str, Any]] = []

    if gate_status == "REJECTED" and not force:
        pipeline_log.append(
            {
                "step": "0. Kalite Kapısı (Quality Gate)",
                "applied": False,
                "reason": report.get("gate_message", "Kurtarılamaz görsel reddedildi."),
                "params": {
                    "laplacian_var": report["laplacian_var"],
                    "mean_brightness": report["mean_brightness"],
                },
            }
        )
        return image.copy(), pipeline_log

    if gate_status == "OPTIMAL" and not force:
        pipeline_log.append(
            {
                "step": "0. Kalite Kapısı (Quality Gate)",
                "applied": False,
                "reason": "Görsel zaten OPTIMAL seviyede — gereksiz filtreleme atlandı.",
                "params": {"quality_score": report["quality_score"]},
            }
        )
        return image.copy(), pipeline_log

    working = image.copy()

    # ------------------------------------------------------------------
    # Adım 1: Gray-World Beyaz Dengesi
    # ------------------------------------------------------------------
    cur_diag = report
    if cur_diag["color_cast_score"] > COLOR_CAST_THRESHOLD:
        working, gw_params = _apply_gray_world(working)
        after_diag = analyze_image_quality(working)
        pipeline_log.append(
            {
                "step": "1. Gray-World Beyaz Dengesi",
                "applied": True,
                "reason": f"ΔE_ab={cur_diag['color_cast_score']:.2f} > {COLOR_CAST_THRESHOLD} ({cur_diag['color_cast_direction']})",
                "params": gw_params,
                "metric_shift": f"ΔE_ab: {cur_diag['color_cast_score']:.2f} → {after_diag['color_cast_score']:.2f}",
            }
        )
        cur_diag = after_diag
    else:
        pipeline_log.append(
            {
                "step": "1. Gray-World Beyaz Dengesi",
                "applied": False,
                "reason": f"Renk dengesi nötr (ΔE_ab={cur_diag['color_cast_score']:.2f} ≤ {COLOR_CAST_THRESHOLD})",
                "params": {},
            }
        )

    # ------------------------------------------------------------------
    # Adım 2: Otomatik Gamma Düzeltmesi (LUT)
    # ------------------------------------------------------------------
    mu = cur_diag["mean_brightness"]
    if mu < LOW_BRIGHTNESS_THRESHOLD or mu > HIGH_BRIGHTNESS_THRESHOLD:
        working, gamma_val = _apply_auto_gamma(working, mu, TARGET_MEAN_BRIGHTNESS)
        after_diag = analyze_image_quality(working)
        pipeline_log.append(
            {
                "step": "2. Otomatik Gamma Düzeltmesi (LUT)",
                "applied": True,
                "reason": f"μ={mu:.2f} ideal [{LOW_BRIGHTNESS_THRESHOLD:.0f}, {HIGH_BRIGHTNESS_THRESHOLD:.0f}] bandı dışında",
                "params": {
                    "gamma": gamma_val,
                    "mu_in": mu,
                    "mu_target": TARGET_MEAN_BRIGHTNESS,
                    "formula": "γ = ln(132/255) / ln(μ/255)",
                },
                "metric_shift": f"Parlaklık μ: {mu:.2f} → {after_diag['mean_brightness']:.2f}",
            }
        )
        cur_diag = after_diag
    else:
        pipeline_log.append(
            {
                "step": "2. Otomatik Gamma Düzeltmesi (LUT)",
                "applied": False,
                "reason": f"Pozlama dengeli (μ={mu:.2f})",
                "params": {},
            }
        )

    # ------------------------------------------------------------------
    # Adım 3: Kenar Koruyucu Gürültü Temizleme (Bilateral Filter)
    # ------------------------------------------------------------------
    noise_val = cur_diag["noise_level"]
    if noise_val > NOISE_THRESHOLD:
        working, bilat_params = _apply_adaptive_bilateral(working, noise_val)
        after_diag = analyze_image_quality(working)
        pipeline_log.append(
            {
                "step": "3. Bilateral Filter (Kenar Korumalı Gürültü Temizleme)",
                "applied": True,
                "reason": f"Gürültü/sıkıştırma MAD={noise_val:.2f} > {NOISE_THRESHOLD}",
                "params": bilat_params,
                "metric_shift": f"Gürültü MAD: {noise_val:.2f} → {after_diag['noise_level']:.2f}",
            }
        )
        cur_diag = after_diag
    else:
        pipeline_log.append(
            {
                "step": "3. Bilateral Filter (Kenar Korumalı Gürültü Temizleme)",
                "applied": False,
                "reason": f"Gürültü eşik altında (MAD={noise_val:.2f} ≤ {NOISE_THRESHOLD})",
                "params": {},
            }
        )

    # ------------------------------------------------------------------
    # Adım 4: Adaptif Yerel Kontrast (CIE LAB L-Kanalı CLAHE)
    # ------------------------------------------------------------------
    rms_val = cur_diag["rms_contrast"]
    if rms_val < 62.0:
        working, clahe_params = _apply_adaptive_clahe(working, rms_val)
        after_diag = analyze_image_quality(working)
        pipeline_log.append(
            {
                "step": "4. Adaptif Yerel Kontrast (LAB-L CLAHE)",
                "applied": True,
                "reason": f"Dinamik aralık güçlendirildi (RMS={rms_val:.2f} < 62.0)",
                "params": clahe_params,
                "metric_shift": f"RMS Kontrast: {rms_val:.2f} → {after_diag['rms_contrast']:.2f}",
            }
        )
        cur_diag = after_diag
    else:
        pipeline_log.append(
            {
                "step": "4. Adaptif Yerel Kontrast (LAB-L CLAHE)",
                "applied": False,
                "reason": f"Kontrast yeterli (RMS={rms_val:.2f} ≥ 62.0)",
                "params": {},
            }
        )

    # ------------------------------------------------------------------
    # Adım 5: Detay Geri Kazanımı (Adaptif Unsharp Masking)
    # ------------------------------------------------------------------
    lap_val = cur_diag["laplacian_var"]
    if lap_val < 320.0:
        working, usm_params = _apply_adaptive_unsharp(working, lap_val)
        after_diag = analyze_image_quality(working)
        pipeline_log.append(
            {
                "step": "5. Detay Geri Kazanımı (Unsharp Masking)",
                "applied": True,
                "reason": f"Kenar keskinliği geliştirildi (Laplacian={lap_val:.2f} < 320.0)",
                "params": usm_params,
                "metric_shift": f"Laplacian: {lap_val:.2f} → {after_diag['laplacian_var']:.2f}",
            }
        )
    else:
        pipeline_log.append(
            {
                "step": "5. Detay Geri Kazanımı (Unsharp Masking)",
                "applied": False,
                "reason": f"Netlik zaten yüksek (Laplacian={lap_val:.2f} ≥ 320.0)",
                "params": {},
            }
        )

    return working, pipeline_log
