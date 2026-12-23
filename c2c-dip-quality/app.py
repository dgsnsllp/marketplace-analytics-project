"""
app.py — C2C Görsel Kalite Denetim ve İyileştirme Platformu
-----------------------------------------------------------
OpenCV, NumPy, Pandas, Matplotlib, scikit-image, PyWavelets ve
Streamlit kullanılarak geliştirilmiştir.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from dip_core.report_generator import (
    bgr_to_png_bytes,
    generate_markdown_report,
    generate_single_image_html_report,
    plot_cluster_distribution_300dpi,
    plot_cluster_psnr_ssim_300dpi,
    plot_histogram_comparison,
)
from dip_core.rule_engine import (
    CLUSTER_PROFILES,
    FEATURE_LABELS_TR,
    apply_background_postprocess,
    apply_cluster_rule,
    apply_indoor_dramatic,
    assign_cluster,
    diagnose_image,
    extract_6_physical_features,
    load_cluster_rules,
)

# ---------------------------------------------------------------------------
# Sayfa Konfigürasyonu ve Sabit Yollar
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="C2C Görsel Kalite Denetim ve İyileştirme Platformu",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_ROOT = Path(__file__).resolve().parent
RULES_PATH = PROJECT_ROOT / "models" / "cluster_rules.json"
SUMMARY_CSV_PATH = PROJECT_ROOT / "experiments" / "cluster_benchmark_summary.csv"
ALGO4_CSV_PATH = PROJECT_ROOT / "experiments" / "cluster_4_algorithms_benchmark.csv"
DATASET_CSV_PATH = PROJECT_ROOT / "experiments" / "dataset_kynye_full.csv"


# ---------------------------------------------------------------------------
# Önbellekli Veri Yükleyiciler
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_rules_data() -> Dict[str, Any]:
    return load_cluster_rules(RULES_PATH)


@st.cache_data(show_spinner=False)
def get_optional_csv(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_benchmark_figures_bytes(rules_json_key: str) -> Dict[str, bytes]:
    """300 DPI yüksek çözünürlüklü benchmark grafiklerini bir kez üretip önbelleğe alır."""
    rules_data = get_rules_data()
    ds_df = get_optional_csv(str(DATASET_CSV_PATH))
    fig1, png1 = plot_cluster_psnr_ssim_300dpi(rules_data)
    plt.close(fig1)
    fig2, png2 = plot_cluster_distribution_300dpi(rules_data, ds_df)
    plt.close(fig2)
    return {"psnr_ssim_300dpi": png1, "cluster_dist_300dpi": png2}


def decode_uploaded_image(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Özel Platform Arayüz CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
  .block-container { padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1420px; }
  .hero-banner {
    background: linear-gradient(120deg, #0f172a 0%, #134e4a 60%, #0f766e 100%);
    color: #ffffff;
    padding: 1.25rem 1.6rem;
    border-radius: 14px;
    margin-bottom: 1.1rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
  }
  .hero-banner h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em; color: #ffffff; }
  .hero-banner p { margin: 0.35rem 0 0 0; font-size: 0.92rem; color: #ccfbf1; }
  .pill {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 700; margin-right: 6px;
  }
  .pill-teal { background: #ccfbf1; color: #115e59; }
  .pill-blue { background: #dbeafe; color: #1e40af; }
  .pill-amber { background: #fef3c7; color: #92400e; }
  .pill-red { background: #fee2e2; color: #991b1b; }
  .pill-green { background: #dcfce7; color: #166534; }
  .cluster-box {
    background: #f0fdfa; border: 1px solid #99f6e4; border-left: 5px solid #0f766e;
    border-radius: 10px; padding: 0.95rem 1.1rem; margin-bottom: 0.85rem;
  }
  .defect-item {
    border-radius: 8px; padding: 0.6rem 0.85rem; margin-bottom: 0.45rem;
    font-size: 0.88rem; border: 1px solid #e2e8f0;
  }
  .defect-critical { background: #fef2f2; border-left: 4px solid #dc2626; }
  .defect-warning  { background: #fffbeb; border-left: 4px solid #d97706; }
  .defect-info     { background: #eff6ff; border-left: 4px solid #2563eb; }
  .defect-ok       { background: #f0fdf4; border-left: 4px solid #16a34a; }
  .proof-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 0.85rem 1rem; text-align: center;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }
  .proof-lbl { font-size: 0.78rem; color: #64748b; font-weight: 600; text-transform: uppercase; }
  .proof-val { font-size: 1.48rem; font-weight: 800; color: #0f766e; margin-top: 0.2rem; }
  .proof-sub { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Oturum Durumu (Session State) İlklendirme
# ---------------------------------------------------------------------------
if "processed_history" not in st.session_state:
    st.session_state["processed_history"] = []
if "active_image_sig" not in st.session_state:
    st.session_state["active_image_sig"] = None
if "last_enhancement" not in st.session_state:
    st.session_state["last_enhancement"] = None
if "logged_eval_keys" not in st.session_state:
    st.session_state["logged_eval_keys"] = set()


# ---------------------------------------------------------------------------
# Üst Başlık
# ---------------------------------------------------------------------------
rules_data = get_rules_data()
summary_df = get_optional_csv(str(SUMMARY_CSV_PATH))
algo4_df = get_optional_csv(str(ALGO4_CSV_PATH))
dataset_df = get_optional_csv(str(DATASET_CSV_PATH))

st.markdown(
    """
<div class="hero-banner">
  <h1>C2C Görsel Kalite Denetim ve İyileştirme Platformu</h1>
  <p>OpenCV, NumPy, PyWavelets ve scikit-image tabanlı fiziksel öznitelik çıkarımı, küme-uyarlamalı kural motoru ve canlı performans analizi</p>
</div>
""",
    unsafe_allow_html=True,
)

tab_studio, tab_analysis = st.tabs(
    [
        "🔬 Ekran 1: Canlı Görsel İyileştirme ve Teşhis Stüdyosu",
        "📊 Ekran 2: Toplu İşlem Özeti ve Teknik Analiz Merkezi",
    ]
)


# ===========================================================================
# EKRAN 1: CANLI GÖRSEL İYİLEŞTİRME VE TEŞHİS STÜDYOSU
# ===========================================================================
with tab_studio:
    st.subheader("1. Ürün Fotoğrafı Yükleme")

    orig_bgr: Optional[np.ndarray] = None
    active_filename: str = ""
    image_sig: str = ""

    uploaded = st.file_uploader(
        "Ürün fotoğrafınızı yükleyin (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="c2c_uploader",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        orig_bgr = decode_uploaded_image(raw_bytes)
        active_filename = uploaded.name
        image_sig = f"upload:{uploaded.name}:{hashlib.md5(raw_bytes).hexdigest()[:10]}"

    if orig_bgr is None:
        st.info("Başlamak için yukarıdan bilgisayarınızdaki bir ürün fotoğrafını yükleyin (JPG, PNG, WEBP).")
    else:
        # 6 Fiziksel Öznitelik, Küme Ataması ve Kusur Teşhis Röntgeni
        features = extract_6_physical_features(orig_bgr)
        cluster_info = assign_cluster(features, rules_data)
        diag_info = diagnose_image(orig_bgr)
        cid = cluster_info["cluster_id"]
        champ = cluster_info["best_params"]

        # Yeni görsel seçildiğinde slider'ları atanan kümenin şampiyon reçetesine sıfırla
        if st.session_state["active_image_sig"] != image_sig:
            st.session_state["active_image_sig"] = image_sig
            st.session_state["last_enhancement"] = None
            st.session_state["param_bilateral_d"] = int(champ["bilateral_d"])
            st.session_state["param_wb_alpha"] = float(champ["wb_alpha"])
            st.session_state["param_gamma_target"] = int(champ["gamma_target"])
            st.session_state["param_clahe_clip"] = float(champ["clahe_clip"])
            st.session_state["param_unsharp_k"] = float(champ["unsharp_k"])
            st.session_state["step_bilateral"] = True
            st.session_state["step_wb"] = True
            st.session_state["step_gamma"] = True
            st.session_state["step_clahe"] = True
            st.session_state["step_unsharp"] = True

        st.divider()
        st.subheader("2. Fiziksel Künye & Kusur Teşhis Röntgeni")

        col_prof, col_xray = st.columns([1.05, 1.0], gap="large")

        with col_prof:
            st.markdown(
                f"""
            <div class="cluster-box">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                <span style="font-size:1.12rem; font-weight:800; color:#0f766e;">
                  Atanan Fiziksel Küme: {cluster_info['cluster_label']} — {cluster_info['profile_short_name']}
                </span>
                <span class="pill pill-teal">Öklid Uzaklık: {cluster_info['euclidean_distance']:.3f}</span>
              </div>
              <div style="font-size:0.87rem; color:#1e293b; margin-top:0.45rem;">
                {cluster_info['profile_description']}
              </div>
              <div style="font-size:0.81rem; color:#475569; margin-top:0.4rem;">
                Referans ({cluster_info['cluster_stats']['total_images_in_cluster']} görsel):
                PSNR <strong>{cluster_info['cluster_stats']['baseline_psnr']:.2f} → {cluster_info['cluster_stats']['enhanced_psnr']:.2f} dB</strong> |
                SSIM <strong>{cluster_info['cluster_stats']['baseline_ssim']:.4f} → {cluster_info['cluster_stats']['enhanced_ssim']:.4f}</strong>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            # 6 Fiziksel Öznitelik Tablosu
            c_means = cluster_info["cluster_stats"]["physical_profile_means"]
            feat_rows = []
            for key in rules_data["feature_names"]:
                feat_rows.append(
                    {
                        "Fiziksel Öznitelik": FEATURE_LABELS_TR.get(key, key),
                        "Görsel Değeri": round(float(features[key]), 4),
                        "Küme Ortalaması": round(float(c_means[key]), 4),
                        "Z-Skor (σ)": round(float(cluster_info["z_scores"][key]), 2),
                    }
                )
            st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True)

            with st.expander("Tüm Küme Merkezlerine Öklid Uzaklıkları (Cluster 0–4)"):
                dist_df = pd.DataFrame(
                    [
                        {
                            "Küme": k,
                            "Profil": CLUSTER_PROFILES[i]["short_name"],
                            "Öklid Uzaklık": v,
                            "Durum": "✓ Seçilen" if i == cid else "",
                        }
                        for i, (k, v) in enumerate(cluster_info["all_distances"].items())
                    ]
                )
                st.dataframe(dist_df, width="stretch", hide_index=True)

        with col_xray:
            gate = diag_info["gate_status"]
            gate_pill = {
                "OPTIMAL": ("pill-green", "OPTIMAL"),
                "NEEDS_ENHANCEMENT": ("pill-amber", "İYİLEŞTİRME ÖNERİLİR"),
                "REJECTED": ("pill-red", "KRİTİK / DÜŞÜK KALİTE"),
            }.get(gate, ("pill-blue", gate))

            h_px, w_px = orig_bgr.shape[:2]
            st.markdown(
                f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.65rem; flex-wrap:wrap; gap:6px;">
              <div>
                <span class="pill {gate_pill[0]}">Kalite Kapısı: {gate_pill[1]}</span>
                <span class="pill pill-blue">İlan Skoru: {diag_info['quality_score']:.1f} / 100</span>
              </div>
              <span style="font-size:0.82rem; color:#64748b;">Çözünürlük: {w_px} × {h_px} px</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            for chk in diag_info["diagnostic_checks"]:
                css_cls = f"defect-{chk['severity']}"
                icon = "🚨" if chk["severity"] == "critical" else ("⚠️" if chk["severity"] == "warning" else ("ℹ️" if chk["severity"] == "info" else "✅"))
                st.markdown(
                    f"""
                <div class="defect-item {css_cls}">
                  <div style="display:flex; justify-content:space-between; gap:8px;">
                    <strong>{icon} {chk['title']}</strong>
                    <span style="font-family:monospace; font-size:0.8rem; color:#334155;">{chk['threshold_str']}</span>
                  </div>
                  <div style="font-family:monospace; font-size:0.82rem; color:#0f172a; margin-top:2px;">{chk['value_str']}</div>
                  <div style="font-size:0.81rem; color:#475569; margin-top:2px;">{chk['detail']}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with st.expander("Girdi Görseli Önizleme"):
                st.image(
                    cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Yüklenen Girdi: {active_filename}",
                    width="stretch",
                )

        # -------------------------------------------------------------------
        # 3. İyileştirme Modu, Arka Plan İşlemi ve Parametre Kontrol Paneli
        # -------------------------------------------------------------------
        st.divider()
        st.subheader("3. İyileştirme Modu, Arka Plan İşlemi ve Parametre Kontrolü")

        MODE_PROTECT = "Koruma Modu (Yüksek PSNR/SSIM)"
        MODE_DRAMATIC = "Canlı İyileştirme Modu (MSRCR + CLAHE + S-Curve + High-Boost)"
        BG_OPTIONS = [
            "Kapalı (Orijinal)",
            "Arka Planı Yumuşat (Bokeh)",
            "Stüdyo Beyaz Zemin",
        ]
        BG_MODE_MAP = {
            "Kapalı (Orijinal)": "none",
            "Arka Planı Yumuşat (Bokeh)": "bokeh",
            "Stüdyo Beyaz Zemin": "white",
        }

        mode_col, bg_col = st.columns([1.35, 1.0], gap="large")
        with mode_col:
            selected_mode = st.radio(
                "İyileştirme Modu",
                options=[MODE_PROTECT, MODE_DRAMATIC],
                horizontal=True,
                key="enhancement_mode",
            )
        with bg_col:
            selected_bg_label = st.radio(
                "Arka Plan İşlemi",
                options=BG_OPTIONS,
                horizontal=True,
                key="background_mode",
            )
        selected_bg_code = BG_MODE_MAP[selected_bg_label]

        if selected_mode == MODE_PROTECT:
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.checkbox("1. Bilateral Filtre", key="step_bilateral")
                bilateral_d = st.select_slider(
                    "Çekirdek Çapı (d)",
                    options=[3, 5, 7, 9],
                    key="param_bilateral_d",
                    disabled=not st.session_state["step_bilateral"],
                )
            with c2:
                st.checkbox("2. Gray-World WB", key="step_wb")
                wb_alpha = st.slider(
                    "Beyaz Dengesi (wb_alpha)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="param_wb_alpha",
                    disabled=not st.session_state["step_wb"],
                )
            with c3:
                st.checkbox("3. LAB Gamma", key="step_gamma")
                gamma_target = st.slider(
                    "Hedef Parlaklık (L)",
                    min_value=100,
                    max_value=165,
                    step=2,
                    key="param_gamma_target",
                    disabled=not st.session_state["step_gamma"],
                )
            with c4:
                st.checkbox("4. LAB-CLAHE", key="step_clahe")
                clahe_clip = st.slider(
                    "CLAHE clipLimit",
                    min_value=0.6,
                    max_value=3.5,
                    step=0.1,
                    key="param_clahe_clip",
                    disabled=not st.session_state["step_clahe"],
                )
            with c5:
                st.checkbox("5. Kenar Pekiştirme", key="step_unsharp")
                unsharp_k = st.slider(
                    "Unsharp Katsayısı (k)",
                    min_value=0.0,
                    max_value=1.5,
                    step=0.05,
                    key="param_unsharp_k",
                    disabled=not st.session_state["step_unsharp"],
                )

            custom_params = {
                "bilateral_d": int(bilateral_d),
                "wb_alpha": float(wb_alpha),
                "gamma_target": int(gamma_target),
                "clahe_clip": float(clahe_clip),
                "unsharp_k": float(unsharp_k),
            }
            enabled_steps = {
                "bilateral": bool(st.session_state["step_bilateral"]),
                "white_balance": bool(st.session_state["step_wb"]),
                "gamma": bool(st.session_state["step_gamma"]),
                "clahe": bool(st.session_state["step_clahe"]),
                "unsharp": bool(st.session_state["step_unsharp"]),
            }

            btn_apply_col, btn_reset_col, _ = st.columns([1.3, 1.1, 2.2])
            with btn_apply_col:
                run_clicked = st.button("✨ İyileştirmeyi Uygula", type="primary", width="stretch")
            with btn_reset_col:
                if st.button("↺ Küme Reçetesine Sıfırla", width="stretch"):
                    st.session_state["param_bilateral_d"] = int(champ["bilateral_d"])
                    st.session_state["param_wb_alpha"] = float(champ["wb_alpha"])
                    st.session_state["param_gamma_target"] = int(champ["gamma_target"])
                    st.session_state["param_clahe_clip"] = float(champ["clahe_clip"])
                    st.session_state["param_unsharp_k"] = float(champ["unsharp_k"])
                    st.session_state["step_bilateral"] = True
                    st.session_state["step_wb"] = True
                    st.session_state["step_gamma"] = True
                    st.session_state["step_clahe"] = True
                    st.session_state["step_unsharp"] = True
                    st.rerun()

            eval_key = (
                image_sig,
                selected_mode,
                selected_bg_code,
                tuple(sorted(custom_params.items())),
                tuple(sorted(enabled_steps.items())),
            )
        else:
            st.markdown(
                """
            <div class="cluster-box">
              <strong>Aktif Boru Hattı:</strong>
              Multi-Scale Retinex (σ=[15, 80, 250], %1–%99 kırpma, 0.35/0.65 harman) →
              LAB-CLAHE (clipLimit=2.5, 8×8) →
              Yumuşak S-Curve (sigmoid k=6.0, %50/%50) →
              Bilateral (d=5, σ=35) + High-Boost (1.8 / -0.8, σ=1.5)
            </div>
            """,
                unsafe_allow_html=True,
            )
            run_clicked = st.button("✨ Canlı İyileştirmeyi Yenile", type="primary")
            eval_key = (image_sig, selected_mode, selected_bg_code)

        # Mod, arka plan veya parametre değiştiğinde anlık hesapla
        cached_enh = st.session_state.get("last_enhancement")
        needs_eval = run_clicked or cached_enh is None or cached_enh.get("eval_key") != eval_key

        if needs_eval:
            if selected_mode == MODE_PROTECT:
                res = apply_cluster_rule(
                    orig_bgr,
                    params=custom_params,
                    cluster_id=cid,
                    enabled_steps=enabled_steps,
                    rules_data=rules_data,
                )
            else:
                res = apply_indoor_dramatic(orig_bgr, cluster_id=cid)

            if selected_bg_code in ("bokeh", "white"):
                res = apply_background_postprocess(orig_bgr, res, selected_bg_code)

            st.session_state["last_enhancement"] = {
                "eval_key": eval_key,
                "image_sig": image_sig,
                "mode": selected_mode,
                "bg_code": selected_bg_code,
                "bg_label": selected_bg_label,
                "filename": active_filename,
                "orig_bgr": orig_bgr,
                "features": features,
                "cluster_info": cluster_info,
                "diag_info": diag_info,
                "result": res,
            }

            history_key = (image_sig, selected_mode, selected_bg_code)
            if run_clicked or history_key not in st.session_state["logged_eval_keys"]:
                st.session_state["logged_eval_keys"].add(history_key)
                st.session_state["processed_history"].append(
                    {
                        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                        "filename": active_filename,
                        "mode": "Koruma" if selected_mode == MODE_PROTECT else "Canlı İyileştirme",
                        "arka_plan": selected_bg_label,
                        "cluster_id": cid,
                        "cluster_profile": cluster_info["profile_short_name"],
                        "quality_score": diag_info["quality_score"],
                        "brightness_in": res["metrics_before"]["brightness"],
                        "brightness_out": res["metrics_after"]["brightness"],
                        "laplacian_pct": res["deltas"]["laplacian_sharpness_pct"],
                        "contrast_pct": res["deltas"]["rms_contrast_pct"],
                        "entropy_pct": res["deltas"]["shannon_entropy_pct"],
                        "elapsed_ms": res["elapsed_ms"],
                    }
                )

        # -------------------------------------------------------------------
        # 4. Sonuç & Doğrulama Bölümü
        # -------------------------------------------------------------------
        last_enh = st.session_state.get("last_enhancement")
        if last_enh is not None and last_enh["image_sig"] == image_sig:
            res = last_enh["result"]
            enh_bgr = res["enhanced_image"]
            mb = res["metrics_before"]
            ma = res["metrics_after"]
            dl = res["deltas"]
            bg_code_active = last_enh.get("bg_code", "none")
            bg_tag = "" if bg_code_active == "none" else f" + {last_enh.get('bg_label', '')}"
            active_mode_short = (
                f"{cluster_info['cluster_label']} — Koruma Modu{bg_tag}"
                if last_enh["mode"] == MODE_PROTECT
                else f"Canlı İyileştirme Modu (MSRCR){bg_tag}"
            )
            bg_slug = "" if bg_code_active == "none" else f"_{bg_code_active}"
            mode_slug = (
                f"cluster{cid}_koruma{bg_slug}"
                if last_enh["mode"] == MODE_PROTECT
                else f"canli_msrcr{bg_slug}"
            )

            st.divider()
            st.subheader("4. Sonuç Karşılaştırması ve Sayısal Doğrulama")

            img_left, img_right = st.columns(2, gap="medium")
            with img_left:
                st.image(
                    cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Orijinal Girdi — Parlaklık: {mb['brightness']} | Kontrast: {mb['rms_contrast']} | Netlik: {mb['laplacian_sharpness']}",
                    width="stretch",
                )
            with img_right:
                st.image(
                    cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"İyileştirilmiş Çıktı ({active_mode_short}) — Parlaklık: {ma['brightness']} | Kontrast: {ma['rms_contrast']} | Netlik: {ma['laplacian_sharpness']}",
                    width="stretch",
                )

            # İyileştirme Kanıt Kartları
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f"""<div class="proof-card">
                    <div class="proof-lbl">Laplacian Netlik Değişimi</div>
                    <div class="proof-val">{dl['laplacian_sharpness_pct']:+.2f}%</div>
                    <div class="proof-sub">{mb['laplacian_sharpness']:.1f} → {ma['laplacian_sharpness']:.1f}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""<div class="proof-card">
                    <div class="proof-lbl">RMS Kontrast Değişimi</div>
                    <div class="proof-val">{dl['rms_contrast_pct']:+.2f}%</div>
                    <div class="proof-sub">{mb['rms_contrast']:.1f} → {ma['rms_contrast']:.1f}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""<div class="proof-card">
                    <div class="proof-lbl">Shannon Entropi Değişimi</div>
                    <div class="proof-val">{dl['shannon_entropy_pct']:+.2f}%</div>
                    <div class="proof-sub">{mb['shannon_entropy']:.3f} → {ma['shannon_entropy']:.3f} bit</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""<div class="proof-card">
                    <div class="proof-lbl">CPU İşlem Süresi</div>
                    <div class="proof-val">{res['elapsed_ms']:.1f} ms</div>
                    <div class="proof-sub">Renk Sapması: {mb['color_cast']:.1f} → {ma['color_cast']:.1f}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

            # RGB / Luminance Histogram Karşılaştırması
            hist_fig = plot_histogram_comparison(orig_bgr, enh_bgr)
            st.pyplot(hist_fig, width="stretch")
            plt.close(hist_fig)

            # Boru Hattı Adım Günlüğü & Öncesi/Sonrası Detay
            log_col, tbl_col = st.columns([1.3, 1.0], gap="medium")
            with log_col:
                st.markdown("**Uygulanan İşlem Adımları**")
                step_df = pd.DataFrame(
                    [
                        {
                            "Adım": s["step"],
                            "Durum": "✓ Uygulandı" if s["applied"] else "Atlandı",
                            "Parametreler": s["params"],
                        }
                        for s in res["steps_log"]
                    ]
                )
                st.dataframe(step_df, width="stretch", hide_index=True)

            with tbl_col:
                st.markdown("**Öncesi / Sonrası Metrik Özeti**")
                metric_df = pd.DataFrame(
                    [
                        {"Metrik": "Parlaklık (μ)", "Önce": mb["brightness"], "Sonra": ma["brightness"], "Değişim": f"{dl['brightness_pct']:+.2f}%"},
                        {"Metrik": "RMS Kontrast (σ)", "Önce": mb["rms_contrast"], "Sonra": ma["rms_contrast"], "Değişim": f"{dl['rms_contrast_pct']:+.2f}%"},
                        {"Metrik": "Laplacian Netlik", "Önce": mb["laplacian_sharpness"], "Sonra": ma["laplacian_sharpness"], "Değişim": f"{dl['laplacian_sharpness_pct']:+.2f}%"},
                        {"Metrik": "Shannon Entropi", "Önce": mb["shannon_entropy"], "Sonra": ma["shannon_entropy"], "Değişim": f"{dl['shannon_entropy_pct']:+.2f}%"},
                        {"Metrik": "Renk Sapması (ΔE)", "Önce": mb["color_cast"], "Sonra": ma["color_cast"], "Değişim": f"{dl['color_cast_pct']:+.2f}%"},
                    ]
                )
                st.dataframe(metric_df, width="stretch", hide_index=True)

            # İndirme Butonları
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            dl_c1, dl_c2, _ = st.columns([1.3, 1.6, 1.4])
            png_bytes = bgr_to_png_bytes(enh_bgr)
            html_report = generate_single_image_html_report(
                filename=active_filename,
                orig_bgr=orig_bgr,
                enh_bgr=enh_bgr,
                features=features,
                cluster_info=cluster_info,
                diag_info=diag_info,
                result=res,
            )
            stem = Path(active_filename).stem
            with dl_c1:
                st.download_button(
                    label="⬇️ İyileştirilmiş Görseli İndir (PNG)",
                    data=png_bytes,
                    file_name=f"{stem}_{mode_slug}_enhanced.png",
                    mime="image/png",
                    type="primary",
                    width="stretch",
                )
            with dl_c2:
                st.download_button(
                    label="📄 Bu Görselin Teknik Denetim Raporunu İndir (HTML)",
                    data=html_report.encode("utf-8"),
                    file_name=f"{stem}_{mode_slug}_teknik_rapor.html",
                    mime="text/html",
                    width="stretch",
                )


# ===========================================================================
# EKRAN 2: TOPLU İŞLEM ÖZETİ VE TEKNİK ANALİZ MERKEZİ
# ===========================================================================
with tab_analysis:
    st.subheader("1. Canlı Oturum Performans Sayaçları")
    history: List[Dict[str, Any]] = st.session_state["processed_history"]

    s1, s2, s3, s4 = st.columns(4)
    if history:
        total_proc = len(history)
        avg_sharp = float(np.mean([h["laplacian_pct"] for h in history]))
        avg_cont = float(np.mean([h["contrast_pct"] for h in history]))
        avg_ms = float(np.mean([h["elapsed_ms"] for h in history]))
    else:
        total_proc, avg_sharp, avg_cont, avg_ms = 0, 0.0, 0.0, 0.0

    s1.metric("Toplam İşlenen Görsel", f"{total_proc}")
    s2.metric("Ortalama Netlik Kazancı", f"{avg_sharp:+.2f}%")
    s3.metric("Ortalama Kontrast Artışı", f"{avg_cont:+.2f}%")
    s4.metric("Ortalama İşlem Süresi", f"{avg_ms:.1f} ms")

    if history:
        hist_df = pd.DataFrame(history)
        st.dataframe(hist_df, width="stretch", hide_index=True)
        hc1, hc2, _ = st.columns([1.2, 1.2, 2.5])
        with hc1:
            st.download_button(
                "⬇️ Oturum Geçmişini İndir (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="c2c_dip_oturum_gecmisi.csv",
                mime="text/csv",
                width="stretch",
            )
        with hc2:
            if st.button("🗑️ Oturum Geçmişini Temizle", width="stretch"):
                st.session_state["processed_history"] = []
                st.session_state["logged_eval_keys"] = set()
                st.rerun()
    else:
        st.info(
            "Bu oturumda henüz bir görsel işlenmedi. Ekran 1'de en az bir görsele "
            "'İyileştirmeyi Uygula' dediğinizde oturum sayaçları otomatik olarak güncellenir."
        )

    # -----------------------------------------------------------------------
    # 2. 2.500 Görsellik Benchmark Özeti
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("2. 2.500 Çok-Kategorili Ürün Görseli — Benchmark Özeti")

    rules = rules_data["rules"]
    cids = sorted(int(k) for k in rules.keys())
    total_n = int(rules_data["total_dataset_size"])
    w_psnr_gain = sum(
        (rules[str(c)]["enhanced_psnr"] - rules[str(c)]["baseline_psnr"])
        * rules[str(c)]["total_images_in_cluster"]
        for c in cids
    ) / total_n
    w_ssim_gain = sum(
        (rules[str(c)]["enhanced_ssim"] - rules[str(c)]["baseline_ssim"])
        * rules[str(c)]["total_images_in_cluster"]
        for c in cids
    ) / total_n

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Toplam Deney Veri Kümesi", f"{total_n:,} görsel")
    m2.metric("Fiziksel Küme Sayısı (K)", f"{rules_data['k_clusters']} (Silhouette: {rules_data['silhouette_score']})")
    m3.metric("Ağırlıklı Ort. PSNR Kazancı", f"+{w_psnr_gain:.2f} dB")
    m4.metric("Ağırlıklı Ort. SSIM Kazancı", f"+{w_ssim_gain:.4f}")

    # Küme performans ve profil tablosu
    cluster_rows = []
    for c in cids:
        r = rules[str(c)]
        p = r["best_params"]
        pm = r["physical_profile_means"]
        cluster_rows.append(
            {
                "Küme": f"Cluster {c}",
                "Fiziksel Profil": CLUSTER_PROFILES[c]["short_name"],
                "Görsel Sayısı": r["total_images_in_cluster"],
                "Pay (%)": round(r["total_images_in_cluster"] / total_n * 100.0, 1),
                "Şampiyon Reçete": (
                    f"wb={p['wb_alpha']}, γ={p['gamma_target']}, d={p['bilateral_d']}, "
                    f"clahe={p['clahe_clip']}, k={p['unsharp_k']}"
                ),
                "PSNR (Bozuk → İyi)": f"{r['baseline_psnr']:.2f} → {r['enhanced_psnr']:.2f} dB",
                "ΔPSNR (dB)": round(r["enhanced_psnr"] - r["baseline_psnr"], 2),
                "SSIM (Bozuk → İyi)": f"{r['baseline_ssim']:.4f} → {r['enhanced_ssim']:.4f}",
                "ΔSSIM": round(r["enhanced_ssim"] - r["baseline_ssim"], 4),
                "Karanlık Oranı": pm["dark_ratio"],
                "Mikro Doku": pm["micro_texture"],
            }
        )
    st.dataframe(pd.DataFrame(cluster_rows), width="stretch", hide_index=True)

    if summary_df is not None:
        with st.expander("Ham Colab Özet Tablosu (`experiments/cluster_benchmark_summary.csv`)"):
            st.dataframe(summary_df, width="stretch", hide_index=True)

    if algo4_df is not None:
        with st.expander("4 Algoritma Kıyaslama Tablosu (`experiments/cluster_4_algorithms_benchmark.csv`)"):
            st.dataframe(algo4_df, width="stretch", hide_index=True)

    if dataset_df is not None:
        with st.expander(f"Veri Kümesi Kaynak ve Kategori Dağılımı (`experiments/dataset_kynye_full.csv` — {len(dataset_df):,} kayıt)"):
            ds_c1, ds_c2 = st.columns(2)
            with ds_c1:
                src_tbl = dataset_df["source"].value_counts().reset_index()
                src_tbl.columns = ["Veri Kaynağı", "Görsel Sayısı"]
                st.dataframe(src_tbl, width="stretch", hide_index=True)
            with ds_c2:
                lbl_tbl = dataset_df["raw_label"].value_counts().head(12).reset_index()
                lbl_tbl.columns = ["En Sık 12 Kategori", "Görsel Sayısı"]
                st.dataframe(lbl_tbl, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # 3. 300 DPI Yüksek Çözünürlüklü Benchmark Grafikleri
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("3. Yüksek Çözünürlüklü Benchmark Grafikleri (300 DPI)")

    bench_figs = get_benchmark_figures_bytes(f"{rules_data['total_dataset_size']}_{rules_data['silhouette_score']}")

    fg1, fg2 = st.columns(2, gap="large")
    with fg1:
        st.markdown("**Grafik 1: Küme Bazlı PSNR & SSIM Performans Karşılaştırması (300 DPI)**")
        st.image(bench_figs["psnr_ssim_300dpi"], width="stretch")
        st.download_button(
            "⬇️ Grafik 1 Dışa Aktar (300 DPI PNG)",
            data=bench_figs["psnr_ssim_300dpi"],
            file_name="grafik1_kume_psnr_ssim_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with fg2:
        st.markdown("**Grafik 2: 2.500 Görsellik Küme Dağılımı ve Veri Kaynağı Bileşimi (300 DPI)**")
        st.image(bench_figs["cluster_dist_300dpi"], width="stretch")
        st.download_button(
            "⬇️ Grafik 2 Dışa Aktar (300 DPI PNG)",
            data=bench_figs["cluster_dist_300dpi"],
            file_name="grafik2_kume_dagilimi_300dpi.png",
            mime="image/png",
            width="stretch",
        )

    # -----------------------------------------------------------------------
    # 4. Teknik Performans Raporu ve Dışa Aktarım
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("4. Teknik Performans Raporu ve Dışa Aktarım")

    md_report = generate_markdown_report(rules_data, session_history=history)
    bench_export_df = pd.DataFrame(cluster_rows)

    out_tab_md, out_tab_export = st.tabs(
        ["📝 Teknik Performans Raporu", "📦 Benchmark Özeti Dışa Aktarımı"]
    )

    with out_tab_md:
        st.markdown(md_report)
        with st.expander("Ham Markdown Metnini Görüntüle / Kopyala"):
            st.code(md_report, language="markdown")
        st.download_button(
            "⬇️ Teknik Performans Raporunu İndir (.md)",
            data=md_report.encode("utf-8"),
            file_name="c2c_dip_teknik_performans_raporu.md",
            mime="text/markdown",
        )

    with out_tab_export:
        ex_c1, ex_c2 = st.columns(2)
        with ex_c1:
            st.download_button(
                "⬇️ Benchmark Özetini Dışa Aktar (CSV)",
                data=bench_export_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="c2c_dip_benchmark_ozeti.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        with ex_c2:
            st.download_button(
                "⬇️ Küme Kural Setini Dışa Aktar (JSON)",
                data=json.dumps(rules_data, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="cluster_rules.json",
                mime="application/json",
                width="stretch",
            )
        with st.expander("Aktif Küme Kural Seti Önizlemesi (`models/cluster_rules.json`)"):
            st.code(json.dumps(rules_data["rules"], ensure_ascii=False, indent=2), language="json")
