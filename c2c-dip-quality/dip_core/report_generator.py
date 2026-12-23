"""
dip_core/report_generator.py — Teknik Denetim ve Performans Raporu Üretici
--------------------------------------------------------------------------
Yapay zeka / derin öğrenme içermez. Yalnızca OpenCV, NumPy, Pandas ve Matplotlib
kullanarak:
  1. Tek görsel için kendi kendine yeten (base64 gömülü) HTML Teknik Denetim Raporu
  2. Orijinal vs. İyileştirilmiş RGB + Luminance Histogram Karşılaştırma Grafiği
  3. 2.500 Görsellik Benchmark Bulguları için:
     - 300 DPI PSNR & SSIM Küme Performans Çubuk Grafiği
     - 300 DPI Küme Dağılımı & Fiziksel Profil Grafiği
     - Teknik Performans Raporu (Markdown)
üretir.
"""

from __future__ import annotations

import base64
import datetime
import html
import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dip_core.rule_engine import CLUSTER_PROFILES, FEATURE_LABELS_TR


def _bgr_to_base64_png(bgr: np.ndarray, max_width: int = 560) -> str:
    """BGR görüntüyü HTML rapor içine gömülecek base64 PNG metnine dönüştürür."""
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def bgr_to_png_bytes(bgr: np.ndarray) -> bytes:
    """Tam çözünürlüklü BGR görüntüyü indirilebilir PNG baytlarına çevirir."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Görüntü PNG formatına dönüştürülemedi.")
    return buf.tobytes()


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    """Matplotlib figürünü belirtilen DPI değerinde PNG bayt olarak dışa aktarır."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.getvalue()


def plot_histogram_comparison(orig_bgr: np.ndarray, enh_bgr: np.ndarray) -> plt.Figure:
    """
    Orijinal ve iyileştirilmiş görüntülerin RGB kanalları ile Luminance (L)
    histogram dağılımlarını yan yana karşılaştıran Matplotlib figürü üretir.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    bins = np.arange(256)
    panels = [
        (axes[0], orig_bgr, "Orijinal Girdi — RGB & Luminance Histogramı"),
        (axes[1], enh_bgr, "İyileştirilmiş Çıktı — RGB & Luminance Histogramı"),
    ]

    for ax, img, title in panels:
        ax.set_facecolor("#F8FAFC")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for ch_idx, (color, label) in enumerate([("#2563EB", "Mavi (B)"), ("#16A34A", "Yeşil (G)"), ("#DC2626", "Kırmızı (R)")]):
            hist = cv2.calcHist([img], [ch_idx], None, [256], [0, 256]).ravel()
            hist_norm = hist / (hist.sum() + 1e-9) * 100.0
            ax.plot(bins, hist_norm, color=color, linewidth=1.25, alpha=0.82, label=label)

        lum_hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        lum_norm = lum_hist / (lum_hist.sum() + 1e-9) * 100.0
        ax.fill_between(bins, lum_norm, color="#0F172A", alpha=0.14)
        ax.plot(bins, lum_norm, color="#0F172A", linewidth=1.7, linestyle="--", label="Luminance (Y)")

        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Piksel Yoğunluğu (0 – 255)", fontsize=9, color="#334155")
        ax.set_ylabel("Piksel Yüzdesi (%)", fontsize=9, color="#334155")
        ax.set_xlim(0, 255)
        ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
        ax.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", framealpha=0.9, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def plot_cluster_psnr_ssim_300dpi(rules_data: Dict[str, Any]) -> Tuple[plt.Figure, bytes]:
    """
    2.500 görsellik benchmark deneyindeki 5 fiziksel kümenin Önce/Sonra PSNR (dB) ve
    SSIM performanslarını gösteren 300 DPI yüksek çözünürlüklü çubuk grafiği üretir.
    """
    rules = rules_data["rules"]
    cids = sorted(int(k) for k in rules.keys())
    labels = [f"Cluster {c}\n(n={rules[str(c)]['total_images_in_cluster']})" for c in cids]

    psnr_before = [rules[str(c)]["baseline_psnr"] for c in cids]
    psnr_after = [rules[str(c)]["enhanced_psnr"] for c in cids]
    ssim_before = [rules[str(c)]["baseline_ssim"] for c in cids]
    ssim_after = [rules[str(c)]["enhanced_ssim"] for c in cids]

    x = np.arange(len(cids))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Sol panel: PSNR (dB)
    ax1.set_facecolor("#F8FAFC")
    b1 = ax1.bar(x - width / 2, psnr_before, width, label="Bozulmuş Girdi (Baseline)", color="#94A3B8", edgecolor="#475569", linewidth=0.7)
    b2 = ax1.bar(x + width / 2, psnr_after, width, label="Küme Kuralı Sonrası (İyileştirilmiş)", color="#0F766E", edgecolor="#134E4A", linewidth=0.7)
    ax1.set_title("Küme Bazlı PSNR Performansı (dB)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("PSNR (dB) — Yüksek Daha İyi", fontsize=9.5, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, max(psnr_after) + 4.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(fontsize=8.5, frameon=True, facecolor="#FFFFFF", loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for rect, before, after in zip(b2, psnr_before, psnr_after):
        gain = after - before
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.45,
            f"{after:.2f}\n(+{gain:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F766E",
        )
    for rect in b1:
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.35,
            f"{rect.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#475569",
        )

    # Sağ panel: SSIM
    ax2.set_facecolor("#F8FAFC")
    s1 = ax2.bar(x - width / 2, ssim_before, width, label="Bozulmuş Girdi (Baseline)", color="#CBD5E1", edgecolor="#475569", linewidth=0.7)
    s2 = ax2.bar(x + width / 2, ssim_after, width, label="Küme Kuralı Sonrası (İyileştirilmiş)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.7)
    ax2.set_title("Küme Bazlı Yapısal Benzerlik (SSIM)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_ylabel("SSIM (0 – 1) — Yüksek Daha İyi", fontsize=9.5, color="#334155")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0.60, 1.04)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(fontsize=8.5, frameon=True, facecolor="#FFFFFF", loc="lower left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, before, after in zip(s2, ssim_before, ssim_after):
        gain = after - before
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.008,
            f"{after:.4f}\n(+{gain:.4f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#1D4ED8",
        )
    for rect in s1:
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.006,
            f"{rect.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#475569",
        )

    fig.suptitle(
        f"2.500 Görsellik Çok-Kategorili Fiziksel Kümeleme Optimizasyonu (K={rules_data['k_clusters']}, Silhouette={rules_data['silhouette_score']})",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    plt.tight_layout()
    png_300 = fig_to_png_bytes(fig, dpi=300)
    return fig, png_300


def plot_cluster_distribution_300dpi(
    rules_data: Dict[str, Any],
    dataset_df: Optional[pd.DataFrame] = None,
) -> Tuple[plt.Figure, bytes]:
    """
    2.500 görsellik veri kümesinin fiziksel küme dağılımı ve (varsa) kaynak kırılımını
    300 DPI yüksek çözünürlüklü grafik olarak üretir.
    """
    rules = rules_data["rules"]
    cids = sorted(int(k) for k in rules.keys())
    counts = [rules[str(c)]["total_images_in_cluster"] for c in cids]
    total = sum(counts)
    short_names = [
        f"Cluster {c}\n{CLUSTER_PROFILES.get(c, {}).get('short_name', '')}" for c in cids
    ]
    palette = ["#0F766E", "#2563EB", "#D97706", "#DC2626", "#4F46E5"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Sol: Yatay küme dağılım çubuğu
    ax1.set_facecolor("#F8FAFC")
    y_pos = np.arange(len(cids))
    bars = ax1.barh(y_pos, counts, color=palette[: len(cids)], edgecolor="#1E293B", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Görsel Sayısı (n)", fontsize=9.5, color="#334155")
    ax1.set_title("Fiziksel Kümelere Göre Veri Kümesi Dağılımı (N=2.500)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlim(0, max(counts) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, cnt in zip(bars, counts):
        pct = (cnt / total) * 100.0 if total > 0 else 0.0
        ax1.text(
            bar.get_width() + 18,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt} (%{pct:.1f})",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    # Sağ: Veri kaynağı kırılımı (dataset_df varsa) veya normalize küme merkezleri ısı haritası
    if dataset_df is not None and {"source", "cluster_id"}.issubset(dataset_df.columns):
        ax2.set_facecolor("#F8FAFC")
        ct = pd.crosstab(dataset_df["cluster_id"], dataset_df["source"]).reindex(cids, fill_value=0)
        sources = list(ct.columns)
        bottom = np.zeros(len(cids))
        src_colors = ["#0EA5E9", "#F59E0B", "#10B981", "#8B5CF6"]
        for i, src in enumerate(sources):
            vals = ct[src].values
            ax2.bar(
                np.arange(len(cids)),
                vals,
                bottom=bottom,
                label=src,
                color=src_colors[i % len(src_colors)],
                edgecolor="#1E293B",
                linewidth=0.5,
            )
            bottom += vals
        ax2.set_xticks(np.arange(len(cids)))
        ax2.set_xticklabels([f"C{c}" for c in cids], fontsize=9.2)
        ax2.set_ylabel("Görsel Sayısı", fontsize=9.5, color="#334155")
        ax2.set_title("Veri Kaynağına Göre Küme Bileşimi", fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
        ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
        ax2.legend(fontsize=8.8, frameon=True, facecolor="#FFFFFF")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        centers = np.asarray(rules_data["cluster_centers"], dtype=np.float64)
        im = ax2.imshow(centers, cmap="coolwarm", aspect="auto", vmin=-2.0, vmax=2.5)
        ax2.set_xticks(np.arange(len(rules_data["feature_names"])))
        ax2.set_xticklabels(rules_data["feature_names"], rotation=25, ha="right", fontsize=8)
        ax2.set_yticks(np.arange(len(cids)))
        ax2.set_yticklabels([f"Cluster {c}" for c in cids], fontsize=8.8)
        ax2.set_title("Normalize Küme Merkezleri (Z-Skor)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    png_300 = fig_to_png_bytes(fig, dpi=300)
    return fig, png_300


def generate_markdown_report(
    rules_data: Dict[str, Any],
    session_history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Benchmark sonuçlarını ve canlı oturum özetini tek bir Teknik Performans Raporu (Markdown) olarak üretir."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    rules = rules_data["rules"]
    cids = sorted(int(k) for k in rules.keys())
    total_n = int(rules_data.get("total_dataset_size", 2500))

    md: List[str] = [
        "# C2C Görsel Kalite Denetim ve İyileştirme — Teknik Performans Raporu",
        "",
        f"- **Oluşturulma Tarihi:** {now_str}",
        "- **İşleme Motoru:** OpenCV, NumPy, PyWavelets, scikit-image",
        f"- **Referans Benchmark Veri Kümesi:** {total_n:,} çok-kategorili ürün görseli (Caltech101 + E-Commerce Catalog)",
        f"- **Kümeleme Modeli:** K-Means ($K={rules_data['k_clusters']}$, Silhouette Skoru = `{rules_data['silhouette_score']}`)",
        "",
        "## 1. 2.500 Görsellik Benchmark Özeti",
        "",
        "| Küme | Fiziksel Profil | Görsel Sayısı | Şampiyon Reçete (`wb_alpha`, `gamma_target`, `bilateral_d`, `clahe_clip`, `unsharp_k`) | PSNR (dB) | PSNR Kazancı | SSIM | SSIM Kazancı |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    w_pb = w_pa = w_sb = w_sa = 0.0
    for c in cids:
        r = rules[str(c)]
        n_c = int(r["total_images_in_cluster"])
        p = r["best_params"]
        pb, pa = float(r["baseline_psnr"]), float(r["enhanced_psnr"])
        sb, sa = float(r["baseline_ssim"]), float(r["enhanced_ssim"])
        w_pb += pb * n_c
        w_pa += pa * n_c
        w_sb += sb * n_c
        w_sa += sa * n_c
        sname = CLUSTER_PROFILES.get(c, {}).get("short_name", f"Küme {c}")
        md.append(
            f"| **Cluster {c}** | {sname} | {n_c} (%{(n_c/total_n)*100:.1f}) | "
            f"`({p['wb_alpha']}, {p['gamma_target']}, {p['bilateral_d']}, {p['clahe_clip']}, {p['unsharp_k']})` | "
            f"{pb:.2f} → {pa:.2f} | **+{pa - pb:.2f} dB** | {sb:.4f} → {sa:.4f} | **+{sa - sb:.4f}** |"
        )

    md.append(
        f"| **Ağırlıklı Ortalama** | **Tüm Veri Kümesi** | **{total_n} (%100)** | Küme-Uyarlamalı | "
        f"**{w_pb/total_n:.2f} → {w_pa/total_n:.2f}** | **+{(w_pa-w_pb)/total_n:.2f} dB** | "
        f"**{w_sb/total_n:.4f} → {w_sa/total_n:.4f}** | **+{(w_sa-w_sb)/total_n:.4f}** |"
    )
    md.append("")
    md.append("## 2. Öne Çıkan Benchmark Bulguları")
    md.append("")
    md.append(
        "- **En Yüksek Restorasyon Kazancı (Cluster 4 — Düşük Işık):** Karanlık oranı ortalama %45.5 olan çekimlerde "
        "PSNR `19.66 dB` seviyesinden `25.90 dB` seviyesine (**+6.24 dB**), SSIM ise `0.7416` seviyesinden `0.8747` seviyesine (**+0.1331**) yükselmiştir."
    )
    md.append(
        "- **Yoğun Doku Koruması (Cluster 2):** Yüksek dalgacık mikro dokusuna sahip görsellerde kısmi beyaz dengesi (`wb_alpha=0.7`) ve "
        "düşük genlikli kenar pekiştirme (`unsharp_k=0.3`) ile **+4.94 dB PSNR** ve **+0.0632 SSIM** kazanımı elde edilmiştir."
    )
    md.append(
        "- **Beyaz Stüdyo Kararlılığı (Cluster 0):** Zaten yüksek aydınlığa sahip ürünlerde aşırı kontrast ve yapay renk kayması engellenerek "
        "**+2.16 dB PSNR** ve **0.9452 SSIM** yapısal sadakati korunmuştur."
    )

    if session_history:
        md.append("")
        md.append(f"## 3. Canlı Oturum Performans Özeti ({len(session_history)} Görsel)")
        md.append("")
        avg_sharp = float(np.mean([h["laplacian_pct"] for h in session_history]))
        avg_cont = float(np.mean([h["contrast_pct"] for h in session_history]))
        avg_ms = float(np.mean([h["elapsed_ms"] for h in session_history]))
        md.append(f"- **Toplam İşlenen Görsel:** {len(session_history)}")
        md.append(f"- **Ortalama Netlik Değişimi:** {avg_sharp:+.2f}%")
        md.append(f"- **Ortalama Kontrast Değişimi:** {avg_cont:+.2f}%")
        md.append(f"- **Ortalama İşlem Süresi:** {avg_ms:.2f} ms")
        md.append("")
        md.append("| # | Dosya Adı | Küme | Netlik (%) | Kontrast (%) | Entropi (%) | Süre (ms) |")
        md.append("| :-: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for idx, item in enumerate(session_history, 1):
            md.append(
                f"| {idx} | {item['filename']} | Cluster {item['cluster_id']} | "
                f"{item['laplacian_pct']:+.2f}% | {item['contrast_pct']:+.2f}% | "
                f"{item['entropy_pct']:+.2f}% | {item['elapsed_ms']:.1f} |"
            )

    return "\n".join(md)


def generate_single_image_html_report(
    filename: str,
    orig_bgr: np.ndarray,
    enh_bgr: np.ndarray,
    features: Dict[str, float],
    cluster_info: Dict[str, Any],
    diag_info: Dict[str, Any],
    result: Dict[str, Any],
) -> str:
    """Tek bir görsel için gömülü görsellerle tam teknik denetim HTML raporu üretir."""
    orig_b64 = _bgr_to_base64_png(orig_bgr)
    enh_b64 = _bgr_to_base64_png(enh_bgr)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_name = html.escape(filename)

    feat_rows = []
    cluster_means = cluster_info["cluster_stats"]["physical_profile_means"]
    for k, val in features.items():
        lbl = FEATURE_LABELS_TR.get(k, k)
        c_mean = cluster_means.get(k, 0.0)
        z_val = cluster_info["z_scores"].get(k, 0.0)
        feat_rows.append(
            f"<tr><td>{html.escape(lbl)}</td><td><code>{val:.4f}</code></td>"
            f"<td><code>{c_mean:.4f}</code></td><td><code>{z_val:+.2f}σ</code></td></tr>"
        )

    defect_items = []
    for chk in diag_info.get("diagnostic_checks", []):
        badge_cls = {
            "critical": "badge-red",
            "warning": "badge-amber",
            "info": "badge-blue",
            "ok": "badge-green",
        }.get(chk["severity"], "badge-blue")
        status_lbl = "TESPİT EDİLDİ" if chk["detected"] else "NORMAL"
        defect_items.append(
            f"<li><span class='badge {badge_cls}'>{status_lbl}</span> "
            f"<strong>{html.escape(chk['title'])}</strong> — {html.escape(chk['value_str'])} "
            f"<span class='muted'>({html.escape(chk['detail'])})</span></li>"
        )

    step_rows = []
    for s in result["steps_log"]:
        st_lbl = "Uygulandı" if s["applied"] else "Atlandı"
        step_rows.append(
            f"<tr><td><strong>{html.escape(s['step'])}</strong></td>"
            f"<td>{st_lbl}</td><td><code>{html.escape(s['params'])}</code></td>"
            f"<td>{html.escape(s['purpose'])}</td></tr>"
        )

    mb = result["metrics_before"]
    ma = result["metrics_after"]
    dl = result["deltas"]

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Teknik DIP Denetim Raporu — {safe_name}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 28px 34px; box-shadow: 0 8px 28px rgba(15,23,42,0.06); }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #0f172a; }}
  h2 {{ margin: 26px 0 10px 0; font-size: 16px; color: #0f766e; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta {{ font-size: 13px; color: #475569; margin-bottom: 18px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin: 14px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .img-box {{ text-align: center; }}
  .img-box img {{ max-width: 100%; max-height: 360px; border-radius: 8px; border: 1px solid #cbd5e1; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0; }}
  .kpi {{ background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 10px; padding: 12px; text-align: center; }}
  .kpi .lbl {{ font-size: 12px; color: #475569; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #0f766e; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; color: #0f172a; }}
  ul {{ padding-left: 18px; line-height: 1.7; font-size: 13.5px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-right: 6px; }}
  .badge-red {{ background: #fee2e2; color: #b91c1c; }}
  .badge-amber {{ background: #fef3c7; color: #b45309; }}
  .badge-blue {{ background: #dbeafe; color: #1d4ed8; }}
  .badge-green {{ background: #dcfce7; color: #15803d; }}
  .muted {{ color: #64748b; font-size: 12.5px; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>C2C Görsel Kalite Denetim ve İyileştirme Raporu</h1>
  <div class="meta">
    <strong>Dosya:</strong> {safe_name} &nbsp;|&nbsp;
    <strong>Tarih:</strong> {now_str} &nbsp;|&nbsp;
    <strong>Atanan Küme:</strong> {html.escape(cluster_info['cluster_label'])} ({html.escape(cluster_info['profile_short_name'])}) &nbsp;|&nbsp;
    <strong>Kalite Kapısı:</strong> {html.escape(diag_info['gate_status'])} (Skor: {diag_info['quality_score']}/100)
  </div>

  <div class="grid-2">
    <div class="card img-box">
      <div><strong>Orijinal Girdi Görseli</strong></div>
      <p class="muted">Parlaklık: {mb['brightness']} | Kontrast: {mb['rms_contrast']} | Laplacian: {mb['laplacian_sharpness']}</p>
      <img src="data:image/png;base64,{orig_b64}" alt="Orijinal Görsel">
    </div>
    <div class="card img-box">
      <div><strong>İyileştirilmiş Çıktı ({html.escape(cluster_info['cluster_label'])} Kuralı)</strong></div>
      <p class="muted">Parlaklık: {ma['brightness']} | Kontrast: {ma['rms_contrast']} | Laplacian: {ma['laplacian_sharpness']}</p>
      <img src="data:image/png;base64,{enh_b64}" alt="İyileştirilmiş Görsel">
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="lbl">Laplacian Netlik Değişimi</div><div class="val">{dl['laplacian_sharpness_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">RMS Kontrast Değişimi</div><div class="val">{dl['rms_contrast_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">Shannon Entropi Değişimi</div><div class="val">{dl['shannon_entropy_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">İşlem Süresi (CPU)</div><div class="val">{result['elapsed_ms']:.1f} ms</div></div>
  </div>

  <h2>1. Fiziksel Küme Künyesi ve 6 Piksel Özniteliği</h2>
  <p style="font-size:13.5px; color:#334155;">
    <strong>{html.escape(cluster_info['cluster_label'])} — {html.escape(cluster_info['profile_name'])}</strong>
    (Öklid Uzaklığı: <code>{cluster_info['euclidean_distance']}</code>). {html.escape(cluster_info['profile_description'])}
  </p>
  <table>
    <thead><tr><th>Fiziksel Öznitelik</th><th>Görsel Değeri</th><th>Küme Ortalaması</th><th>Z-Skor</th></tr></thead>
    <tbody>{"".join(feat_rows)}</tbody>
  </table>

  <h2>2. Kusur Teşhis Röntgeni</h2>
  <ul>{"".join(defect_items)}</ul>

  <h2>3. Uygulanan İşlem Adımları ve Parametreler</h2>
  <table>
    <thead><tr><th>Adım</th><th>Durum</th><th>Parametreler</th><th>Mühendislik Amacı</th></tr></thead>
    <tbody>{"".join(step_rows)}</tbody>
  </table>

  <h2>4. Öncesi / Sonrası Sayısal Metrik Karşılaştırması</h2>
  <table>
    <thead><tr><th>Metrik</th><th>Orijinal Girdi</th><th>İyileştirilmiş Çıktı</th><th>Değişim</th></tr></thead>
    <tbody>
      <tr><td>Ortalama Parlaklık (μ)</td><td>{mb['brightness']:.2f}</td><td>{ma['brightness']:.2f}</td><td>{dl['brightness_diff']:+.2f} ({dl['brightness_pct']:+.2f}%)</td></tr>
      <tr><td>RMS Kontrast (σ)</td><td>{mb['rms_contrast']:.2f}</td><td>{ma['rms_contrast']:.2f}</td><td>{dl['rms_contrast_diff']:+.2f} ({dl['rms_contrast_pct']:+.2f}%)</td></tr>
      <tr><td>Laplacian Netlik (Var)</td><td>{mb['laplacian_sharpness']:.2f}</td><td>{ma['laplacian_sharpness']:.2f}</td><td>{dl['laplacian_diff']:+.2f} ({dl['laplacian_sharpness_pct']:+.2f}%)</td></tr>
      <tr><td>Shannon Entropisi (bit)</td><td>{mb['shannon_entropy']:.4f}</td><td>{ma['shannon_entropy']:.4f}</td><td>{dl['entropy_diff']:+.4f} ({dl['shannon_entropy_pct']:+.2f}%)</td></tr>
      <tr><td>Renk Sapması (ΔE_ab)</td><td>{mb['color_cast']:.2f}</td><td>{ma['color_cast']:.2f}</td><td>{dl['color_cast_pct']:+.2f}%</td></tr>
    </tbody>
  </table>
</div>
</body>
</html>
"""
