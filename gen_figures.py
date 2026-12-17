#!/usr/bin/env python3
"""Generate HARUSPEX documentation figures with the Atelier Zero design system.
Warm paper canvas, hairline rules, coral hot accents, ink typography, and publication editorial calm.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs_figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- Atelier Zero Tokens
AZ_PAPER     = "#fbf9f5"  # Warm ivory paper
AZ_BONE      = "#f7f1de"  # Bone card fill
AZ_BORDER    = "#d8cfb8"  # Hairline border / rules
AZ_INK       = "#15140f"  # Primary ink
AZ_INK_SOFT  = "#2a2620"  # Soft body ink
AZ_INK_MUTE  = "#5a5448"  # Muted captions
AZ_INK_FAINT = "#8b8676"  # Faint microcopy
AZ_CORAL     = "#ed6f5c"  # Signature hot coral accent
AZ_MUSTARD   = "#e9b94a"  # Subtle mustard accent
AZ_OLIVE     = "#6e7448"  # Quiet olive accent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.facecolor": AZ_PAPER,
    "figure.facecolor": AZ_PAPER,
    "axes.edgecolor": AZ_BORDER,
    "axes.labelcolor": AZ_INK,
    "xtick.color": AZ_INK,
    "ytick.color": AZ_INK,
    "text.color": AZ_INK,
    "grid.color": AZ_BORDER,
    "savefig.facecolor": AZ_PAPER,
    "savefig.dpi": 240,
    "axes.linewidth": 0.8,
})

def save(name):
    p = os.path.join(OUT, name + ".png")
    plt.savefig(p, bbox_inches="tight", facecolor=AZ_PAPER)
    plt.close("all")
    print(f"  [OK] Generated {p}")

# ---------------------------------------------------------------- Fig 2: 4 Protocols
def gen_fig02():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), facecolor=AZ_PAPER)
    protocols = [
        ("I. Random Split", "Standard Baseline", ["80% Training (107,548)", "20% Testing (26,887)", "Stratified distribution"], AZ_INK, AZ_BONE),
        ("II. Family-Held-Out", "Zero-Day Emulation", ["4 Full Families Withheld", "gepys, benjamin,", "musecador, autoit", "4,218 unseen threats"], AZ_CORAL, "#fdf2f0"),
        ("III. Temporal Split", "Time Drift Testing", ["Train: Pre-June 2020", "Test: Post-June 2020", "Calendar drift evaluation"], AZ_MUSTARD, "#fcf8ed"),
        ("IV. Cross-Dataset", "Domain Transfer", ["Train: BODMAS (134K)", "Test: EMBER 2018 (200K)", "Independent collection feeds"], AZ_OLIVE, "#f3f5ee"),
    ]
    for ax, (title, sub, items, col, bg) in zip(axes, protocols):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        box = FancyBboxPatch((0.05, 0.05), 0.90, 0.90, boxstyle="round,pad=0.03,rounding_size=0.04",
                             linewidth=1.0, edgecolor=AZ_BORDER, facecolor=bg)
        ax.add_patch(box)

        ax.text(0.5, 0.82, title, ha="center", va="center", fontsize=10.5, color=col, weight="bold")
        ax.text(0.5, 0.70, sub, ha="center", va="center", fontsize=8.2, color=AZ_INK_MUTE, style="italic")

        # Hairline rule
        ax.plot([0.15, 0.85], [0.62, 0.62], color=col, lw=0.7, alpha=0.6)

        for i, it in enumerate(items):
            ax.text(0.5, 0.49 - i * 0.12, it, ha="center", va="center", fontsize=8.2, color=AZ_INK_SOFT)

    fig.suptitle("HARUSPEX · Four Rigorous Evaluation Protocols", fontsize=12.5, color=AZ_INK, weight="bold", y=0.98)
    save("fig02_protocols")

# ---------------------------------------------------------------- Fig 3: Zero-Day Comparison
def gen_fig03():
    fig, ax = plt.subplots(figsize=(8.5, 4.4), facecolor=AZ_PAPER)
    models = ["XGBoost", "LightGBM"]
    acc = [99.87, 100.00]
    recall = [97.51, 99.91]
    missed = [106, 4]

    x = np.arange(len(models))
    w = 0.30

    rects1 = ax.bar(x - w/2, acc, w, label="Accuracy (%)", color=AZ_INK, edgecolor=AZ_INK)
    rects2 = ax.bar(x + w/2, recall, w, label="Recall (%)", color=AZ_CORAL, edgecolor=AZ_CORAL)

    for i in range(len(models)):
        ax.text(x[i] - w/2, acc[i] + 0.55, f"{acc[i]:.2f}%\n({missed[i]} missed)", ha="center", va="bottom", fontsize=8.5, weight="bold", color=AZ_INK)
        ax.text(x[i] + w/2, recall[i] + 0.55, f"{recall[i]:.2f}%", ha="center", va="bottom", fontsize=8.5, weight="bold", color=AZ_CORAL)

    ax.set_ylim(92, 103)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, weight="bold", color=AZ_INK)
    ax.set_ylabel("Metric Score (%)", fontsize=9.5, weight="bold", color=AZ_INK)
    ax.set_title("Zero-Day Family-Held-Out Evaluation (4,218 Novel Malware Samples)", fontsize=11.5, weight="bold", color=AZ_INK, pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.7, color=AZ_BORDER)
    ax.legend(frameon=True, facecolor=AZ_BONE, edgecolor=AZ_BORDER, loc="lower right", fontsize=8.5)

    ax.text(0.5, 93.0, "Held-out families: gepys (1,124), benjamin (1,071), musecador (1,054), autoit (969)\nLightGBM demonstrates superior zero-day generalization, missing only 4 samples out of 4,218.",
            ha="center", fontsize=8.2, color=AZ_INK_MUTE, style="italic",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=AZ_BONE, edgecolor=AZ_BORDER))
    save("fig03_zero_day")

# ---------------------------------------------------------------- Fig 5: SHAP Top-10
def gen_fig05():
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=AZ_PAPER)
    names = [
        "header_info_11", "data_dir_info_8", "data_dir_info_4", "header_info_29",
        "data_dir_info_9", "header_info_32", "header_info_57", "string_info_101",
        "data_dir_info_13", "byte_hist_32"
    ]
    vals = [1.4062, 1.1803, 0.7694, 0.7542, 0.7044, 0.5300, 0.4748, 0.4485, 0.4357, 0.2674]

    y = np.arange(len(names))
    bars = ax.barh(y[::-1], vals[::-1], color=AZ_CORAL, edgecolor=AZ_INK, height=0.62)

    ax.set_yticks(y[::-1])
    ax.set_yticklabels(names[::-1], fontsize=8.8, fontfamily="monospace", color=AZ_INK)
    ax.set_xlabel("Mean Absolute SHAP Value (Impact on Decision)", fontsize=9.2, weight="bold", color=AZ_INK)
    ax.set_title("Global Feature Importance via TreeSHAP (LightGBM, BODMAS)", fontsize=11.5, weight="bold", color=AZ_INK, pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.7, color=AZ_BORDER)
    ax.set_xlim(0, 1.6)

    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + 0.02, bar.get_y() + bar.get_height()/2, f"{v:.4f}", va="center", fontsize=8.5, weight="bold", color=AZ_INK)

    save("fig05_shap")

# ---------------------------------------------------------------- Fig 6: Feature Composition
def gen_fig06():
    fig, ax = plt.subplots(figsize=(8.5, 4.4), facecolor=AZ_PAPER)
    cats = [
        "General Info", "Header Info", "Section Info", "String Info",
        "Byte Histogram", "Directory Info", "Imports", "Exports", "Debug / TLS"
    ]
    vals = [2, 258, 234, 254, 256, 504, 235, 59, 135]
    total = sum(vals)
    colors = [
        "#ed6f5c", "#e9b94a", "#6e7448", "#15140f",
        "#8b8676", "#c2410c", "#475569", "#7c3aed", "#b45309"
    ]

    wedges, texts, autotexts = ax.pie(
        vals,
        labels=[f"{c} ({v})" for c, v in zip(cats, vals)],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.82,
        textprops=dict(color=AZ_INK, fontsize=8),
        wedgeprops=dict(width=0.45, edgecolor=AZ_PAPER, linewidth=1.5)
    )
    plt.setp(autotexts, size=7.5, weight="bold", color=AZ_PAPER)

    ax.text(0, 0, f"EMBER v2\n{total:,} Dims", ha="center", va="center", fontsize=9.5, weight="bold", color=AZ_INK)
    ax.set_title(f"EMBER 2381-Dimensional Feature Vector Architecture (Total: {total} Features)", fontsize=11.5, weight="bold", color=AZ_INK, pad=12)
    save("fig06_features")

# ---------------------------------------------------------------- Fig 9: Correlation Engine
def gen_fig09():
    fig, ax = plt.subplots(figsize=(12, 4.0), facecolor=AZ_PAPER)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    # Box 1: AI Explanations
    ax.add_patch(FancyBboxPatch((0.4, 2.1), 2.8, 1.5, boxstyle="round,pad=0.06,rounding_size=0.04",
                                linewidth=1.0, edgecolor=AZ_BORDER, facecolor=AZ_BONE))
    ax.text(1.8, 3.25, "I. Explainable AI (XAI)", ha="center", va="center", fontsize=9.5, weight="bold", color=AZ_INK)
    ax.text(1.8, 2.65, "• TreeSHAP Attributions\n• LIME Linear Surrogates\n• TabNet Sparse Masks", ha="center", va="center", fontsize=8, color=AZ_INK_SOFT)

    # Box 2: Static Forensics
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 2.8, 1.5, boxstyle="round,pad=0.06,rounding_size=0.04",
                                linewidth=1.0, edgecolor=AZ_BORDER, facecolor=AZ_BONE))
    ax.text(1.8, 1.55, "II. Static PE Forensics", ha="center", va="center", fontsize=9.5, weight="bold", color=AZ_INK)
    ax.text(1.8, 0.95, "• LIEF PE Header & Sections\n• YARA Rules (5 categories)\n• IOC Pattern Extraction", ha="center", va="center", fontsize=8, color=AZ_INK_SOFT)

    # Central Box: Correlation Engine
    ax.add_patch(FancyBboxPatch((4.4, 1.0), 3.2, 2.0, boxstyle="round,pad=0.06,rounding_size=0.04",
                                linewidth=1.4, edgecolor=AZ_CORAL, facecolor="#fdf6f4"))
    ax.text(6.0, 2.65, "CORRELATION ENGINE", ha="center", va="center", fontsize=10.5, weight="bold", color=AZ_CORAL)
    ax.text(6.0, 2.25, "[ Core Architectural Contribution ]", ha="center", va="center", fontsize=8.0, style="italic", color=AZ_INK_MUTE)
    ax.text(6.0, 1.65, "• Cross-stream Rule Matching\n• Attribution-to-Evidence Mapping\n• Consensus Agreement Scoring\n• Severity Index Computation", ha="center", va="center", fontsize=7.8, color=AZ_INK_SOFT)

    # Right Box: Unified Report
    ax.add_patch(FancyBboxPatch((8.8, 1.0), 2.8, 2.0, boxstyle="round,pad=0.06,rounding_size=0.04",
                                linewidth=1.0, edgecolor=AZ_BORDER, facecolor=AZ_BONE))
    ax.text(10.2, 2.65, "Unified Threat Report", ha="center", va="center", fontsize=9.8, weight="bold", color=AZ_INK)
    ax.text(10.2, 1.85, "• Correlated Evidence Findings\n• Severity Matrix (Critical-Low)\n• Discrepancy Warnings\n• React Dashboard Delivery", ha="center", va="center", fontsize=8, color=AZ_INK_SOFT)

    # Connecting Arrows
    ax.annotate("", xy=(4.4, 2.5), xytext=(3.2, 2.85), arrowprops=dict(arrowstyle="-|>", color=AZ_INK, lw=1.5, mutation_scale=14))
    ax.annotate("", xy=(4.4, 1.5), xytext=(3.2, 1.15), arrowprops=dict(arrowstyle="-|>", color=AZ_INK, lw=1.5, mutation_scale=14))
    ax.annotate("", xy=(8.8, 2.0), xytext=(7.6, 2.0), arrowprops=dict(arrowstyle="-|>", color=AZ_CORAL, lw=1.8, mutation_scale=16))

    fig.suptitle("HARUSPEX · Correlation Engine · Semantic Bridge Between AI & Forensics", fontsize=12, color=AZ_INK, weight="bold", y=0.98)
    save("fig09_correlator")

# ---------------------------------------------------------------- Fig 7: Repo Structure (PERFECT BOUNDS & ATELIER ZERO)
def gen_fig07():
    fig, ax = plt.subplots(figsize=(12, 5.5), facecolor=AZ_PAPER)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    # Outer container
    ax.add_patch(FancyBboxPatch((0.2, 0.2), 11.6, 5.1, boxstyle="round,pad=0.03,rounding_size=0.04",
                                linewidth=1.0, edgecolor=AZ_BORDER, facecolor=AZ_BONE))

    # Header Pill
    ax.add_patch(FancyBboxPatch((0.45, 4.80), 4.2, 0.36, boxstyle="round,pad=0.02,rounding_size=0.03",
                                linewidth=0.8, edgecolor=AZ_CORAL, facecolor=AZ_PAPER))
    ax.text(0.60, 4.91, "HARUSPEX · ARCHIVAL REPOSITORY STRUCTURE", fontsize=8.2, weight="bold", color=AZ_CORAL)

    # Box A: backend/haruspex/ (Left column)
    ax.add_patch(FancyBboxPatch((0.45, 0.35), 5.4, 4.25, boxstyle="round,pad=0.03,rounding_size=0.03",
                                linewidth=0.8, edgecolor=AZ_BORDER, facecolor=AZ_PAPER))
    ax.text(0.70, 4.30, "backend/haruspex/", fontsize=10.0, weight="bold", color=AZ_CORAL)
    ax.text(2.65, 4.30, "(Core Framework)", fontsize=8.2, style="italic", color=AZ_INK_MUTE)
    ax.plot([0.70, 5.60], [4.17, 4.17], color=AZ_BORDER, linewidth=0.6)

    b_items = [
        ("api/", "FastAPI REST routes (predict, explain, health)"),
        ("data/", "BODMAS data loader & 4 split protocols"),
        ("models/", "XGBoost & LightGBM production wrappers"),
        ("xai/", "TreeSHAP & LIME local surrogate explainers"),
        ("forensics/", "LIEF PE parser, 5 YARA rule sets, IOC scanner"),
        ("correlation/", "Semantic correlation engine & severity scoring"),
        ("zero_day/", "Family-held-out zero-day evaluation harness"),
        ("evaluation/", "Multi-protocol benchmark validation suite")
    ]
    for i, (fld, desc) in enumerate(b_items):
        y = 3.80 - i * 0.43
        ax.text(0.70, y, fld, fontsize=8.0, weight="bold", fontfamily="monospace", color=AZ_INK)
        ax.text(2.05, y, f"·  {desc}", fontsize=7.6, color=AZ_INK_SOFT)

    # Box B: deepLearning/ (Top right)
    ax.add_patch(FancyBboxPatch((6.15, 2.55), 5.4, 2.05, boxstyle="round,pad=0.03,rounding_size=0.03",
                                linewidth=0.8, edgecolor=AZ_BORDER, facecolor=AZ_PAPER))
    ax.text(6.40, 4.30, "deepLearning/", fontsize=10.0, weight="bold", color=AZ_INK)
    ax.text(7.90, 4.30, "(PyTorch Neural Modules)", fontsize=8.2, style="italic", color=AZ_INK_MUTE)
    ax.plot([6.40, 11.30], [4.17, 4.17], color=AZ_BORDER, linewidth=0.6)

    dl_items = [
        ("models/", "Custom Group-MLP & TabNet architectures"),
        ("phase1/", "BODMAS training pipelines, plots & reports"),
        ("phase2/", "EMBER 2018 training & cross-dataset runs"),
        ("utils/", "Custom data loaders, losses & metrics")
    ]
    for i, (fld, desc) in enumerate(dl_items):
        y = 3.75 - i * 0.38
        ax.text(6.40, y, fld, fontsize=8.0, weight="bold", fontfamily="monospace", color=AZ_INK)
        ax.text(7.35, y, f"·  {desc}", fontsize=7.6, color=AZ_INK_SOFT)

    # Box C: Frontend & Artifacts (Bottom right)
    ax.add_patch(FancyBboxPatch((6.15, 0.35), 5.4, 2.05, boxstyle="round,pad=0.03,rounding_size=0.03",
                                linewidth=0.8, edgecolor=AZ_BORDER, facecolor=AZ_PAPER))
    ax.text(6.40, 2.10, "Frontend & Output Artifacts", fontsize=10.0, weight="bold", color=AZ_INK)
    ax.text(9.10, 2.10, "(UI & Evaluation Assets)", fontsize=8.2, style="italic", color=AZ_INK_MUTE)
    ax.plot([6.40, 11.30], [1.97, 1.97], color=AZ_BORDER, linewidth=0.6)

    fe_items = [
        ("src/", "React 19 + TypeScript analyst dashboard"),
        ("outputs/", "Saved model weights, 35 plots, report JSONs"),
        ("visuals/", "High-resolution architectural diagrams & UI"),
        ("docs/", "Technical specifications & benchmark audits")
    ]
    for i, (fld, desc) in enumerate(fe_items):
        y = 1.62 - i * 0.36
        ax.text(6.40, y, fld, fontsize=8.0, weight="bold", fontfamily="monospace", color=AZ_INK)
        ax.text(7.35, y, f"·  {desc}", fontsize=7.6, color=AZ_INK_SOFT)

    plt.tight_layout()
    save("fig07_structure")

if __name__ == "__main__":
    print("Generating Atelier Zero styled figures...")
    gen_fig02()
    gen_fig03()
    gen_fig05()
    gen_fig06()
    gen_fig07()
    gen_fig09()
    print("All figures successfully refreshed in Atelier Zero aesthetic!")