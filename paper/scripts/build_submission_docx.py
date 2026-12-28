"""Nature Communications Submission Build Pipeline (MD -> LaTeX/PDF + Pandoc OMML DOCX + Source Data XLSX).

Generates ALL synchronized Nature Communications submission artifacts:
  1. `manuscript/manuscript_morphoflow_v2_en.tex` (Compilable Nature Communications LaTeX Main Manuscript)
  2. `manuscript/supplementary_morphoflow_v2_en.tex` (Compilable LaTeX Supplementary Information)
  3. `manuscript/MorphoFlow_Pre_Manuscript_Submission_EN.docx` (Native OMML math + 3-line booktabs tables)
  4. `manuscript/MorphoFlow_Pre_Supplementary_Information_EN.docx` (Native OMML math + Supplementary Figs. 1–4 & Tables 1–8)
  5. `manuscript/Source_Data_Nature_Communications.xlsx` (Multi-sheet ISO/IEC 29500 OOXML Source Data workbook)
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import docx
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
MD_SRC = PAPER_DIR / "manuscript_morphoflow_v2_en.md"
FIG_DIR = PAPER_DIR / "figures" / "main"
SUPP_FIG_DIR = PAPER_DIR / "figures" / "extended"
TBL_DIR = PAPER_DIR / "tables"
RESULTS_DIR = ROOT / "code" / "results_synced" if (ROOT / "code" / "results_synced").exists() else ROOT / "results_synced"

OUT_TEX_MAIN = PAPER_DIR / "manuscript_morphoflow_v2_en.tex"
OUT_TEX_SI = PAPER_DIR / "supplementary_morphoflow_v2_en.tex"
OUT_DOCX_MAIN = PAPER_DIR / "MorphoFlow_Pre_Manuscript_Submission_EN.docx"
OUT_DOCX_PROD = PAPER_DIR / "MorphoFlow_Pre_Manuscript_Production_EN.docx"
OUT_DOCX_SI = PAPER_DIR / "MorphoFlow_Pre_Supplementary_Information_EN.docx"
OUT_XLSX_SOURCE = PAPER_DIR / "Source_Data_Nature_Communications.xlsx"

PANDOC_BIN = Path(
    os.environ.get("PANDOC_BIN")
    or shutil.which("pandoc")
    or str(Path.home() / "miniconda3/envs/pandoc-tools/bin/pandoc")
)
TOTAL_TWIPS = 9403  # Exact A4 printable width with 0.87 in L/R margins (6.53 in)

BLACK = RGBColor(0x00, 0x00, 0x00)
NEAR_BLACK = RGBColor(0x11, 0x11, 0x11)
DARK_GRAY = RGBColor(0x22, 0x22, 0x22)
LINK_BLUE = RGBColor(0x11, 0x44, 0x88)

GENE_SYMBOLS = {
    "NLRP7", "SDHB", "MTOR", "GPX4", "OPA1", "MFN2", "XIST", "TFEB",
    "CLPTM1L", "CERS5", "SRY", "SPAM1", "HEXB", "LAPTM4A", "ATP1A1",
    "POU5F1", "OCT4", "NANOG", "NDUFS1",
}

FIG_PATHS = {
    1: FIG_DIR / "Fig1_MorphoFlow_Overview.png",
    2: FIG_DIR / "Fig2_SingleCell_OTCFM_Distributional.png",
    3: FIG_DIR / "Fig3_Neural_ODE_Manifold_Transport.png",
    4: FIG_DIR / "Fig4_Multimodal_Scaling_and_Router.png",
    5: FIG_DIR / "Fig5_Latent_Manifold_and_Dose_Phase_Space.png",
    6: FIG_DIR / "Fig6_CrossLineage_and_Conformal.png",
    7: FIG_DIR / "Fig7_Translational_NLRP7_Screen_and_Bridge.png",
    8: FIG_DIR / "Fig8_Endogenous_iPSC_Replication_Gate41_and_CCCP.png",
}

SUPP_FIG_PATHS = {
    1: SUPP_FIG_DIR / "ED_Fig1_Sinkhorn_UOT_and_Solver_Scaling.png",
    2: SUPP_FIG_DIR / "ED_Fig2_Cross_Foundation_CKA_and_MoE_Simplices.png",
    3: SUPP_FIG_DIR / "ED_Fig3_Spatiotemporal_DiT_and_Colony_Set_Attention.png",
    4: SUPP_FIG_DIR / "ED_Fig4_OOD_Energy_Landscape_and_SPD_Contraction.png",
}


# =============================================================================
# 1. Portrait 5–6 Column Main-Text Tables (Exact Match to manuscript_morphoflow_v2_en.md)
# =============================================================================

MAIN_TABLES: Dict[int, dict] = {
    1: {
        "caption_title": "Table 1. ",
        "caption_tex": (
            r"Unified cross-scale benchmark summary for MorphoFlow-Pre across single-cell, multi-lineage, "
            r"primary HUVEC, and split conformal tracks."
        ),
        "col_widths": [1650, 1460, 2060, 1910, 2323],
        "col_aligns": ["L", "L", "L", "L", "L"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.10in}"
            r">{\raggedright\arraybackslash}p{0.96in}"
            r">{\raggedright\arraybackslash}p{1.36in}"
            r">{\raggedright\arraybackslash}p{1.26in}"
            r">{\raggedright\arraybackslash}p{1.40in}@{}"
        ),
        "tex_tabcolsep_pt": 4.0,
        "tex_font_cmd": r"\scriptsize",
        "tex_float_pos": "[t!]",
        "row_gap_pt": 3.0,
        "font_pt": 8.0,
        "headers": [
            r"Benchmark Track \& Cohort",
            r"Metric",
            r"Key Baselines \& Controls",
            r"MorphoFlow-Pre",
            r"Primary Finding \& Boundary",
        ],
        "rows": [
            [
                r"\textbf{Single-cell flow} (3 Broad plates; 1.51M cells; 113 unseen / 57 active)",
                r"All / Active 10D ED; MeanMSE; Tail Q10/90; Tox AUROC",
                r"Oracle B2: 0.582 / 1.049. Ridge: 0.839 / 1.382; 0.493; 0.725. Affine OT: 0.812 / 1.334; 0.493; 0.708. Scratch 1S / 3E: 0.817 / 0.787 all ED; 0.540 / 0.517 MSE; AUROC 0.886 / 0.892",
                r"3E UOT \textbf{0.690 / 1.106} ($P = 0.0005 / 0.0015$); \textbf{0.435}; \textbf{0.659}; \textbf{AUROC 0.964} (1S UOT 0.733 / 1.150, AUROC 0.959; 3E BalOT 0.686 / 1.100, AUROC 0.966)",
                r"Pretraining drives primary gains at matched 1S \& 3E; BalOT matches UOT on test ED ($P = 0.58$; UOT lowers seed SD); Gates 1.2/1.3 not met; Oracle B2 lower on ED; B6 lower Bures",
            ],
            [
                r"\textbf{Cell Health} (44 HGNC clusters $\times$ 70 endpoints)",
                r"LOGO / LOCO MSE-skill (A549 / ES2 / HCC44)",
                r"LOGO: Ridge-T 0.109, MLP-T 0.094. LOCO Ridge-Direct: 0.079 / 0.041 / 0.045 (Ridge-T: 0.093 / 0.067 / 0.081)",
                r"LOGO $\bm{+0.145}$ ($P \le 0.002$); LOCO \textbf{0.108 / 0.104 / 0.110}",
                r"2/3 lines $\ge +0.03$ vs.\ Ridge-Direct (A549 $P = 0.075$); vs.\ Ridge-T ES2 $P = 0.011$, HCC44 $P = 0.032$ ($+0.029$), A549 $P = 0.112$; raw 128D negative",
            ],
            [
                r"\textbf{JUMP-CP U2OS} (138,671 profiles; 5 unseen regimes)",
                r"CRISPR / ORF / C1 / C2 / C3 MSE-skill",
                r"5-MLP: 0.0110 / $-0.0094$ / 0.0468 / 0.0964 / 0.0905. 1-seed Gated vs.\ Flat ($|\Delta| \le 0.0027$)",
                r"\textbf{0.0495 /} $\bm{+0.0023}$ \textbf{/ 0.0657 / 0.1754 / 0.1920} (all $P = 0.001$)",
                r"4.5-fold CRISPR over 5-MLP; Gate 3.2 $+0.02$ gain not met (1-seed Gated vs.\ Flat $|\Delta| \le 0.0027$, two-sided $P = 0.19\text{--}0.95$); routing diverges ($P = 0.0002$)",
            ],
            [
                r"\textbf{Primary HUVEC (RxRx3)} (734 CRISPR; 229 test cmpds; $\tau \equiv 0$)",
                r"OpenPhenom Mantel $\rho$ (CRISPR / Cmpd); MOA mAP",
                r"Null $\approx 0$; MOA Cyto 0.061, Meas.\ 0.049, \textbf{Ridge 0.179}",
                r"Unseen CRISPR \textbf{0.246} ($P = 0.001$); Cmpd \textbf{0.014} ($P = 0.057$, NS); mAP \textbf{0.129}",
                r"Zero-shot geometric transfer significant for CRISPR only (compounds NS); raw 128D Ridge (0.026) $>$ MF (0.025); Ridge beats MOA mAP",
            ],
            [
                r"\textbf{LINCS A549 6-dose} (170 unseen drugs $\times$ 6 doses = 1,020 conds)",
                r"Raw 128D skill; Viab.\ AUROC; Viable resid.\ cos (In / ZS)",
                r"Oracle 0.224, \textbf{Ridge 0.109}, \textbf{Dose-only 0.066}, MLP 0.012",
                r"Raw \textbf{0.047} (ZS $-0.002$); \textbf{AUROC 0.842}; cos \textbf{0.069 / 0.050} ($P = 0.001 / 0.034$)",
                r"Ridge \& Dose-only exceed raw 128D MF; viable ($n = 763$, $\text{modZ} \ge -1$) raw skill negative ($-0.257 / -0.004$) \& resid.\ cos $< 0.15$ bar",
            ],
            [
                r"\textbf{Split conformal} (90\% nominal target; ID vs.\ LOCO)",
                r"Empirical coverage (A549 / HUVEC) / Winkler score",
                r"LOCO CovShift: 49.0\% / 10.59; LOCO Naive: 61.4\% (57.4\% / 99.1\%) / 8.48; \textbf{Pure ZS: 16.9\%} (8.0\% / 99.1\%; strict val-only 13.5\%) / 20.40",
                r"ID \textbf{88.8\%} (MD5-odd \textbf{89.1\%}) / 1.56; LOCO Tgt-Cal \textbf{88.3\%} (88.5\% / 86.4\%) / 5.43; strict val-only \textbf{87.3\%} (88.5\% / \textbf{75.5\%}) / 5.48",
                r"Failure Mode 1: ZS collapses on A549; MD5-odd rules out ID optimism; strict $n = 113$ HUVEC drops to 75.5\% while pooled stays 87.3\%",
            ],
        ],
        "note_tex": (
            r"Note: Abbreviations: ED, energy distance; MeanMSE, mean-shift MSE; Tail Q10/90, 10th/90th quantile tail error; "
            r"Tox/Viab.\ AUROC, cytotoxicity/viability discrimination AUROC (single-cell severe cytotoxicity $< 0.50$ "
            r"survival, $17/113$ test conditions; moderate $< 0.70$, $25/113$; LINCS A549 cytotoxicity defined by cell-count "
            r"modified $z$-score $< -2.0$, distinct from the $n = 763$ viable subset defined by modified $z$-score $\ge -1.0$); MSE-skill, element-wise masked variance-explained skill relative "
            r"to zero-shift prediction; LOGO, leave-one-gene-group-out; LOCO, leave-one-cell-line-out; Ridge-T / MLP-T, "
            r"JUMP-CP-transferred ridge regression / MLP; C1, structure-only unseen compounds; C2, unseen compound--target "
            r"pairs; C3, full three-prior unseen compounds; MOA mAP, mechanism-of-action retrieval mean average precision; "
            r"ID, in-domain; ZS, zero-shot; Tgt-Cal, target-lineage recalibrated; MF, MorphoFlow-Pre; NS, not significant. "
            r"$P$ values denote one-sided entity-clustered paired bootstrap tests (single-cell, Cell Health, JUMP-CP, and "
            r"MSE-skill comparisons), one-sided within-dose 1,000-permutation tests (LINCS A549 viable residual cosine, "
            r"$n = 763$), one-sided 1,000-permutation tests (HUVEC Mantel and MOA retrieval), or an omnibus "
            r"10,000-permutation test on Euclidean gate divergence (router specialization). Complete multi-cohort and "
            r"ablation breakdowns appear in Supplementary Tables 2 and 3."
        ),
    },
    2: {
        "caption_title": "Table 2. ",
        "caption_tex": (
            r"Conditionally audited \textit{NLRP7}-R693Q \textit{ex vivo} hypothesis portfolio and dual-granularity concordance summary."
        ),
        "col_widths": [1720, 720, 1960, 860, 1300, 2843],
        "col_aligns": ["L", "C", "L", "C", "C", "L"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.12in}"
            r">{\centering\arraybackslash}p{0.44in}"
            r">{\raggedright\arraybackslash}p{1.26in}"
            r">{\centering\arraybackslash}p{0.56in}"
            r">{\centering\arraybackslash}p{0.84in}"
            r">{\raggedright\arraybackslash}p{1.82in}@{}"
        ),
        "tex_tabcolsep_pt": 3.5,
        "tex_font_cmd": r"\scriptsize",
        "tex_float_pos": "[t!]",
        "font_pt": 7.8,
        "group_rows": {0, 3, 7, 13},
        "headers": [
            r"Group \& Candidate (Split, Status)",
            r"Rank Dose ($\mu$M)",
            r"Well-Level Pub / P34OW / P3OW Rank (Resc)",
            r"Pub StructOnly",
            r"Single-Cell ED Reduction $\uparrow$ (Surv.)",
            r"L1000 (CMap50 / CLEAR rev.\ / global); iPSC Target FPKM \& Caveats",
        ],
        "rows": [
            [r"\textbf{Group 1: Dual-granularity \& dual-modal Plate 34 consensus}", "", "", "", "", ""],
            [
                r"\textbf{Seocalcitol} (train, Ph3)",
                "0.014",
                r"\#53 ($+0.218$) / \textbf{\#44} ($+0.196$) / \#450 ($+0.246$)",
                r"$+0.211$",
                r"$\bm{+45.0\%}$ (0.93)",
                r"$\bm{+2.25}$ \textbf{/} $\bm{+0.83}$ \textbf{/} $\bm{+1.70}$; \textit{VDR} 7.4 FPKM (clusters w/ inactive vit.\ D priors; autophagic death risk [44]; P3 edge--core null); fetotoxic (\textit{ex vivo} only)",
            ],
            [
                r"\textbf{Apalutamide} (train, FDA)",
                "0.040",
                r"\#107 ($+0.170$) / \#545 ($+0.052$) / \#437 ($+0.248$)",
                r"$+0.170$",
                r"$\bm{+41.3\%}$ (0.92)",
                r"$\bm{+0.97}$ \textbf{/} $\bm{+1.02}$ \textbf{/} $\bm{+0.72}$; \textit{AR} 314 FPKM (no Hub \textit{AR} edge, androgen-free iPSC medium, drops to \#545 on P34OW); broad CAD \& Brenk; teratogenic (\textit{ex vivo} only)",
            ],
            [r"\textbf{Group 2: Unseen-scaffold (test) exploratory probes}", "", "", "", "", ""],
            [
                r"\textbf{Udenafil} (test, Launched)",
                "1.31",
                r"\#29 ($+0.256$) / NG ($+0.088$) / \textbf{\#1} ($+0.843$)",
                r"$+0.256$",
                r"$\bm{+18.7\%^{\dagger}}$ (0.84)",
                r"Absent in L1000; PDE5i (\textit{PDE5A} 922 FPKM), broad CAD; P3-specific nuclear cancellation (P34 single-cell $+1.0\%$)",
            ],
            [
                r"\textbf{AZD7986} (test, Hub Ph1; brensocatib)",
                "0.114",
                r"\#38 ($+0.241$) / NG ($+0.110$) / \#117 ($+0.363$)",
                r"$+0.241$",
                r"$\bm{+23.9\%}$ (0.81)",
                r"Absent in L1000; cathepsin C inhibitor (\textit{CTSC} 6,672 FPKM; protease inhibition vs.\ dampened CLEAR caution); zero PAINS/Brenk/CAD",
            ],
            [
                r"\textbf{Fluticasone prop.} (test, FDA)",
                "3.72",
                r"\#134 ($+0.160$) / \#227 ($+0.103$) / \#2774 ($+0.084$)",
                r"$+0.158$",
                r"$-16.8\%$ (0.79)",
                r"$\bm{+0.97}$ \textbf{/} $\bm{+0.65}$ \textbf{/} $\bm{-0.58}$; \textit{NR3C1} 71 FPKM; modest rank, single-cell ED/survival fail (0.79), Brenk alert; monitor \textit{POU5F1} \& \textit{NANOG}",
            ],
            [r"\textbf{Group 3: Well-level mitochondrial probes (single-cell discordant, P3-divergent, or partial CLEAR)}", "", "", "", "", ""],
            [
                r"\textbf{Lisofylline} (train, Ph2)",
                "0.020",
                r"\#4 ($+0.343$) / \textbf{\#3} ($+0.458$) / \#5347 ($-0.216$)",
                r"$\bm{+0.343}$",
                r"$-378.6\%^{\ddagger}$ (0.93)",
                r"Absent in L1000; structure-only in Hub (\textit{STAT5B} 2,151 / \textit{IL12RB1} 0.6 FPKM); P3 negative (\#5,347) \& single-cell overshoot",
            ],
            [
                r"\textbf{Deferiprone} (train, FDA)",
                "0.020",
                r"\#24 ($+0.278$) / \textbf{\#7} ($+0.365$) / \#5313 ($-0.193$)",
                r"$+0.278$",
                r"$-483.4\%^{\ddagger}$ (0.92)",
                r"Absent in L1000; $\mathrm{Fe}^{3+}$-chelation mitophagy clears mitochondria [42] ($0.02\ \mu$M $\ll 500\text{--}1{,}000\ \mu$M \textit{in vitro}; P3 \#5,313); teratogenic (\textit{ex vivo} only)",
            ],
            [
                r"\textbf{Pramipexole} (train, FDA)",
                "0.923",
                r"\#47 ($+0.222$) / \textbf{\#11} ($+0.279$) / \#1460 ($+0.157$)",
                r"$+0.244$",
                r"$-22.8\%^{\ast}$ (0.98)",
                r"$\bm{+1.24}$ \textbf{/} $\bm{+2.76}$ \textbf{/} $\bm{-2.19}$; \textit{DRD3} 22.8 / \textit{DRD2} 4.8 FPKM; achiral prior pools (\textit{S})-pramipexole [45] \& (\textit{R})-dexpramipexole [46]",
            ],
            [
                r"\textbf{(\textit{R})-($-$)-Rolipram} (train, Hub Ph1 / Ph2)",
                "0.114",
                r"\#14 ($+0.317$) / NG ($+0.186$) / \#52 ($+0.432$)",
                r"$+0.215$",
                r"$\bm{+30.1\%}$ (0.87)",
                r"$\bm{+1.02}$ \textbf{/} $\bm{+0.87}$ \textbf{/} $\bm{-0.20}$; PDE4i (\textit{PDE4A/B} 149 / 107 FPKM; achiral prior; historical Phase 2 emesis---test roflumilast)",
            ],
            [
                r"\textbf{Mitoquinone} (train, Launched/Nutr.)",
                "1.31",
                r"\#10 ($+0.325$) / NG ($+0.297$) / \#1702 ($+0.142$)",
                r"$+0.325$",
                r"$-38.1\%$ (0.47)",
                r"Absent in L1000; TPP$^{+}$-CoQ10 phosphonium cation (bypasses N-CAD) [50, 51]; PAINS/Brenk alerts \& single-cell survival 0.47",
            ],
            [r"\textbf{Rejected \& toxin controls}", "", "", "", "", ""],
            [
                r"\textit{Ciclopirox} (test, FDA)",
                "7.45",
                r"\#16 ($+0.310$) / NG ($+0.180$) / \#2193 ($+0.115$)",
                r"$\bm{-0.075}$",
                r"$\bm{-26.2\%}$ (0.23)",
                r"Rejected: noisy Hub \textit{ATP1A1} prior shortcut (StructOnly $< 0$; canonical $\mathrm{Fe}^{3+}$ chelator), single-cell toxic",
            ],
            [
                r"\textit{Sirolimus} (train, FDA)",
                "1.00",
                r"Blocked (nuclear eccentricity $+0.243$)",
                r"Blocked",
                r"$+9.9\%$ (0.40)",
                r"Rejected: nuclear eccentricity limit \& low single-cell survival",
            ],
            [
                r"\textit{CCCP} (val, Toxin)",
                "10.0",
                r"Structure-only: $\bm{-0.034}$ ($1\ \mu$M $-0.054$; 5/5 neg.)",
                r"$\bm{-0.034}$",
                r"$\bm{+35.5\%}$\textsuperscript{\S} (0.85)",
                r"Wet-lab uncoupler: well-level 4D negative ($0.1\text{--}1\ \mu$M $\Delta\mathrm{PeriMito}$ $+0.05/+0.02$ offset by nuclear shift); single-cell sign inversion",
            ],
        ],
        "note_tex": (
            r"Note: All entries represent strictly \textit{ex vivo} mechanistic probes for laboratory testing in iPSC models "
            r"and never clinical or gestational treatments. Train-split compounds remain zero-shot across lineage and "
            r"pathology; test-split compounds extrapolate across unseen scaffold and lineage; achiral InChIKey\_14 pools "
            r"stereoisomers (Methods). R693Q target FPKM values derive from GSE309480 [17]. Abbreviations: Pub, published "
            r"Plate 34 baseline ($n = 5{,}550$ filter-passing); P34OW, overlap-weighted Plate 34 ($n = 2{,}996$); P3OW, overlap-weighted "
            r"Plate 3 ($n = 5{,}558$); Resc, normalized 4D fractional rescue; StructOnly, chemical-structure-only rescue; "
            r"ED, energy distance; Surv., predicted single-cell survival; CMap50, global Connectivity Map top-50 reversal; "
            r"CLEAR rev.\ / global, signed reversal / unidirectional activation of 11 L1000 TFEB/CLEAR landmarks; NG, fails "
            r"P34OW dynamic nuclear-area bound at fixed screen dose while passing P3OW; VDR, vitamin D receptor; AR, "
            r"androgen receptor; CAD, cationic amphiphilic drug; PDE5i/PDE4i, phosphodiesterase-5/4 inhibitor; PAINS, "
            r"pan-assay interference compounds; TPP$^{+}$-CoQ10, triphenylphosphonium-conjugated coenzyme Q10. Rank Dose is "
            r"a virtual-screen coordinate rather than wet-lab potency. $^{\dagger}$Plate 3 matched cloud (Plate 34 $+1.0\%$, "
            r"survival 0.83); other single-cell rows report Plate 34 matched per-member ED reduction. $^{\ddagger}$Single-cell "
            r"positive PeriMito overshoot ($+1.68$ / $+2.05$ SD). $^{\ast}$Pramipexole posterior mixture "
            r"$\Delta W_1 = +23.8\%$ with 1/3 member overshoot ($-22.8\% \pm 76.5\%$). \textsuperscript{\S}Single-cell CCCP "
            r"(and niclosamide $+35.9\%$, antimycin-A $+40.7\%$) exhibits perinuclear condensation sign inversion "
            r"($\Delta\mathrm{PeriMito} = +0.64$ SD)."
        ),
    },
}


# =============================================================================
# 2. Supplementary Figs. 1–4 Legends (Nature Communications Style)
# =============================================================================

SUPP_FIG_CAPTIONS_TEX: Dict[int, str] = {
    1: (
        r"\textbf{Survival-relaxed Sinkhorn unbalanced optimal transport (UOT) coupling ($160 \times 128$), $n = 843$ "
        r"relaxation spectrum, multi-order ordinary differential equation (ODE) discretization power-laws, and NVIDIA "
        r"RTX PRO 6000 bfloat16 (BF16) latency Pareto.} "
        r"\textbf{a}, Paired $160 \times 128$ 40-iteration Sinkhorn coupling matrices ($\log_{10}(\pi_{ij}/\pi_{\max})$) "
        r"and top source-marginal waveforms ($\pi_{i\cdot}/a_i$, where $a_i = 1/N_0$ is the uniform diagnostic source mass) "
        r"on unseen cytotoxic ganetespib (condition index 472: $N_0 = 160$ dimethyl sulfoxide [DMSO] control cells $\to N_1 = 128$ survivors, "
        r"measured $s = 0.19$ [$0.186$], predicted $\hat{s} = 0.26$), contrasting uniform-marginal balanced optimal transport (OT; $\rho = 1.0$, cost 8.54) "
        r"against semi-relaxed UOT ($\rho = 0.79$, $19\times$ source-weight dynamic span 0.44--8.65, cost 7.87, $-7.8\%$ on this $160 \times 128$ coupling subsample; Q10 $= 0.642$). "
        r"\textbf{b}, Analytical survival-relaxation curve $\rho(s) = \tau_{\mathrm{eff}}(s)/(\tau_{\mathrm{eff}}(s) + \varepsilon)$ "
        r"overlaid on all $n = 843$ empirical single-cell perturbation conditions (10th-percentile [Q10] source weight vs.\ "
        r"measured survival $s$, colored by predicted survival $\hat{s}_p$; callouts on fedratinib $s = 0.05$, "
        r"a separate ganetespib test condition [index 168, $s = 0.20$, $\hat{s} = 0.22$], and SB-505124 $s = 0.87$; note that the 843-condition batch sweep draws an independent finite-cell subsample per condition, giving cost reduction $5.87\%$ and Q10 $= 0.658$ for index 472 vs.\ $7.81\%$ and Q10 $= 0.642$ in \textbf{a}). "
        r"\textbf{c}, Log--log 32-bit floating-point (FP32) ODE trajectory $L_2$ discretization error (with interquartile "
        r"[Q25, Q75] ribbons) relative to fourth-order Runge--Kutta (RK4) $K = 64$ across neural function evaluations "
        r"$\mathrm{NFE} = 1\text{--}64$ overlaid with theoretical $\mathcal{O}(\mathrm{NFE}^{-1})$, "
        r"$\mathcal{O}(\mathrm{NFE}^{-2})$, and $\mathcal{O}(\mathrm{NFE}^{-4})$ reference slopes for Euler, midpoint "
        r"second-order Runge--Kutta (RK2; default $K = 12$ / $\mathrm{NFE} = 24$), and classic RK4 solvers before "
        r"high-NFE saturation. "
        r"\textbf{d}, NVIDIA RTX PRO 6000 (BF16) wall-clock latency (ms per condition) versus active unseen 10D energy "
        r"distance (ED; $n = 57$, evaluated on an independent fixed finite-cell probe rollout matching Fig.\ 3d $t = 1$ [1.124], yielding a $\sim 0.018$ offset vs.\ the full multi-draw Fig.\ 2a benchmark [1.106]) Pareto frontier relative to ridge regression (B3 Ridge, 1.38) and Gaussian affine OT "
        r"(B6 Bures--OT, 1.33), demonstrating a $25\times$ speedup (4.07 ms vs.\ 99.7 ms, $32\times$ fewer NFEs) for "
        r"$K = 1$ midpoint RK2 ($\mathrm{ED} = 1.127$) over Euler $K = 64$ ($\mathrm{ED} = 1.122$). "
        r"Source data are provided as a Source Data file."
    ),
    2: (
        r"\textbf{Cross-foundation $11 \times 11$ layerwise linear centered kernel alignment (CKA) to OpenPhenom, "
        r"barycentric 2-simplices ($\Delta^2$), counterfactual organelle Jacobians, and $9 \times 9$ expert orthogonality.} "
        r"\textbf{a}, Left: $11 \times 11$ layerwise linear CKA [33] similarity matrix (S0 sequence [Seq], S1 protein--protein "
        r"interaction and Gene Ontology network [Net], S2 quarantined DepMap dependency [Dep] $\to$ Router $\to$ Diffusion "
        r"Transformer layers DiT L1--L4 $\to$ viability head [Viab.] $\to$ final prediction [Pred.] $\to$ OpenPhenom [OpenPh.]) "
        r"on $n = 110$ strictly unseen primary HUVEC CRISPR knockouts; right: depthwise alignment to OpenPhenom "
        r"(384-dimensional vision transformer [ViT]) [8, 9] climbing $+88\%$ ($0.294 \to 0.554$, $\pm$ 5-member SD) on "
        r"$n = 110$ unseen test knockouts and $3.4\times$ ($0.135 \to 0.457$) across all OpenPhenom-matched HUVEC knockouts "
        r"($n = 733$ of 734 profiled). "
        r"\textbf{b}, Three equilateral barycentric 2-simplices ($\Delta^2$ over S0, S1, S2 with air-gapped S3 [L1000] "
        r"$\equiv 0.000$) across 17,677 3-prior genes and 4,309 3-prior drugs for nuclear (Nuc [0:31]), mitochondrial "
        r"(Mito [32:63]), and auxiliary (Aux [64:119]) branches, overlaid with biological complex and mechanism-of-action "
        r"(MOA) centroids: proteasome, ribosome, topoisomerase (Topo.), mitophagy, G-protein-coupled receptor (GPCR), "
        r"and structure-only compounds (C1 = S0). "
        r"\textbf{c}, Six physical organelles $\times$ three active prior slots (S0 sequence/chemical [Seq/Chem], S1 "
        r"protein--protein interaction [PPI] + Gene Ontology [GO], S2 DepMap) counterfactual slot-ablation Jacobian "
        r"sensitivity heatmap (root-mean-square shift $\Delta\|\hat{\mathbf{x}}_b\|_{\mathrm{RMS}}$ and percentage share "
        r"across $n = 3{,}235$ unseen test entities, covering Nuc, Mito, endoplasmic reticulum [ER], RNA, actin, Golgi, "
        r"and plasma membrane [AGP], and cell shape) flanked by $w_{c,3} \equiv 0$ (S3 L1000) and unobserved lysosomal "
        r"(Lyso [124:127] = NaN) boundaries. "
        r"\textbf{d}, Left: five-track ridge kernel density estimate (KDE) of routing Shannon entropy $H(\mathbf{w}_c)$ "
        r"(nats, bounded by $\ln 3 \approx 1.10$) across GPCR drugs (0.71), kinase/topoisomerase (Kin./Topo., 0.91), and "
        r"CRISPR Mito/Nuc/Aux heads (1.03--1.09); right: $9 \times 9$ expert projection $|\cos|$ matrix (Nuc/Mito/Aux "
        r"$\times$ S0/S1/S2) revealing $3 \times 3$ organelle-block disentanglement (mean off-diagonal 0.09). Source data "
        r"are provided as a Source Data file."
    ),
    3: (
        r"\textbf{Layerwise Compartment Diffusion Transformer (DiT) attention entropy and adaptive layer normalization-Zero "
        r"(AdaLN-Zero) norms (B1--B4), ODE-time cross-organelle re-routing, spatial colony induced set attention block (ISAB) "
        r"attention, and 8-Hill $(d, t)$ surfaces.} "
        r"\textbf{a}, Left: 4 transformer blocks (B1--B4) $\times$ 6 attention heads (H0--H5) CompartmentDiT self-attention "
        r"Shannon entropy matrix $H(\mathbf{A}_{l,h}) \in [0.68, 1.19]$ nats ($\ln 4 = 1.39$ uniform ceiling; focused head "
        r"B2-H0 $= 0.68$ nats; single-seed 0.39--0.99 nats); right: learned 6-way AdaLN-Zero modulation Frobenius weight "
        r"norm progression $\|W_{\mathrm{mod}}\|_F$ across B1--B4 for multihead attention (MHA) and feed-forward network "
        r"(FFN) scale ($\mathrm{sc}_1, \mathrm{sc}_2$), gate ($g_1, g_2$), and shift ($s_1, s_2$) projections "
        r"(4.65--6.80 ensemble vs.\ 0.00 step-0 initialization, layer mean rising from 5.31 in B1 to 5.66 in B4, with "
        r"$\mathrm{sc}_1$ [MHA] $\to 6.80$ and $\mathrm{sc}_2$ [FFN] $\to 6.04$; single-seed $\|W\|_F$: 4.25--6.31 "
        r"annotated in-panel; 3,938,284 active symmetric positive-definite [SPD] parameters). "
        r"\textbf{b}, Paired $4 \times 4$ Block B4 (L4) cross-organelle ([Nuc, Mito, Aux, Env]) self-attention matrices "
        r"at ODE time $t = 0.0$ versus $t = 1.0$ alongside continuous $t \in [0, 1]$ representative single-seed ($m_0$) "
        r"trajectories showing progressive mitochondrial convergence (Env $\to$ Mito $0.50 \to 0.64$, Nuc $\to$ Mito "
        r"$0.40 \to 0.53$, Aux $\to$ Mito $0.24 \to 0.34$, and dashed Nuc $\to$ Aux $0.34 \to 0.25$). "
        r"\textbf{c}, Real SetContextCalibrator (ISAB[16, 4h]) spatial attention $Z$-scores projected onto physical "
        r"microscopy coordinates of Plate 34 WT patient iPSC colony B03\_s065 ($N = 73$ cells, $100\ \mu$m "
        r"scale bar), resolving opposing colony-core (attention head 0 query 14 [H0Q14], $r = -0.75$ vs.\ log "
        r"5-nearest-neighbor distance [$\log\mathrm{kNN}_5$]) and colony-edge (attention head 1 query 14 [H1Q14], "
        r"$r = +0.72$) queries. "
        r"\textbf{d}, Left: nanomolar zero-anchored 8-Hill potency gate curves ($\mathbf{g}_{\mathrm{comp}}(d)$ and "
        r"$g_{\mathrm{viab}}(d)$ with exact $d = 0 \implies \mathbf{g} \equiv \mathbf{0}$); middle and right: paired "
        r"2D $(d, t)$ velocity-norm $\|\mathbf{v}_\theta\|_2$ and survival $\hat{s}_p(d)$ contour surfaces contrasting "
        r"safe rescue (seocalcitol, $0.014\ \mu$M$^{\ast}$, where the asterisk and vertical dashed line mark the "
        r"virtual-screen rank dose; $\hat{s}_p \ge 0.82$, $\|\mathbf{v}_\theta\|_2 \le 0.68$) "
        r"against cytotoxic collapse (dasatinib, $\hat{s}_p \to 0.06$, $\|\mathbf{v}_\theta\|_2 \le 2.41$). Source data "
        r"are provided as a Source Data file."
    ),
    4: (
        r"\textbf{Whitened Mahalanobis out-of-distribution (OOD) energy landscape, 6 cohorts $\times$ 128 channels "
        r"effective diagonal symmetric positive-definite (SPD) spectrum, 128-eigenvalue contraction fan, and 95-point split "
        r"conformal calibration curves.} "
        r"\textbf{a}, Two-dimensional precision-whitened Mahalanobis OOD energy landscape over lineage context "
        r"$\mathbf{u}_s \in \mathbb{R}^{128}$ contrasting single-cell U2OS/A549 controls and the four trained cancer "
        r"lineages (U2OS, A549, ES2, HCC44 inside the $r_{90} = 1.44$ trust ring, $\tau = 1.000$; magnified inset shows "
        r"the four-lineage marker key, whereas primary HUVEC is evaluated zero-shot at $\tau \equiv 0$) against far-OOD "
        r"endogenous WT and \textit{NLRP7}-R693Q iPSC colonies (18-subsample medians of plotted points: steel diamonds, Plate 34 WT [21.27]; garnet upward "
        r"triangles, Plate 34 R693Q [25.92]; navy circles, Plate 3 WT [24.95]; bronze downward triangles, Plate 3 R693Q "
        r"[24.87], vertically dodged slightly on $z_2$ to prevent overlap; $\tau = 0.0000 \implies \mathbf{A}_s^{\mathrm{cal}} \to \mathbf{I}$). "
        r"\textbf{b}, 6 cohorts $\times$ 128 channels effective diagonal SPD gain heatmap "
        r"$\boldsymbol{\alpha}_{\mathrm{eff}}(\mathbf{u}_s)$ across all eight channel-orthogonal blocks (Nuc, Mito, "
        r"endoplasmic reticulum [ER], RNA, actin, Golgi, and plasma membrane [AGP], cell shape [Shp], cell health "
        r"[Hlth], and unobserved lysosomes [Lyso]; learned gain range 0.25--3.62 across the four trained cancer lines), "
        r"showing exact 1.000 identity preservation on zero-shot primary HUVEC ($\tau \equiv 0$, with WGA-AGP [96:111] "
        r"masked), unobserved Lyso [124:127] = NaN, and far-OOD patient iPSCs. "
        r"\textbf{c}, Continuous 128-eigenvalue empirical-Bayes contraction fan "
        r"$\alpha_{\mathrm{eff},j}(d) = 1 + \tau(d)(\alpha_j - 1)$ across $d_{\mathrm{Mahal}} \in [0, 28]$ "
        r"(max 3.51 inside $r_{90} = 1.44$; legend groups Nuc [32 dims], Mito [32 dims], and combined Aux+Hlth "
        r"[60 dims: Aux 64--119 plus CellHealth 120--123], labeled Aux (60)) overlaid with trust gate $\tau(d)$ "
        r"collapsing to exact 0.000 (contracting all 128 effective gains $\alpha_{\mathrm{eff},j}(d)$ to exact 1.000) "
        r"before Plate 34 (median 21.27--25.92) and Plate 3 (24.87--24.95). "
        r"\textbf{d}, Left: continuous 95-point split conformal calibration curves ($1 - \alpha \in [0.05, 0.99]$ vs.\ "
        r"empirical coverage; $n = 7{,}095$ in-domain [ID], $n = 1{,}130$ leave-one-cell-line-out [LOCO]) contrasting ID "
        r"(88.8\% at 90\%; strict MD5-odd ID$^{\ast}$ 89.1\% [$89.15\%$]) and target-lineage recalibrated (Tgt-Cal, 88.3\% pooled [998/1,130]: 88.5\% A549 [903/1,020], 86.4\% HUVEC [95/110] on $n = 624$ non-test union; strict Val-only $n = 113$ HUVEC gives 88.5\% A549 / 75.5\% HUVEC and 87.3\% pooled) against LOCO Naive (61.4\%) and cross-modality zero-shot "
        r"(ZS, 16.9\% pooled [8.0\% A549, 99.1\% HUVEC]; strict val-only ZS 13.5\% pooled [4.3\% A549]); right: horizontal studentized nonconformity ratio kernel density "
        r"estimates (KDEs; $r_i / \hat{q}_{90}$ vs.\ threshold 1.0). Source data are provided as a Source Data file."
    ),
}


# =============================================================================
# 3. Markdown -> Clean Compilable LaTeX Converter
# =============================================================================

def _esc_tex_plain(txt: str) -> str:
    """Escape plain text for LaTeX + Pandoc OMML, converting ASCII/Unicode operators cleanly."""
    out = (
        txt.replace("\\*", "ZZZESCAPEDASTZZZ")
        .replace("\\", r"\textbackslash ")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )
    out = (
        out.replace("<->", r"$\leftrightarrow$")
        .replace("<=", r"$\le$")
        .replace(">=", r"$\ge$")
        .replace("->", r"$\to$")
    )
    out = re.sub(r"~(?=\d)", r"$\\sim$", out)
    out = out.replace("<", r"$<$").replace(">", r"$>$")
    out = (
        out.replace("µM", r"$\mu$M")
        .replace("µm", r"$\mu$m")
        .replace("µ", r"$\mu$")
        .replace("×", r"$\times$")
        .replace("±", r"$\pm$")
        .replace("≤", r"$\le$")
        .replace("≥", r"$\ge$")
        .replace("↔", r"$\leftrightarrow$")
        .replace("→", r"$\to$")
        .replace("⇒", r"$\Rightarrow$")
        .replace("∩", r"$\cap$")
        .replace("≡", r"$\equiv$")
        .replace("⊕", r"$\oplus$")
        .replace("⊙", r"$\odot$")
        .replace("Δ", r"$\Delta$")
        .replace("†", r"$^\dagger$")
        .replace("‡", r"$^\ddagger$")
        .replace("§", r"\S{}")
        .replace("′", r"$^\prime$")
        .replace("–", "--")
        .replace("—", "---")
        .replace("é", r"\'{e}")
        .replace("è", r"\`{e}")
        .replace("ZZZESCAPEDASTZZZ", "*")
    )
    # Convert standalone numeric minus signs (ASCII `-` or Unicode `−`, e.g. -11.8\%, −0.054) to non-breaking math-mode `$-...$`
    # without touching hyphenated words/IDs (`zero-shot`, `Tier-1`, `JC-1`, `SB-505124`, `L1--L4`, `1--8`).
    out = re.sub(
        r"(?:^|(?<=[\s(\[{/,:=]))[-−](\d+(?:,\d{3})*(?:\.\d+)?(?:\\%)?)",
        lambda m: f"$-{m.group(1)}$",
        out,
    )
    out = out.replace("−", "$-$")
    return out


def md_inline_to_latex(line: str, *, unbold_inline: bool = True) -> str:
    """Convert inline Markdown + math `$...$` to genuine compilable LaTeX without swallowing `*`."""
    # Balance parentheses when a parenthesized abbreviation immediately precedes a math inequality, e.g. `($\mathrm{MW}) \ge 250$`
    line = re.sub(r"\(\$\\mathrm\{([A-Za-z]+)\}\)\s*(\\ge|\\le|<|>)", r"(\1) $\2", line)
    math_spans: List[str] = []

    def _stash_math(m: re.Match) -> str:
        raw_m = m.group(0)
        raw_m = (
            raw_m.replace(r"\text{–}", r"\text{--}")
            .replace("–", "-")
            .replace("−", "-")
            .replace("×", r"\times ")
            .replace("µ", r"\mu ")
            .replace("≤", r"\le ")
            .replace("≥", r"\ge ")
            .replace("{=}", "=")
        )
        # Prevent TeX math-mode punctuation spacing inside thousands separators (`$n = 5,558$` -> `$n = 5{,}558$`)
        raw_m = re.sub(r"(\d),(\d{3})", r"\1{,}\2", raw_m)
        math_spans.append(raw_m)
        return f"ZZZMATH{len(math_spans) - 1}ZZZ"

    s = re.sub(r"\$\$[^$]+\$\$|\$[^$]+\$", _stash_math, line)

    # Stash inline code backticks BEFORE `**...**` / `*...*` so literal `*` inside ticks NEVER triggers italics!
    code_spans: List[str] = []

    def _stash_code(m: re.Match) -> str:
        inner = m.group(1).strip()
        inner = re.sub(r"\bPlate_(\d+)\b", r"Plate \1", inner)
        if inner == r"+\log w_i":
            tex_c = r"$+\log w_i$"
        elif inner == "w_{c,3} ≡ 0":
            tex_c = r"$w_{c,3} \equiv 0$"
        elif inner == "NLRP7-R693Q":
            tex_c = r"\textit{NLRP7}-R693Q"
        elif inner == "NLRP7-Q693R":
            tex_c = r"\textit{NLRP7}-Q693R"
        elif inner in GENE_SYMBOLS:
            tex_c = rf"\textit{{{_esc_tex_plain(inner)}}}"
        elif inner.endswith(" KO") and inner[:-3] in GENE_SYMBOLS:
            tex_c = rf"\textit{{{_esc_tex_plain(inner[:-3])}}} KO"
        elif "/" in inner and all(part in GENE_SYMBOLS for part in inner.split("/")):
            tex_c = "/".join(rf"\textit{{{_esc_tex_plain(part)}}}" for part in inner.split("/"))
        else:
            tex_c = _esc_tex_plain(inner)
        code_spans.append(tex_c)
        return f"ZZZCODE{len(code_spans) - 1}ZZZ"

    s = re.sub(r"`([^`]+)`", _stash_code, s)
    s = re.sub(r"\bPlate_(\d+)\b", r"Plate \1", s)

    # Convert list items `1. **Lead**: body` or `- **Lead**: body` -> `\textbf{1. Lead.} body`
    lead_tex = ""
    lead_num_prefix = ""
    m_lead = re.match(r"^\s*(?:(\d+)\.|-)\s+\*\*([^*]+)\*\*\s*:\s*(.+)$", s)
    if m_lead:
        lead_num_prefix = f"{m_lead.group(1)}. " if m_lead.group(1) else ""
        lead_raw = m_lead.group(2).strip().rstrip(".")
        s = m_lead.group(3).strip()
        lead_tex = lead_raw

    if unbold_inline:
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)

    # Stash bold and italic before escaping LaTeX special chars
    fmt_spans: List[Tuple[str, str]] = []

    def _stash_bold(m: re.Match) -> str:
        fmt_spans.append(("B", m.group(1)))
        return f"ZZZFMT{len(fmt_spans) - 1}ZZZ"

    def _stash_italic(m: re.Match) -> str:
        fmt_spans.append(("I", m.group(1)))
        return f"ZZZFMT{len(fmt_spans) - 1}ZZZ"

    s = re.sub(r"\*\*([^*]+)\*\*", _stash_bold, s)
    s = re.sub(r"(?<!\\)\*([^*]+)\*", _stash_italic, s)

    s = _esc_tex_plain(s)

    for idx_f, (kind, inner_txt) in enumerate(fmt_spans):
        esc_in = _esc_tex_plain(inner_txt)
        tag = rf"\textbf{{{esc_in}}}" if kind == "B" else rf"\textit{{{esc_in}}}"
        s = s.replace(f"ZZZFMT{idx_f}ZZZ", tag)

    if lead_tex:
        lead_clean = re.sub(
            r"(?<!\\)\*([^*]+)\*",
            lambda mm: rf"\textit{{{_esc_tex_plain(mm.group(1))}}}",
            _esc_tex_plain(lead_tex),
        )
        s = rf"\textbf{{{lead_num_prefix}{lead_clean}.}} {s}"

    for idx_c, cspan in enumerate(code_spans):
        s = s.replace(f"ZZZCODE{idx_c}ZZZ", cspan)

    for idx_m, mspan in enumerate(math_spans):
        s = s.replace(f"ZZZMATH{idx_m}ZZZ", mspan)

    return s


def _make_tex_breakable(tex_body: str) -> str:
    """Allow clean line breaks at `\\_`, identifier `/`, and em-dashes in compilable LaTeX outside math & paths."""
    stash: List[str] = []

    def _hold(m: re.Match) -> str:
        stash.append(m.group(0))
        return f"ZZZPROT{len(stash) - 1}ZZZ"

    protected_pat = re.compile(
        r"\\begin\{equation\}.*?\\end\{equation\}"
        r"|\$\$[^$]+\$\$"
        r"|\$[^$]+\$"
        r"|\\(?:includegraphics(?:\[[^\]]*\])?|url|label|ref|cite|bibitem|renewcommand|begin|end)\{[^}]*\}",
        flags=re.DOTALL,
    )
    s = protected_pat.sub(_hold, tex_body)
    s = s.replace(r"\_", r"\_\allowbreak{}")
    s = s.replace("Å", r"\text{\normalfont\AA}")
    s = s.replace("---", r"---\allowbreak{}")
    s = s.replace("—", r"---\allowbreak{}")
    s = re.sub(r"(?<=[A-Za-z\}])/(?=[A-Za-z\\])", lambda _: r"/\allowbreak{}", s)
    s = re.sub(r"\b((?:Supplementary\s+)?(?:Figs?\.|Figures?|Tables?|Plates?))(?:\\ +| +)(?=\d)", r"\1~", s)
    for idx_p, val in enumerate(stash):
        s = s.replace(f"ZZZPROT{idx_p}ZZZ", val)
    return s


def render_table_latex(tkey: int | str, spec: dict, *, prefix: str = "TABLE") -> str:
    """Render a genuine compilable `booktabs` LaTeX table with clean column sizing and zero overflow."""
    ncols = len(spec["headers"])
    col_spec = spec.get("tex_col_spec") or "".join("l" if a == "L" else "c" for a in spec["col_aligns"])
    fit_tw = bool(spec.get("fit_textwidth", False))
    font_cmd = spec.get("tex_font_cmd", r"\footnotesize")
    tabcolsep_pt = spec.get("tex_tabcolsep_pt")
    float_pos = spec.get("tex_float_pos", "[htbp]")
    row_gap_pt = spec.get("row_gap_pt")
    outer_at = col_spec.startswith("@{}")
    mcol_spec = "@{}l@{}" if outer_at else "l"

    lines = [
        f"% === {prefix} {tkey} (Booktabs 3-Line Publication Table) ===",
        rf"\begin{{table}}{float_pos}",
        r"\centering",
    ]
    if spec.get("tex_table_num"):
        lines.append(rf"\renewcommand{{\thetable}}{{{spec['tex_table_num']}}}")
    lines.extend([
        rf"\caption{{{spec['caption_tex']}}}",
        font_cmd,
    ])
    if tabcolsep_pt is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep_pt}pt}}")
    if spec.get("tex_arraystretch") is not None:
        lines.append(rf"\renewcommand{{\arraystretch}}{{{spec['tex_arraystretch']}}}")
    if fit_tw:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.extend([
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{h}}}" for h in spec["headers"]) + r" \\",
        r"\midrule",
    ])
    group_rows = set(spec.get("group_rows", set()))
    n_data = len(spec["rows"])
    for ri, rdata in enumerate(spec["rows"]):
        if ri in group_rows and all(c == "" for c in rdata[1:]):
            if ri > 0:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{ncols}}}{{{mcol_spec}}}{{{rdata[0]}}} \\")
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(rdata) + r" \\")
            if row_gap_pt and ri < n_data - 1 and (ri + 1) not in group_rows:
                lines.append(rf"\addlinespace[{row_gap_pt:g}pt]")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}" + ("}%" if fit_tw else ""),
    ])
    if spec.get("note_tex"):
        lines.append(rf"\vspace{{3pt}}\par\raggedright{{\footnotesize {spec['note_tex']}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def _read_csv_rows(csv_name: str, max_rows: int | None = None) -> List[Dict[str, str]]:
    with (TBL_DIR / csv_name).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:max_rows] if max_rows is not None else rows


def _tex_esc(s: str) -> str:
    if s == "(R)-(-)-rolipram":
        return r"(\textit{R})-($-$)-rolipram"
    if s == "Proxyphylline":
        s = "proxyphylline"
    return (
        s.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _clean_moa(moa_str: str) -> str:
    """Format full MOA string cleanly with word-wrappable separators and ZERO mid-word truncation."""
    raw = (moa_str or "").strip()
    if not raw:
        return "Unannotated"
    return _tex_esc(raw.replace("|", " / "))


# =============================================================================
# 4. Supplementary Tables 1–8 (Arabic Numerals 1..8 Matching Main Manuscript 1:1)
# =============================================================================

def build_si_tables_latex() -> Dict[int, dict]:
    import numpy as np

    npz_dir = (
        ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data"
        if (ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data").exists()
        else PAPER_DIR / "figures" / "dl_candidates" / "data"
    )
    z7 = np.load(npz_dir / "dl_cand7_phase4_sourcedata.npz", allow_pickle=True)
    e8_json = json.loads((RESULTS_DIR / "phase4_virtual_screen" / "endogenous_ipsc_gate41_and_cccp_report.json").read_text(encoding="utf-8"))

    # Supplementary Table 1 — Pre-specified Falsification Protocol (Gates 0.1–4.4) & Figure Audits
    t_1 = {
        "tex_table_num": "1",
        "caption_title": "Supplementary Table 1. ",
        "caption_tex": (
            r"Summary of 17 pre-specified quantitative gates from \texttt{go\_nogo\_gates.yaml} (Gates 0.1--4.3, summarized "
            r"in 13 display rows with Gate 0.4 broken out separately) plus post-hoc endogenous replication audit 4.4$^{\ast}$ (all 12 automated vector figure audits "
            r"across Figs.\ 1--8 and Supplementary Figs.\ 1--4 passed with 0 violations at 450 DPI [archived audit snapshots]; full 26-row audit table "
            r"in Source Data sheet \texttt{SuppTable1\_Gates})."
        ),
        "col_widths": [960, 2380, 3683, 2380],
        "col_aligns": ["L", "L", "L", "L"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{0.62in}"
            r">{\raggedright\arraybackslash}p{1.54in}"
            r">{\raggedright\arraybackslash}p{2.40in}"
            r">{\raggedright\arraybackslash}p{1.54in}@{}"
        ),
        "tex_tabcolsep_pt": 4.0,
        "tex_font_cmd": r"\scriptsize",
        "row_gap_pt": 0.8,
        "font_pt": 7.8,
        "headers": ["Gate", "Pre-specified criterion", "Observed empirical outcome", r"Verdict \& consequence"],
        "rows": [
            [
                "0.1--0.3",
                r"Zero entity/DepMap leaks (0.1); 128D Lyso = NaN (0.2); replicate ceiling (0.3: LOPO $\ge 0.30$, cos $\ge 0.40$, anchor $\ge 0.10$; report not bundled)",
                r"0.1--0.2 verified in package: 118,070 connectivity-grouped compounds; 6,968 HGNC clusters disjoint; 0/6 quarantined DepMap IDs retained (U2OS, A549, A549CRAFKD, ES2, HCC44, HeLa; HUVEC absence verified separately); 161,407 profiles Lyso = NaN; 0 HUVEC fallbacks. 0.3 historical pass (standalone \texttt{phase0\_gates\_02\_03\_report.json} not bundled)",
                r"\textbf{PASS} (0.1--0.2 verified; 0.3 historical pass only)",
            ],
            [
                "0.4",
                r"Endogenous iPSC P34 density audit: matched WT/mut $\ge 250$, SMD $\le 0.15$, legacy P34 $W_1$ parity $\le 0.005$",
                r"760 pairs ($\ge 250$) \& SMD $\le 0.15$ (caliper 0.124, OW 0.0065) PASS; legacy $W_1$ parity $\le 0.005$ \textbf{NOT MET} on all 5 axes ($|\Delta W_1| = 0.0100\text{--}0.1191$: PeriMito 0.1191, PeriLyso 0.0540, NucSol 0.0227, NucEcc 0.0167, NucArea 0.0100), not directly comparable after replacing nonlinear legacy tables",
                r"\textbf{NOT MET (Legacy $W_1$ Exceeded)} / \textbf{PASS (Size \& SMD)}",
            ],
            [
                "0.5",
                r"Air-gapped GSE309480 autosomal EB-limma: DEGs $\ge 50$ \& L1000 DE landmarks $\ge 20$",
                r"\textbf{YAML PASS}: 3,077 autosomal DEGs ($\ge 50$) \& 92 L1000 DE landmarks ($\ge 20$; distinct from 11 CLEAR landmarks). Separate module checks: CLEAR MWU $P = 0.0308$ (Python CAMERA [41], $df = 4$, VIF $= 4.50$, $P = 0.347$; archived in \texttt{gate\_0\_5\_camera\_audit\_20261213.json}); OXPHOS MWU $P = 0.705$ (CAMERA $df = 4$, VIF $= 20.35$, $P = 0.950$)",
                r"\textbf{PASS (YAML DEG/Landmark Bars)} --- Modules NS under CAMERA $df = 4$",
            ],
            [
                "1.1",
                r"Single-cell 10D mean vs.\ lowest-MSE Gate 1.1 comparator (B3/B5/B6/B7 $\to$ B6; YAML names MSE-skill drop $\le 0.01$; code checks $\mathrm{MSE}(\mathrm{WarmStart}) - \mathrm{MSE}(\mathrm{B6}) \le 0.01$)",
                r"Mean MSE 0.4348 vs.\ B6 0.4930 ($-0.0581$ / $-11.8\%$, point-estimate gate PASS; superiority bootstrap $P = 0.0195$, $P_{\mathrm{Holm}} = 0.0975$; B1 0.4629 descriptive). Decoupled $2 \times 2$ factorial (3 seeds): 1-seed WarmStart 0.4621 vs.\ 1-seed Scratch 0.5400; 3-Ens WarmStart 0.4348 vs.\ 3-Ens Scratch 0.5166 ($-15.8\%$, $P = 0.030$); 3-Ens BalOT 0.4262",
                r"\textbf{PASS (Point-Estimate Gate vs.\ B6; Raw MSE Diff.)}",
            ],
            [
                "1.2--1.3",
                r"Gate 1.2: ED \& Sinkhorn $\ge 10\%$ vs.\ B3 ($P \le 0.01$); Gate 1.3: $\ge 2/3$ metrics $\ge 5\%$ vs.\ B6 ($P \le 0.05$)",
                r"Composite gates 1.2 \& 1.3 \textbf{false} (active Sinkhorn NS vs.\ B3 $P = 0.316$ \& B6 $P = 0.171$; 1/3 Gate 1.3 met). All/Act.\ ED vs.\ B3 $-17.8\%/-20.0\%$ ($P_{\mathrm{Holm}} = 0.0040/0.0105$), Tail $-7.0\%$ ($P = 0.013$), Tox AUROC 0.964; 1-seed WarmStart beats B3 ($P \le 0.0055$, AUROC 0.959); BalOT matches UOT on test ED ($P = 0.58$; UOT lowers seed SD)",
                r"\textbf{NOT MET (Composite)} --- All/Act.\ ED pass Holm; Sinkhorn/EnvBin NS",
            ],
            [
                "2.1 / 3.1",
                r"2.1: LOCO $\ge +0.03$ \& $P \le 0.05$ (3/3 lines); 3.1: LOGO $\ge 0.15$ \& $\mathrm{CI}_{\mathrm{lo}} \ge 0.05$, C1 $+0.05$, C2 $+0.03$",
                r"2.1 vs.\ Direct Ridge (2/3 met): A549 $+0.0288$ ($P = 0.0755$), ES2 $+0.0625$ ($P = 0.0055$), HCC44 $+0.0649$ ($P = 0.0020$); vs.\ Ridge-T (1/3 met): A549 $+0.0154$ ($P = 0.112$), ES2 $+0.0361$ ($P = 0.011$), HCC44 $+0.0289$ ($P = 0.032$). 3.1: LOGO $+0.1452$ ($< 0.15$ bar, $P \le 0.002$) with $\mathrm{CI}_{\mathrm{lo}} = 0.0779$ ($\ge 0.05$ PASS); C1 $+0.0189$ ($< 0.05$); C2 $+0.0790$ ($\ge 0.03$ PASS); CRISPR $4.5\times$ 5-MLP ($P = 0.001$), C3 0.1920",
                r"\textbf{NOT MET (Sub-criteria)} --- Strong CRISPR/C2/C3 \& 2/3 Direct LOCO; LOGO/C1 below bar",
            ],
            [
                "2.2",
                r"Cancer U2OS $\to$ primary HUVEC zero-shot ($\rho \ge 0.20$, $P \le 0.001$, mAP $+0.05$)",
                r"Unseen CRISPR OpenPhenom Mantel $\rho = 0.2462$ ($P = 0.001$); unseen cmpd $\rho = 0.0141$ ($P = 0.057$, NS); MOA mAP 0.1288 ($+0.068$ vs.\ Cyto 0.061; Ridge 0.1793)",
                r"\textbf{PASS (Genetic)} --- Chemical ZS not significant",
            ],
            [
                "2.3",
                r"ID $[87\%, 95\%]$; LOCO $\ge 82\%$, shortfall reduction $\ge 50\%$ vs.\ naive; ID $\rho \ge 0.25$; 25\% abst.\ $\ge 15\%$",
                r"Standard ID 88.8\% ($W = 1.559$, ID $\rho = 0.466$) \& strict MD5-odd 89.1\% ($W = 1.557$) PASS; LOCO Tgt-Cal 88.3\% (A549 88.5\%, HUVEC 86.4\% on $n = 624$; shortfall $-94.1\%$; LOCO $\rho = 0.168$); strict val-only HUVEC ($n = 113$): 75.5\% HUVEC ($W = 2.472$), 87.3\% pooled ($W = 5.481$, shortfall $-90.4\%$); abst.\ 8.7\%/13.0\% ($< 15\%$); \textbf{Pure ZS 16.9\% (strict val-only 13.5\%) FAIL}",
                r"\textbf{FAILURE MODE 1} --- ZS/CovShift FAIL; abst.\ $< 15\%$",
            ],
            [
                "3.2",
                r"Router gain $\ge +0.02$ vs.\ concat/ensemble \& gate-diff $P \le 0.01$",
                r"Gain $\ge +0.02$ \textbf{NOT MET} (1-seed Gated vs.\ Flat $|\Delta\mathrm{skill}| \le 0.0027$, two-sided $P = 0.19\text{--}0.95$); Mito vs.\ DNA 10k-perm $P = 0.0002$ ($< 0.01$, Slot 3 = 0) PASS",
                r"\textbf{NOT MET (+0.02 Gain)} / \textbf{PASS (Routing Divergence)}",
            ],
            [
                "3.3",
                r"Viable ($\text{modZ} \ge -1$, $n = 763$; YAML rel.\ count 0.75): skill $\ge 0.05$, cos.\ $\ge 0.15$ \& $P \le 0.001$",
                r"Viability AUROC 0.842 ($\text{modZ} < -2$); viable raw skill $-0.257$ (In) / $-0.004$ (ZS); resid.\ cos.\ 0.0685 ($P = 0.001$) / 0.0501 ($P = 0.034 > 0.001$; both $< 0.15$ bar); Ridge (0.109) leads raw 128D",
                r"\textbf{NOT MET (Amp./Skill)} --- Viability \& In-A549 sign positive; amp.\ $< 0.15$",
            ],
            [
                "4.1",
                r"Top-20 overlap $\ge 60\%$ (12/20) \& Top-20 Spearman $\rho \ge 0.75$",
                r"Pub ($n = 5{,}550$) vs.\ P34OW ($n = 2{,}996$): Top-20 = 4/20 ($20\% < 60\%$) \& \textbf{Top-20 $\rho = 0.531$} ($< 0.75$; jointly passing $n = 2{,}951$ $\rho_{\mathrm{both}} = 0.613$); P34OW vs.\ P3OW ($n = 5{,}558$) Top-20 = 0/20 ($\rho_{\mathrm{top20}} = -0.45$, $\rho_{\mathrm{both}} = 0.32$)",
                r"\textbf{FAILURE MODE 3 (NOT MET)} --- Crowding \& inter-plate sensitivity",
            ],
            [
                "4.2",
                r"Safety guardrails ($\hat{s} \ge 0.80$), CAD filter, Lyso = NaN \& negative controls",
                r"928 strict CADs \& sirolimus blocked; \textit{SDHB}/\textit{MTOR}/\textit{GPX4}/\textit{OPA1}/\textit{MFN2} reproduced; 42/50 (84.0\%) extreme-dose pile-up \& target-prior shortcuts curated",
                r"\textbf{PASS} --- Guardrails \& curation established",
            ],
            [
                "4.3",
                r"Air-gapped GSE309480 $\leftrightarrow$ L1000 enrichment ($P \le 0.05$ \& $\mathrm{OR} \ge 1.8$)",
                r"18-stratum $\mathrm{OR}_{\mathrm{MH}} = 0.790$ ($< 1.8$, $P = 0.855$); filter-passing $n = 1{,}061$ CMap50 $\rho = -0.032$ ($P = 0.294$), CLEAR rev.\ $\rho = -0.036$ ($P = 0.239$); Q1 34 obs.\ vs.\ 40.1 exp.",
                r"\textbf{FAILURE MODE 2 (NOT MET)} --- Weak coupling; post-hoc 2D Q1",
            ],
            [
                "4.4*",
                r"Post-hoc endogenous audit (not in YAML): cross-date PeriMito, OOD $\tau \to 0$ \& CCCP",
                r"PeriMito OW P34 $-0.704$ \& P3 $-0.226$ ($P = 0.010$; P3 raw nobg $+0.021$); $d_{\mathrm{Mahal}} = 21.27\text{--}25.92 \to \tau = 0$; well-level CCCP 5/5 neg.\ vs.\ single-cell $+35.5\%$",
                r"\textbf{POST-HOC AUDIT} --- Well-level sign \& OOD safety; dual-granularity rule",
            ],
        ],
        "note_tex": (
            r"Note: \texttt{configs/go\_nogo\_gates.yaml} defines 17 individual pre-specified gates (0.1--0.5, 1.1--1.3, 2.1--2.3, 3.1--3.3, and 4.1--4.3, summarized in 13 display rows with Gate 0.4 separated); row 4.4$^{\ast}$ documents a post-hoc endogenous replication audit not present in the YAML file. Failure Modes 1--3 align sequentially with the Main Manuscript: Gate 2.3 = Failure Mode 1 (cross-lineage "
            r"conformal miscalibration), Gate 4.3 = Failure Mode 2 (weak wet-lab imaging--transcriptome coupling), and "
            r"Gate 4.1 = Failure Mode 3 (patient iPSC colony-crowding and inter-plate baseline sensitivity). Pre-specified "
            r"numeric bars from \texttt{configs/go\_nogo\_gates.yaml} are shown explicitly alongside empirical values where "
            r"sub-criteria were missed. Abbreviations: EB-limma, empirical-Bayes limma-trend; DEGs, differentially expressed "
            r"genes; MWU, Mann--Whitney \textit{U}; VIF, variance inflation factor; OXPHOS, oxidative phosphorylation; ED, "
            r"energy distance; EnvBin, local-density-stratified MSE; 5-MLP, 5-member multilayer perceptron; LOGO/LOCO, "
            r"leave-one-gene-group-out / leave-one-cell-line-out; ID, in-domain; ZS, zero-shot; Tgt-Cal, target-lineage "
            r"recalibrated; OW, overlap-weighted; CAD, cationic amphiphilic drug; $\mathrm{OR}_{\mathrm{MH}}$, "
            r"Cochran--Mantel--Haenszel odds ratio; NS, not significant."
        ),
    }

    # Supplementary Table 2 — Extended Tier-1 Single-Cell Benchmark (TableS1a)
    s1a = _read_csv_rows("TableS1a_Tier1_SingleCell_Benchmark.csv")
    t_2_rows = []
    for r in s1a:
        mname = _tex_esc(r["model"].replace("_", " "))
        if "WarmStart" in mname:
            mname = rf"\textbf{{{mname}}}"
        elif "SurvivalCytotoxOnly" in mname:
            mname = rf"\textit{{{mname}}}"
        mse_110 = f"{float(r['all_110d_full_mean_mse']):.4f}" if r.get("all_110d_full_mean_mse") not in ("", None) else "---"
        t_2_rows.append([
            mname,
            f"{float(r['all_10d_ed']):.4f} / {float(r['active50_10d_ed']):.4f}",
            f"{float(r['active50_10d_sw2']):.4f}",
            f"{float(r['active50_10d_mmd']):.4f}",
            f"{float(r['active50_10d_mean_1d_w1']):.4f}",
            f"{float(r['active50_10d_env_bin_mse']):.4f}",
            f"{float(r['active50_10d_sinkhorn']):.3f}",
            f"{float(r['all_10d_bures']):.4f}",
            f"{float(r['all_4d_ipsc_ed']):.4f} / {mse_110}",
        ])
    t_2 = {
        "tex_table_num": "2",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 2. ",
        "caption_tex": (
            r"Extended Tier-1 single-cell distributional benchmark across 1,506,605 real cells (113 unseen test conditions / "
            r"57 active Top-50\%; 9 models including All/Active 10D ED, Active Sliced-$W_2$, Multi-RBF MMD, Mean 1D-$W_1$, "
            r"Env-Density MSE [EnvBin], sharp-$\varepsilon$ Sinkhorn, All-Test Bures covariance, and 4D iPSC ED / 110D Full "
            r"Mean MSE; decoupled cytotoxicity AUROC in Note; full 15-column dataset in Source Data sheet \texttt{Fig2\_Tier1\_SC})."
        ),
        "col_widths": [1743, 1260, 760, 760, 780, 820, 860, 780, 1640],
        "col_aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C"],
        "font_pt": 7.4,
        "headers": [
            "Model",
            r"All / Act.\ ED ($\downarrow$)",
            r"SW2 ($\downarrow$)",
            r"MMD ($\downarrow$)",
            r"1D-$W_1$ ($\downarrow$)",
            r"EnvBin ($\downarrow$)",
            r"Sinkhorn ($\downarrow$)",
            r"Bures ($\downarrow$)",
            r"4D ED / 110D MSE",
        ],
        "rows": t_2_rows,
        "note_tex": (
            r"Note: Lower values indicate better alignment; dashes (---) in 110D MSE indicate baselines B1--B7 were "
            r"instantiated only on the 10D core and 4D iPSC subspaces (on 110D full observed space, WarmStart improved Mean "
            r"MSE over B0 [0.2310 vs.\ 0.2932] and Scratch [0.3023], while trailing B0 on 110D 1D-$W_1$ [0.3264 vs.\ 0.3111] "
            r"and SW2 [0.4724 vs.\ 0.4563]). Baselines: B0, zero-shift; B1, lineage--dose mean; \textit{B2 "
            r"SurvivalCytotoxOnly}, measured-survival cytotoxicity oracle (lowest overall and active 10D ED and most distributional metrics except MMD, EnvBin, and Bures); "
            r"B3, ridge regression; B5, mean--variance MLP; B6, Gaussian affine OT (Bures--OT); B7, conditional Monge-Gap "
            r"neural OT [13]. WarmStart (3-member warm-started ensemble vs.\ 1-seed B3--B7 and Scratch) leads all non-oracle "
            r"models on All/Active 10D ED ($P = 0.0005 / 0.0015$; Holm-adjusted across the eight paired tests for Gates 1.1--1.3: $P_{\mathrm{Holm}} = 0.0040 / 0.0105$), "
            r"10D Mean MSE (vs.\ Gate 1.1 comparator B6, $P = 0.0195$, $P_{\mathrm{Holm}} = 0.0975$; B3 mean also 0.4930; unconditional B1 descriptive MSE 0.4629), Q10/Q90 Tail MAE (0.6586 vs.\ B6 0.7081, $P = 0.0130$, "
            r"$P_{\mathrm{Holm}} = 0.078$), SW2, MMD, 1D-$W_1$, NucBin (0.7309 vs.\ B6 0.8434), and 4D iPSC ED. Decoupled "
            r"survival-head unseen cytotoxicity discrimination: WarmStart severe ($< 0.50$, $17/113$ conditions) AUROC = "
            r"0.964 and moderate ($< 0.70$, $25/113$) AUROC = 0.900 (entity $\rho = 0.522$, MAE = 0.144), versus Scratch "
            r"0.875 and 0.860 ($\rho = 0.494$, MAE = 0.187). On EnvBin ($n = 34$ valid active conditions across 22 entities), "
            r"WarmStart (0.4190) did not differ significantly from B6 (0.4620, $P = 0.229$), while unconditional B1 (0.3832) and B0 (0.3941) had lower descriptive MSE. "
            r"B6 retains lower Bures covariance, and active sharp-$\varepsilon$ Sinkhorn [29] is NS vs.\ B3 ($P = 0.316$; all-test vs.\ B3 $P = 0.752$) and vs.\ B6 ($P = 0.171$); neither composite Gate 1.2 nor Gate 1.3 was met. "
            r"Additive $2 \times 2$ + OT three-seed factorial ablation (\texttt{tier1\_single\_cell\_factorial\_ablation\_20261228.json}, seeds 42/142/242, 25 epochs; complete 15-variant breakdown in Source Data sheet \texttt{Fig2\_Tier1\_SC}): "
            r"1-seed Scratch\_UOT (mean $\pm$ SD: All/Act.\ ED $0.8171 \pm 0.0340 / 1.2274 \pm 0.0360$, MSE $0.5400 \pm 0.0248$, severe AUROC $0.8860 \pm 0.0218$) vs.\ "
            r"1-seed WarmStart\_UOT ($0.7326 \pm 0.0382 / 1.1498 \pm 0.0526$ [all 3 seeds beat B3 at $P \le 0.0055$], MSE $0.4621 \pm 0.0207$, severe AUROC $0.9589 \pm 0.0134$); "
            r"3-Ens Scratch\_UOT ($0.7872 / 1.2028$, MSE $0.5166$, AUROC $0.8922$) vs.\ 3-Ens WarmStart\_UOT ($0.6900 / 1.1055$, MSE $0.4348$ [$P = 0.0300$ vs.\ 3-Ens Scratch], AUROC $0.9645$); "
            r"and 3-Ens WarmStart\_BalOT ($\rho = 1.0$, identical survival-head supervision: $0.6864 / 1.0996$, cytotoxic ED $1.5531$ vs.\ $1.5708$, MSE $0.4262$, All Tail $0.4752$ vs.\ $0.4922$, AUROC $0.9663$; statistically indistinguishable from UOT on test ED $P = 0.56\text{--}0.58$, whereas UOT lowers 1-seed SD $0.0382$ vs.\ $0.0556$)."
        ),
    }

    # Supplementary Table 3 — Harmonized 128D Corpus & Tier-2 / Cross-Lineage / Conformal Summary (TableS1b)
    t_3 = {
        "tex_table_num": "3",
        "caption_title": "Supplementary Table 3. ",
        "caption_tex": (
            r"Harmonized 128-dimensional public corpus inventory (161,407 profiles across 5 lineages and 7 cohorts; 100\% "
            r"runtime Lyso [124:127] = NaN) and Tier-2 single-seed (MF-Flat vs.\ MF-Gated), 5-ensemble, LINCS A549, primary "
            r"HUVEC, and split conformal benchmark summary (complete 108-row JSON-backed breakdown in Source Data sheet "
            r"\texttt{Fig4\_Fig6\_Tier2\_CrossLin})."
        ),
        "col_widths": [2053, 1680, 950, 2360, 2360],
        "col_aligns": ["L", "L", "C", "L", "L"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.32in}"
            r">{\raggedright\arraybackslash}p{1.06in}"
            r">{\centering\arraybackslash}p{0.62in}"
            r">{\raggedright\arraybackslash}p{1.54in}"
            r">{\raggedright\arraybackslash}p{1.54in}@{}"
        ),
        "tex_tabcolsep_pt": 4.0,
        "tex_font_cmd": r"\scriptsize",
        "font_pt": 7.8,
        "group_rows": {0, 9},
        "headers": ["Cohort / benchmark", "Lineage / modality", r"Size ($n$)", "Active dims / 1-Seed / baseline", "5-Ens / verified outcome"],
        "rows": [
            [r"\textbf{Part A: Harmonized 128D public Cell Painting cohorts (Lyso [124:127] = NaN locked)}", "", "", "", ""],
            ["cpg0016 JUMP-CP CRISPR", "U2OS (CRISPR KO)", "7,944", r"120/128 (112 PCs + 8 anchors)", r"100\% Lyso = NaN"],
            ["cpg0016 JUMP-CP ORF", "U2OS (ORF OE)", "12,029", r"120/128 (112 PCs + 8 anchors)", r"100\% Lyso = NaN"],
            ["cpg0016 JUMP-CP Compound", "U2OS (Compound)", "118,698", r"120/128 (112 PCs + 8 anchors)", r"100\% Lyso = NaN"],
            ["RxRx3-core CRISPR", "Primary HUVEC (CRISPR)", "734", r"28 ident.\ PCs + anchors ($\le 36/128$)", r"100\% Lyso = NaN"],
            ["RxRx3-core Compound", "Primary HUVEC (Cmpd)", "13,083", r"28 ident.\ PCs + anchors ($\le 36/128$)", r"100\% Lyso = NaN"],
            ["LINCS Cell Painting (6-dose)", "A549 (6 doses)", "8,562", r"102 ident.\ PCs + anchors ($\le 110/128$)", r"100\% Lyso = NaN"],
            ["Cell Health (70-endpoint)", "A549 / ES2 / HCC44", "357", r"19 ident.\ PCs + 4 summ.\ + anchors ($\le 31/128$)", r"100\% Lyso = NaN"],
            [r"\textbf{Total public corpus}", r"\textbf{5 lineages / 7 cohorts}", r"\textbf{161,407}", r"\textbf{$\le 31\text{--}120/128$ active obs.\ dims}", r"\textbf{100\% NaN verified}"],
            [r"\textbf{Part B: Tier-2 single-seed (Flat vs.\ Gated), 5-ensemble, cross-lineage, and split conformal summary}", "", "", "", ""],
            ["Track 1 Cell Health LOGO", "44 HGNC groups", "324", r"Ridge-T 0.1092 / MLP-T 0.0940 (Leg.\ MF 0.0266)", r"\textbf{MF 0.1452} ($P \le 0.002$)"],
            ["Track 1 Double-OOD LOCO", "A549 / ES2 / HCC44", "324", "Ridge-Dir 0.079/0.041/0.045; Ridge-T 0.093/0.067/0.081", r"\textbf{0.108 / 0.104 / 0.110} (A549 NS)"],
            ["Track 2 cpg0016 CRISPR", "U2OS 3-prior unseen", "1,095", r"5-MLP 0.0110; 1S Flat 0.0296 vs.\ Gated 0.0321", r"\textbf{MF-5E 0.0495} (6D 0.1124, $P = 0.001$)"],
            ["Track 2 cpg0016 ORF", "U2OS 3-prior unseen", "1,804", r"5-MLP $-0.0094$; 1S Flat 0.0009 vs.\ Gated 0.0006", r"\textbf{MF-5E} $\bm{+0.0023}$ ($P = 0.001$)"],
            ["Track 2 cpg0016 C1", "U2OS structure-only", "17,836", r"5-MLP 0.0468; 1S Flat 0.0541 vs.\ Gated 0.0543", r"\textbf{MF-5E 0.0657} (6D 0.1352, $P = 0.001$)"],
            ["Track 2 cpg0016 C2", "U2OS unseen cmpd--target", "37", r"5-MLP 0.0964; 1S Flat 0.1291 vs.\ Gated 0.1283", r"\textbf{MF-5E 0.1754} ($P = 0.001$)"],
            ["Track 2 cpg0016 C3", "U2OS full 3-prior", "625", r"5-MLP 0.0905; 1S Flat 0.1576 vs.\ Gated 0.1550", r"\textbf{MF-5E 0.1920} (6D 0.2764, $P = 0.001$)"],
            ["Track 3 LINCS A549 6-Dose", "170 unseen drugs", "1,020", "Oracle 0.224; Ridge 0.109; Dose-only 0.066; MLP 0.012", r"MF In 0.047 / ZS $-0.002$; Viab.\ \textbf{0.842}; cos 0.069/0.050"],
            ["Track 4 Primary HUVEC", "OpenPhenom / 128D", "733 / 110 / 229", r"CRISPR 128D Ridge 0.026 vs.\ MF 0.025; Cmpd Mantel 0.014 (NS)", r"CRISPR Mantel \textbf{0.222 / 0.246} ($P = 0.001$)"],
            ["Track 4 MOA Retrieval", "HUVEC / LINCS mAP", "204 / 170", r"Cyto 0.061 / 0.059; Meas.\ 0.049 / 0.078; \textbf{Ridge 0.179 / 0.129}", r"MF-Pre \textbf{0.129 / 0.084} ($P = 0.001$)"],
            ["Track 5 Conformal (ID)", r"U2OS Mondrian 90\%", "7,095", r"Width 1.08 SD (MD5-odd 1.09); 25\% abst.\ 8.7\%", r"\textbf{88.8\%} ($W = 1.559$); strict MD5-odd \textbf{89.1\%} ($W = 1.557$)"],
            ["Track 5 Conformal (LOCO)", r"A549 + HUVEC 90\%", "1,130", r"ZS 16.9\% (val-only 13.5\%); CovShift 49.0\%; Naive 61.4\%", r"\textbf{Tgt-Cal 88.3\%} (88.5\%/86.4\%); val-only \textbf{87.3\%} (88.5\%/\textbf{75.5\%}, $W = 5.481$)"],
        ],
        "note_tex": (
            r"Note: Part A spans five distinct cell lineages (SAGER donor sex: U2OS female, pooled-donor primary HUVEC [donor sex not disaggregated in public metadata], A549 male, ES2 female, and HCC44 female) across seven public "
            r"cohorts (357 Cell Health profiles comprise 324 knockouts across 44 HGNC clusters plus 33 controls). Active "
            r"observed dimension counts reflect train-calibrated subspace identifiability masking "
            r"(\texttt{harmonize\_128d\_manifest.json}: subspace observability $c_k \ge 0.45$ and train-split correlation "
            r"$r_k \ge 0.70$, retaining 112/112, 28/112, 102/112, and 19/112 identifiable residual PCs across cpg0016, "
            r"RxRx3-core, LINCS A549, and Cell Health, respectively, plus up to 8 physical anchors and 4 Cell Health "
            r"summary slots [120:123]). Of 734 harmonized RxRx3-core primary HUVEC CRISPR knockouts (Part A), 733 map to "
            r"OpenPhenom visual foundation embeddings [8, 9] (110 strictly unseen test knockouts); Track 4 evaluates OpenPhenom "
            r"Mantel alignment ($\tau \equiv 0$) across 733 all / 110 unseen CRISPRs and 229 unseen compounds, and structure-only MOA retrieval "
            r"mAP across 204 HUVEC and 170 LINCS annotated compounds. Compound test regimes: C1, structure-only unseen "
            r"compounds (no target annotations); C2, unseen compound--target pairs; C3, full three-prior unseen compounds. "
            r"Abbreviations: Ridge-T / MLP-T, JUMP-CP-transferred ridge regression / MLP; Ridge-Dir, directly trained ridge "
            r"(LOCO vs.\ Ridge-T $P = 0.112$ A549, $0.011$ ES2, $0.032$ HCC44); 5-MLP / MF-5E, 5-member MLP / MorphoFlow-Pre "
            r"ensembles; 1S, matched single-seed (two-sided $P = 0.19\text{--}0.95$); Leg.\ MF, legacy single-source prior "
            r"MorphoFlow; Cyto, cytotoxicity control; Meas., measured single-well Cell Painting; $W$, Winkler proper "
            r"interval score [36] at nominal 90\% coverage; ID, in-domain; ZS, zero-shot; CovShift, covariate-shift "
            r"reweighted [37]; Tgt-Cal, target-lineage recalibrated (998/1,130 = 88.3\% pooled: A549 903/1,020 = 88.5\%, HUVEC 95/110 = 86.4\% using the $n = 624$ non-test HUVEC union; additive strict sensitivity audit \texttt{track5\_conformal\_strict\_sensitivity\_20261228.json} verifies strict MD5-odd ID 89.15\% [$W = 1.557$] and strict validation-only $n = 113$ HUVEC 75.45\% [83/110, $W = 2.472$] / 87.26\% pooled [986/1,130, $W = 5.481$]); NS, not significant."
        ),
    }

    # Supplementary Table 4 — Top-20 Stage-A Safe Clinical Drugs (TableS2)
    s2 = _read_csv_rows("TableS2_Top50_Safe_Clinical_Drugs.csv", max_rows=20)
    t_4 = {
        "tex_table_num": "4",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 4. ",
        "caption_tex": (
            r"Top 20 Stage-A filter-passing Drug Repurposing Hub compounds (before manual curation) across all development phases ranked by air-gapped "
            r"4D rescue ($\le 10\ \mu$M physiological grid cap $7.454\ \mu$M, predicted survival $\ge 0.80$; full 50-compound "
            r"list in Source Data sheet \texttt{Fig7\_StageA\_Top50})."
        ),
        "col_widths": [2253, 2850, 900, 1100, 1200, 1100],
        "col_aligns": ["L", "L", "C", "C", "C", "C"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.55in}"
            r">{\raggedright\arraybackslash}p{1.95in}cccc@{}"
        ),
        "font_pt": 7.8,
        "headers": [r"Rank \& compound (split, phase)", "Annotated mechanism of action", r"Rank dose ($\mu$M)", "4D Rescue", "StructOnly", r"Pred.\ Surv."],
        "rows": [
            [
                f"\\#{r['stage_a_rank']} {_tex_esc(r['pert_iname'])} ({_tex_esc(r['split'])}, {_tex_esc(r['clinical_phase'] or 'Pre')})",
                _clean_moa(r["moa"]),
                f"{float(r['best_physiol_dose_uM']):.3g}",
                f"$+{float(r['rescue_frac']):.3f}$",
                f"${float(r['rescue_frac_struct_only']):+.3f}$",
                f"{float(r['pred_survival_ratio']):.3f}",
            ]
            for r in s2
        ],
        "note_tex": (
            r"Note: All listed compounds represent non-clinical \textit{ex vivo} screening records; MOA and phase strings "
            r"are reported verbatim from the Broad Drug Repurposing Hub [31] (where (\textit{R})-($-$)-rolipram is listed "
            r"as Phase 1 despite historical Phase 2 depression trials, thiostrepton \#2 is a veterinary-only topical "
            r"antibiotic, and enzalutamide \#19 and iguratimod \#12 carry teratogenic/pregnancy contraindications). "
            r"Unfiltered Stage-A audit caveats: (i) 42/50 (84.0\%) of Top-50 filter-passing compounds had predicted optima at extreme concentration bounds "
            r"($\le 0.05\ \mu$M [18/50, 36.0\%; 1 at exact $0.01\ \mu$M floor] or $\ge 3.7\ \mu$M [24/50, 48.0\%; 19 at exact $7.454\ \mu$M cap]), reflecting "
            r"low-toxicity Hill extrapolation rather than wet-lab dosing guidance; (ii) permissive 48-h survival screening "
            r"($\ge 0.80$; 380 cytotoxic MOAs have median $10\ \mu$M survival 0.853 vs.\ 0.916 non-cytotoxic) admits "
            r"cytotoxic or tumor-promoting agents (e.g., thiostrepton, SNX-2112, gemcitabine elaidate, TPA/PMA \#11, "
            r"CX-5461), requiring post-screen pharmacological curation; and (iii) all 9/9 $\mathrm{StructOnly} < 0$ Top-50 "
            r"entries plus rostafuroxine share Hub \textit{ATP1A1} target-prior annotation at $7.454\ \mu$M (noisy "
            r"secondary annotation on ciclopirox, artemether, bretylium, etacrynic acid, and chloroprocaine alongside "
            r"genuine cardenolides)."
        ),
    }

    # Supplementary Table 5 — All 25 Safe Repurposing Hub Launched Clinical Drugs (TableS2b)
    s2b = _read_csv_rows("TableS2b_Top25_Launched_FDA_Drugs.csv", max_rows=25)
    t_5 = {
        "tex_table_num": "5",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 5. ",
        "caption_tex": (
            r"All 25 Stage-A filter-passing Repurposing Hub Launched/Withdrawn catalog compounds (before manual curation) ranked by "
            r"air-gapped 4D rescue ($\le 10\ \mu$M cap, predicted survival $\ge 0.80$, including vitamin D pathway "
            r"secosteroids secalciferol, paricalcitol, and calcifediol sharing Hub vitamin D receptor [VDR] annotations; "
            r"Source Data sheet \texttt{Fig7\_FDA25})."
        ),
        "col_widths": [2253, 2850, 900, 1100, 1200, 1100],
        "col_aligns": ["L", "L", "C", "C", "C", "C"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.55in}"
            r">{\raggedright\arraybackslash}p{1.95in}cccc@{}"
        ),
        "font_pt": 7.8,
        "headers": [r"Launched rank (Stage-A) \& compound (split)", "Annotated mechanism of action", r"Rank dose ($\mu$M)", "4D Rescue", "StructOnly", r"Pred.\ Surv."],
        "rows": [
            [
                f"{idx_r} (\\#{r['stage_a_rank']}). {_tex_esc(r['pert_iname'])} ({_tex_esc(r['split'])})",
                _clean_moa(r["moa"]),
                f"{float(r['best_physiol_dose_uM']):.3g}",
                f"$+{float(r['rescue_frac']):.3f}$",
                f"${float(r['rescue_frac_struct_only']):+.3f}$",
                f"{float(r['pred_survival_ratio']):.3f}",
            ]
            for idx_r, r in enumerate(s2b, 1)
        ],
        "note_tex": (
            r"Note: Broad Drug Repurposing Hub [31] \texttt{Tier1\_Launched\_Clinical} catalog status encompasses active US "
            r"FDA-approved prescription drugs alongside ex-US prescription drugs (udenafil, iguratimod, proxyphylline, "
            r"clobetasone butyrate, flutrimazole; ouabain unapproved in US), veterinary-only topical antibiotic "
            r"thiostrepton (\#1, never approved for humans), globally withdrawn ingenol mebutate (\#13, withdrawn 2020; "
            r"romidepsin PTCL indication withdrawn 2021), oral nutraceutical mitoquinone (permanent phosphonium cation "
            r"bypassing N-based CAD), and vitamin D secosteroids sharing Hub \texttt{VDR} annotation ($1\alpha$-hydroxylated "
            r"agonist paricalcitol vs.\ inactive prohormone calcifediol and $24R,25$-$(\mathrm{OH})_2\mathrm{D}_3$ metabolite "
            r"secalciferol); MOA strings are verbatim from the Hub (note deferiprone carries noisy \texttt{UGT1A6} target "
            r"metadata). Among all 25 entries, 22/25 (88.0\%) had predicted optima at extreme concentration bounds ($\le 0.05\ \mu$M or $\ge 3.7\ \mu$M; 11/25 at exact $0.01$ or $7.454\ \mu$M endpoints) and 7/25 carry "
            r"$\mathrm{StructOnly} < 0$ (\textit{ATP1A1} cluster). All records are strictly non-clinical; cytotoxic, "
            r"withdrawn, cardenolide, or teratogenic entries (thiostrepton, iguratimod, digoxin, ouabain, enzalutamide, "
            r"romidepsin, deferiprone, ingenol mebutate) require curation or \textit{ex vivo}-only restriction as in Main Table 2."
        ),
    }

    # Supplementary Table 6 — All 34 Q1 Dual-Modal Hypotheses (TableS3)
    s3 = _read_csv_rows("TableS3_Q1_DualModal_Imaging_x_L1000_CLEAR.csv")
    t_6 = {
        "tex_table_num": "6",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 6. ",
        "caption_tex": (
            r"All 34 air-gapped Q1 dual-modal hypotheses intersecting Stage-A imaging Top-15\% ($\ge 0.0909$) "
            r"with L1000 TFEB/CLEAR signed reversal Top-25\% ($\ge 0.64465$; Source Data sheet \texttt{Fig7\_Q1\_DualModal34})."
        ),
        "col_widths": [2303, 2650, 1000, 1050, 1000, 1400],
        "col_aligns": ["L", "L", "C", "C", "C", "C"],
        "tex_col_spec": (
            r"@{}>{\raggedright\arraybackslash}p{1.60in}"
            r">{\raggedright\arraybackslash}p{1.85in}cccc@{}"
        ),
        "font_pt": 7.6,
        "headers": ["Q1 compound (split, phase)", "Mechanism of action", r"Img.\ Resc.", "StructOnly", "CMap50 Z", r"CLEAR Rev.\ (Glob)"],
        "rows": [
            [
                f"{_tex_esc(r['pert_iname'])} ({_tex_esc(r['split'])}, {_tex_esc(r['clinical_phase'] or 'Pre')})",
                _clean_moa(r["moa"]),
                f"$+{float(r['rescue_frac']):.3f}$",
                f"${float(r['rescue_frac_struct_only']):+.3f}$",
                f"${float(r['cmap_rev_z_top_50']):+.2f}$",
                f"$+{float(r['clear_lyso_signed_reversal_z']):.2f}$ (${float(r['clear_lyso_global_activation_z']):+.2f}$)",
            ]
            for r in s3
        ],
        "note_tex": (
            r"Note: MOA strings are reported verbatim from the Broad Drug Repurposing Hub [31] (note apalutamide lacks a "
            r"linked Hub \texttt{AR} target edge so $\mathrm{Img.\ Resc.} \equiv \mathrm{StructOnly}$, rimexolone is "
            r"market-discontinued, and eugenol/oxybenzone carry reporter-assay \texttt{AR}/\texttt{LIPE} annotations). "
            r"Post-hoc 2D intersection over $n = 1{,}061$ filter-passing joined compounds ($n = 34$ observed vs.\ "
            r"expected 40.1 under independence, Fisher $\mathrm{OR} = 0.78$, $P = 0.24$; 23/34 = 67.6\% had predicted optima at extreme concentration bounds ($\le 0.05\ \mu$M or $\ge 3.7\ \mu$M; 5/34 at exact $0.01$ or $7.454\ \mu$M endpoints); rimexolone sits on the exact 75th-percentile threshold 0.64465, displayed as $+0.64$). All entries "
            r"are non-clinical; cytotoxic, teratogenic, or pregnancy-contraindicated agents (SNX-2112, romidepsin, "
            r"merimepodib, seocalcitol, E-2012, apalutamide, capecitabine, fluticasone propionate, docetaxel, ostarine, "
            r"AZD3514, ribavirin, cyproterone acetate) are curated out or restricted strictly to \textit{ex vivo} probing (Main Table 2)."
        ),
    }

    # Supplementary Table 7 — Expression-Verified Held-Out Whole-Proteome CRISPR KO & ORF Modifiers (TableS4 + GSE309480)
    s4_all = _read_csv_rows("TableS4_Top30_Safe_CRISPR_and_ORF.csv")
    wt_fpkm_map = {str(g): float(w) for g, w in zip(z7["s4_genes"], z7["s4_wt_fpkm"])}
    rq_fpkm_map = {str(g): float(m) for g, m in zip(z7["s4_genes"], z7["s4_mut_fpkm"])}
    contraind_set = {"SUCLG2", "PPT2", "LAPTM4A", "SLC24A5", "FXYD4", "ATP4B"}
    t_7_rows = []
    for r in s4_all:
        if r["split"] not in ("test", "val"):
            continue
        gnm = r["gene_symbol"]
        wf = wt_fpkm_map.get(gnm, float("nan"))
        mf = rq_fpkm_map.get(gnm, float("nan"))
        if gnm in contraind_set or not (math.isfinite(wf) and math.isfinite(mf) and wf >= 1.0 and mf >= 1.0):
            continue
        t_7_rows.append([
            rf"\#{r['safe_modality_rank']} \textit{{{_tex_esc(gnm)}}} ({_tex_esc(r['modality'].upper().replace('_', ' '))})",
            _tex_esc(r["split"]),
            f"{wf:.1f} / {mf:.1f}",
            f"$+{float(r['rescue_frac']):.3f}$",
            f"${float(r['delta_PeriMito']):+.3f}$",
            f"{float(r['pred_survival_ratio']):.3f}",
            f"{float(r['lineage_cos_agree_4d']):.3f}",
        ])
    t_7 = {
        "tex_table_num": "7",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 7. ",
        "caption_tex": (
            r"Expression-verified ($\mathrm{FPKM} \ge 1$ in GSE309480 WT and \textit{NLRP7}-R693Q iPSCs [17]) and "
            r"non-contraindicated held-out (test / validation) whole-proteome CRISPR KO and ORF modifiers from the "
            r"Stage-A Top-30 per modality (complete unfiltered 60-perturbation list with FPKM and curation flags in "
            r"Source Data sheet \texttt{Fig7\_CRISPR\_ORF})."
        ),
        "col_widths": [2253, 850, 1550, 1150, 1250, 1150, 1200],
        "col_aligns": ["L", "C", "C", "C", "C", "C", "C"],
        "tex_col_spec": r"@{}>{\raggedright\arraybackslash}p{1.65in}cccccc@{}",
        "tex_arraystretch": 0.92,
        "font_pt": 7.8,
        "headers": [
            r"Rank, gene \& modality",
            "Split",
            "WT / R693Q FPKM",
            "4D Rescue",
            r"$\Delta$PeriMito (SD)",
            r"Pred.\ Surv.",
            "Lineage Cos.",
        ],
        "rows": t_7_rows,
        "note_tex": (
            r"Note: Lineage Cos.\ denotes the mean cosine similarity between the pure-shared zero-shot ($\tau = 0$) 4D "
            r"vector and lineage-adapted 4D predictions across the four trained cancer lineages (U2OS, A549, ES2, HCC44). "
            r"Applying GSE309480 baseline expression ($\mathrm{FPKM} \ge 1$ in both WT and R693Q iPSCs) and Mendelian "
            r"contraindication filters excludes held-out entries that are unmapped/unexpressed (\textit{FXYD4} \#5, "
            r"\textit{ATP4B} \#26), melanocyte-ectopic low-expression (\textit{SLC24A5} \#16, 2.0/2.0 FPKM), core "
            r"tricarboxylic-acid enzyme (\textit{SUCLG2} \#15), or lysosomal-storage / lysosomal-membrane knockouts "
            r"(\textit{PPT2} \#23 neuronal ceroid lipofuscinosis; \textit{LAPTM4A} \#12), alongside train-split "
            r"\textit{SPAM1} \#2, \textit{HEXB} \#3, and \textit{SRY} \#24 (all documented in Source Data sheet "
            r"\texttt{Fig7\_CRISPR\_ORF}). Note that the nine ORF overexpression entries listed above sit near the zero-shift noise floor "
            r"($+0.006$ to $+0.016$; the full Top-30 ORF list in Source Data spans $+0.006$ to $+0.017$), and unseen whole-proteome MitoCarta3.0 [32] AUROC is 0.42--0.54 (matching the "
            r"empirical U2OS Cell Painting ceiling 0.500)."
        ),
    }

    # Supplementary Table 8 — Endogenous 10-Plate 645,319-Cell Raw 16-Bit Patient iPSC Summary (TableS6)
    s6_csv = _read_csv_rows("TableS6_Endogenous_iPSC_10Plate_Audit_and_Gate41.csv")
    primary_axis_by_plate = {
        "20250605_P2_TMRM": ["TMRM"],
        "20250605_P3_Mito": ["PeriMito"],
        "20250605_P4_Lyso": ["PeriLyso"],
        "20250605_P5_JC1_CCCP": ["JC1_LogRG"],
        "20250605_P6_JC1": ["JC1_LogRG", "JC1_Red", "JC1_Green"],
        "20250613_P21_Calcein": ["CalceinAM"],
        "20250613_P22_MitoSOX": ["MitoSOX"],
        "20250618_P33_EdU": ["EdU"],
        "20250618_P34_MitoLyso": ["NucArea", "NucEcc", "NucSol", "PeriMito", "PeriLyso"],
        "20250618_P35_Caspase3": ["Caspase3"],
    }
    t_8_rows = []
    for r in s6_csv:
        ptag = r["plate_tag"]
        ax = r["axis"]
        if ax not in primary_axis_by_plate.get(ptag, []):
            continue
        m8_p = e8_json["module1_multiplate_10plate_audit"][ptag]["matching_local8d"]
        neff_w = float(m8_p["overlap_neff_ctrl"])
        neff_r = float(m8_p["overlap_neff_trt"])
        p_disp = _tex_esc(ptag.replace("_", " "))
        ax_disp = _tex_esc(ax)
        if ptag == "20250613_P22_MitoSOX" and ax == "MitoSOX":
            ax_disp = r"MitoSOX$^{\ast}$"
        elif ptag == "20250605_P5_JC1_CCCP" and ax == "JC1_LogRG":
            ax_disp = r"JC1\_LogRG$^{\dagger}$"
        t_8_rows.append([
            p_disp,
            f"{int(r['n_wt']):,} / {int(r['n_r693q']):,} ({float(r['density_ratio_rq_over_wt']):.2f}$\\times$)",
            f"{neff_w:,.1f} / {neff_r:,.1f} ({float(r['smd_overlap_jasa2018']):.4f})",
            ax_disp,
            f"${float(r['unmatched_softmad_dmed']):+.3f}$",
            f"${float(r['overlap_softmad_dmed']):+.3f}$ [${float(r['overlap_softmad_ci95_lo']):+.3f}$, ${float(r['overlap_softmad_ci95_hi']):+.3f}$]",
            f"{float(r['overlap_softmad_p_fov_boot']):.3f}",
        ])
    t_8 = {
        "tex_table_num": "8",
        "fit_textwidth": True,
        "caption_title": "Supplementary Table 8. ",
        "caption_tex": (
            r"Endogenous 10-plate, 645,319-cell raw 16-bit iPSC (345,590 WT and 299,729 \textit{NLRP7}-R693Q from one patient and one non-isogenic control donor) conditional local-density matching summary "
            r"across all 10 microplates (including Kish effective sample sizes $N_{\mathrm{eff}}$, P6 JC-1 single-channel "
            r"deconvolution, and P22 column-batch audit; 1,115/1,120 QC-populated FOVs, overlap weighting [48] OW SMD "
            r"$\le 0.0065$, two-sided 200-draw FOV-refit bootstrap; all 49 plate $\times$ axis rows with BH-FDR $q$-values "
            r"in Source Data sheet \texttt{Fig8\_Endogenous\_10Plate})."
        ),
        "col_widths": [1803, 1600, 1400, 1000, 950, 1850, 800],
        "col_aligns": ["L", "C", "C", "C", "C", "C", "C"],
        "tex_col_spec": r"@{}>{\raggedright\arraybackslash}p{1.22in}cccccc@{}",
        "tex_arraystretch": 0.92,
        "font_pt": 7.5,
        "headers": [
            r"Plate \& date",
            r"WT / R693Q (FOV ratio)",
            r"OW $N_{\mathrm{eff}}$ (SMD)",
            "Axis",
            r"Unm.\ $\Delta$Med",
            r"OW matched (95\% CI)",
            r"2-sided $P$",
        ],
        "rows": t_8_rows,
        "note_tex": (
            r"Note: Shifts denote \textit{NLRP7}-R693Q minus WT in pre-matching linear WT-referenced Soft-MAD SDs "
            r"(descriptive conditional contrast at matched observed 8D endpoint colony geometry). Column 2 reports total QC-passing cell counts per genotype and (in parentheses) the R693Q/WT ratio of mean cells per QC-populated field of view (FOV) at imaging. Column 3 reports "
            r"overlap-weighted Kish effective sample sizes $N_{\mathrm{eff,WT}}$ / $N_{\mathrm{eff,R693Q}}$ and maximum "
            r"covariate SMD [49] (caliper matched pair counts appear in Source Data; note 95.8\%--97.2\% mutant "
            r"$N_{\mathrm{eff}}$ reduction on 29--35$\times$ imbalanced P34 and P33). Across all 49 plate $\times$ axis "
            r"OW tests, 30/49 satisfy Benjamini--Hochberg FDR $q < 0.05$ at archived $B = 200$ FOV-refit draws ($q = 0.021$ at $P = 0.010$; $P_{\min} = 0.010$ [61]); "
            r"an additive $B = 1{,}000$ FOV-refit sensitivity audit (\texttt{endogenous\_ipsc\_ow\_boot1000\_sensitivity\_20261228.json}, $P_{\min} = 0.0020$) confirmed exact point-estimate parity, lifted FDR passage to 32/49 ($q_{\min} = 0.0052$; P34 PeriMito $P = 0.0020$, P3 PeriMito $P = 0.0120$, P4 PeriLyso $P = 0.076$, P21 Calcein $P = 0.0020$, P35 Caspase3 $P = 0.0020$), and preserved every significance verdict. Across all 10 plates, FOV-clustered caliper bootstrap standard errors are $1.01\times\text{--}13.31\times$ larger than naive cell-pair bootstrap SEs. On P3 Mito, unadjusted shift is "
            r"$-0.079$ ($P = 0.424$; FOV-clustered caliper $P = 0.020$, $5.70\times$ SE inflation) and unsubtracted raw fluorescence before $71.6\ \mu$m-diameter disk background opening is "
            r"$+0.021$. On P6 JC-1, FOV-clustered caliper bootstrap gives $P = 0.146$ ($4.80\times$ SE inflation) for JC1\_Green ($-0.133$ SD) and "
            r"$P = 0.971$ for JC1\_Red ($+0.001$ SD); on P4 Lyso, FOV-clustered caliper gives $P = 0.090$ ($3.23\times$ SE inflation, $+0.083$ SD). "
            r"P21 Calcein ($2 + 2$ wells) shows both mutant wells (C02 $-0.232$, C03 $-0.853$) below both WT wells "
            r"(B02 $+0.172$, B03 $-0.141$; exact 4-well permutation $P_{\min} = 0.333$). $^{\ast}$P22 MitoSOX ($2 + 2$ "
            r"wells) has a $\sim$1.15 SD column-04 vs.\ column-05 offset creating a Simpson's-paradox pooled OW $-0.395$, "
            r"disqualifying P22. $^{\dagger}$Within-plate P5 JC1\_CCCP ($+0.248$, $P = 0.010$) matches baseline P6 "
            r"($+0.268$), whereas cross-plate CCCP (P5 vs.\ P6, 68,256 cells, no same-plate vehicle) lowers JC1\_LogRG "
            r"by $-0.989$ (WT) and $-0.857$ (R693Q; both $P = 0.002$). All 10 plates derive from $n = 1$ non-isogenic "
            r"46,XX PBMC-derived donor pair (1 well/genotype on 8/10 plates)."
        ),
    }

    return {
        1: t_1,
        2: t_2,
        3: t_3,
        4: t_4,
        5: t_5,
        6: t_6,
        7: t_7,
        8: t_8,
    }


# =============================================================================
# 5. Build Compilable LaTeX (.tex) + Pandoc LaTeX Streams (Main & SI)
# =============================================================================

def build_latex_files() -> Tuple[Dict[str, str], Dict[int, dict]]:
    """Generate compilable `manuscript_morphoflow_v2_en.tex` + `supplementary_morphoflow_v2_en.tex` AND Pandoc streams."""
    md_lines = MD_SRC.read_text(encoding="utf-8").splitlines()

    # Pass 1: Extract Main Figure Legends (`Fig. 1`..`Fig. 8`) & References (`1`..`52`)
    fig_captions_tex: Dict[int, str] = {}
    refs_tex: List[Tuple[str, str]] = []

    i = 0
    in_legends = False
    in_refs = False
    while i < len(md_lines):
        ln = md_lines[i].strip()
        if ln.startswith("## Figure legends") or ln.startswith("## Figure Legends"):
            in_legends, in_refs = True, False
            i += 1
            continue
        if ln.startswith("## References"):
            in_refs, in_legends = True, False
            i += 1
            continue
        if ln.startswith("## ") and not ln.startswith("### "):
            in_legends, in_refs = False, False
            i += 1
            continue

        if in_legends and re.match(r"^\*\*Fig(?:ure)?\.?\s+\d+\s*\|", ln):
            buf = [ln]
            i += 1
            while (
                i < len(md_lines)
                and md_lines[i].strip()
                and not re.match(r"^\*\*Fig(?:ure)?\.?\s+\d+\s*\|", md_lines[i].strip())
                and not md_lines[i].strip().startswith("## ")
                and md_lines[i].strip() != "---"
            ):
                buf.append(md_lines[i].strip())
                i += 1
            joined = " ".join(buf)
            mm = re.match(r"^\*\*Fig(?:ure)?\.?\s+(\d+)\s*\|\s*(.+?)\*\*\s*(.+)$", joined)
            assert mm is not None, f"Failed to parse Main Figure legend: {joined[:120]}"
            fnum = int(mm.group(1))
            title_t = md_inline_to_latex(mm.group(2).strip().rstrip(".") + ".", unbold_inline=True)
            raw_b = re.sub(r"\*\*([a-d])\*\*,\s*", lambda x: f"ZZZPTAG{x.group(1)}ZZZ ", mm.group(3).strip())
            body_t = md_inline_to_latex(raw_b, unbold_inline=True)
            body_t = re.sub(r"ZZZPTAG([a-d])ZZZ", r"\\textbf{\1},", body_t)
            body_t = body_t.replace(r"Diag SPD + r\_priv", r"Diag SPD + $r_{\mathrm{priv}}$")
            fig_captions_tex[fnum] = rf"\textbf{{{title_t}}} {body_t}"
            continue

        if in_refs:
            m_ref = re.match(r"^(\d+)\.\s+(.+)$", ln)
            if m_ref:
                rnum = m_ref.group(1)
                rbody_raw = m_ref.group(2).strip()
                urls: List[str] = []
                rbody_no_url = re.sub(
                    r"https?://\S+",
                    lambda u: (urls.append(u.group(0)) or f"ZZZURL{len(urls)-1}ZZZ"),
                    rbody_raw,
                )
                rbody_tex = md_inline_to_latex(rbody_no_url, unbold_inline=False)
                for ui, uval in enumerate(urls):
                    u_esc = uval.replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")
                    rbody_tex = rbody_tex.replace(f"ZZZURL{ui}ZZZ", rf"\url{{{u_esc}}}")
                refs_tex.append((rnum, rbody_tex))
        i += 1

    assert sorted(fig_captions_tex.keys()) == [1, 2, 3, 4, 5, 6, 7, 8], f"Expected Figs 1..8, got {sorted(fig_captions_tex.keys())}"
    assert len(refs_tex) == 61, f"Expected 61 references, got {len(refs_tex)}"

    # Pass 2: Walk main body preserving EXACT Nature Communications section order
    pure_tex_body: List[str] = []
    pandoc_tex_body: List[str] = []
    pandoc_prod_body: List[str] = []
    emitted_main_figs: List[int] = []
    emitted_tables: List[int] = []

    eq_counter = 0
    in_abstract = False
    skip_refs_body = False
    just_emitted_section = False
    just_emitted_equation = False
    i = 0

    def _emit_fig(fnum: int) -> None:
        rel_pdf = f"figures/main/{FIG_PATHS[fnum].with_suffix('.pdf').name}"
        cap_t = fig_captions_tex[fnum]
        fig_w = "0.94" if fnum in (1, 8) else "0.95"
        pure_tex_body.extend([
            r"\begin{figure}[t!]",
            r"\centering",
            rf"\includegraphics[width={fig_w}\textwidth]{{{rel_pdf}}}",
            rf"\caption{{{cap_t}}}",
            rf"\label{{fig:fig{fnum}}}",
            r"\end{figure}",
            "",
        ])
        pandoc_tex_body.extend([f"@@FIG_{fnum}@@", "", rf"@@FIGCAP_{fnum}@@ {cap_t}", ""])
        emitted_main_figs.append(fnum)

    while i < len(md_lines):
        ln = md_lines[i].strip()

        if ln.startswith(("## Figure legends", "## Figure Legends")):
            break

        if not ln or ln == "---":
            i += 1
            continue

        if ln.startswith(("# ", "**Author:**", "**Authors:**", "**Affiliation:**", "**Affiliations:**", "$^1$", "$^2$", "$^3$", "$^4$", "$^5$", "$^6$", "$^\\dagger$", "$^\\ast$")):
            i += 1
            continue

        if ln == "## Abstract":
            in_abstract = True
            skip_refs_body = False
            i += 1
            continue
        if in_abstract and not ln.startswith("## "):
            abs_tex = md_inline_to_latex(ln, unbold_inline=True)
            pure_tex_body.extend([r"\begin{abstract}", abs_tex, r"\end{abstract}", ""])
            pandoc_tex_body.extend(["@@ABSTRACT_HDR@@", "", f"@@ABSTRACT_BODY@@ {abs_tex}", ""])
            pandoc_prod_body.extend(["@@ABSTRACT_HDR@@", "", f"@@ABSTRACT_BODY@@ {abs_tex}", ""])
            in_abstract = False
            i += 1
            continue

        if ln.startswith("## ") and not ln.startswith("### "):
            sec_raw = ln[3:].strip()
            skip_refs_body = False
            if sec_raw == "References":
                pure_tex_body.append(r"\needspace{6\baselineskip}")
                pure_tex_body.append(r"\begin{thebibliography}{99}")
                pandoc_tex_body.extend([r"\section*{References}", ""])
                pandoc_prod_body.extend([r"\section*{References}", ""])
                for rnum, rtex in refs_tex:
                    pure_tex_body.append(rf"\bibitem{{ref{rnum}}} {rtex}")
                    pandoc_tex_body.extend([f"@@REF_{rnum}@@ {rtex}", ""])
                    pandoc_prod_body.extend([f"@@REF_{rnum}@@ {rtex}", ""])
                pure_tex_body.extend([r"\end{thebibliography}", ""])
                skip_refs_body = True
                i += 1
                continue

            sec_tex = md_inline_to_latex(sec_raw, unbold_inline=True)
            pure_tex_body.extend([r"\needspace{9\baselineskip}", rf"\section*{{{sec_tex}}}", ""])
            pandoc_tex_body.extend([rf"\section*{{{sec_tex}}}", ""])
            pandoc_prod_body.extend([rf"\section*{{{sec_tex}}}", ""])
            just_emitted_section = True
            just_emitted_equation = False
            i += 1
            continue

        if skip_refs_body:
            i += 1
            continue

        if ln.startswith("### "):
            sub_raw = ln[4:].strip()
            if sub_raw.startswith(("Well-level pretraining enables", "Single-cell distributional flow matching")):
                _emit_fig(1)
            elif sub_raw.startswith(("Foundation priors drive scaling", "Multimodal foundation priors drive scaling")):
                _emit_fig(3)
            elif sub_raw.startswith(("Cross-lineage transfer succeeds", "Cross-lineage transfer holds", "Cancer-to-primary transfer succeeds")):
                _emit_fig(5)
            elif sub_raw.startswith(("Density-matched shifts", "Density matching isolates", "Causal colony-density matching separates")):
                _emit_fig(7)
            sub_tex = md_inline_to_latex(sub_raw, unbold_inline=True)
            if not just_emitted_section:
                pure_tex_body.append(r"\needspace{5\baselineskip}")
            pure_tex_body.extend([rf"\subsection*{{{sub_tex}}}", ""])
            pandoc_tex_body.extend([rf"\subsection*{{{sub_tex}}}", ""])
            pandoc_prod_body.extend([rf"\subsection*{{{sub_tex}}}", ""])
            just_emitted_section = False
            just_emitted_equation = False
            i += 1
            continue

        if ln.startswith(("Resolving continuous single-cell", "Resolving single-cell neural ordinary differential equation", "Resolving single-cell neural ODE dynamics")):
            _emit_fig(2)
        elif ln.startswith(("Across 4,386 MOA-annotated Repurposing Hub compounds", "Across 4,386 MOA-annotated clinical drugs", "Across more than 4,000 MOA-annotated clinical drugs")):
            _emit_fig(4)

        m_tc = re.match(r"^\*\*Table (\d+)\s*\|", ln)
        if m_tc:
            tnum = int(m_tc.group(1))
            i += 1
            while i < len(md_lines):
                sn = md_lines[i].strip()
                if not sn or sn.startswith("|") or sn.startswith("> **Table Note"):
                    i += 1
                else:
                    break
            if tnum == 1:
                _emit_fig(6)
            elif tnum == 2:
                _emit_fig(8)
            pure_tex_body.extend([render_table_latex(tnum, MAIN_TABLES[tnum]), ""])
            pandoc_tex_body.extend([f"@@TABLE_{tnum}@@", ""])
            pandoc_prod_body.extend([f"@@TABLE_{tnum}@@", ""])
            emitted_tables.append(tnum)
            just_emitted_section = False
            just_emitted_equation = False
            continue

        if ln.startswith("$$") and ln.endswith("$$"):
            eq_counter += 1
            eq_inner = ln[2:-2].strip().replace("–", "-")
            pure_tex_body.extend([
                r"\begin{equation}",
                eq_inner,
                r"\end{equation}",
                "",
            ])
            pandoc_tex_body.extend([
                f"@@EQ_{eq_counter}@@",
                "",
                f"$${eq_inner}$$",
                "",
            ])
            pandoc_prod_body.extend([
                f"@@EQ_{eq_counter}@@",
                "",
                f"$${eq_inner}$$",
                "",
            ])
            just_emitted_section = False
            just_emitted_equation = True
            i += 1
            continue

        p_tex = md_inline_to_latex(ln, unbold_inline=True)
        if just_emitted_equation and re.match(r"^(?:where|with|paired|averaged|\(returning|Single-cell inference|requiring)\b", ln):
            pure_tex_body.extend([r"\noindent " + p_tex, ""])
        else:
            pure_tex_body.extend([p_tex, ""])
        pandoc_tex_body.extend([p_tex, ""])
        pandoc_prod_body.extend([p_tex, ""])
        just_emitted_section = False
        just_emitted_equation = False
        i += 1

    pandoc_prod_body.extend([r"\section*{Figure legends}", ""])
    for fnum in range(1, 9):
        pandoc_prod_body.extend([rf"@@FIGCAP_{fnum}@@ {fig_captions_tex[fnum]}", ""])

    assert emitted_main_figs == [1, 2, 3, 4, 5, 6, 7, 8], f"Expected emitted Main Figs [1..8], got {emitted_main_figs}"
    assert emitted_tables == [1, 2], f"Expected emitted Main Tables [1, 2], got {emitted_tables}"

    doc_title_plain = (
        "Air-gapped multimodal flow matching defines cross-lineage transfer limits "
        "and hypotheses in *NLRP7*-mutant iPSCs"
    )
    for ln0 in md_lines[:5]:
        if ln0.startswith("# "):
            doc_title_plain = ln0[2:].strip()
            break
    doc_title_tex = md_inline_to_latex(doc_title_plain, unbold_inline=True)

    preamble_main = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[top=0.95in,bottom=0.95in,left=0.865in,right=0.865in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\let\Bbbk\relax
\usepackage{{newtxtext,newtxmath}}
\usepackage{{bm}}
\usepackage{{booktabs,array,multirow}}
\usepackage[labelfont=bf,labelsep=period,font=small]{{caption}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{needspace}}
\PassOptionsToPackage{{hyphens}}{{url}}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue!60!black]{{hyperref}}
\Urlmuskip=0mu plus 2mu\relax
\hyphenation{{iPSCs}}
\tolerance=1400
\emergencystretch=4.5em
\renewcommand{{\topfraction}}{{0.88}}
\renewcommand{{\bottomfraction}}{{0.85}}
\renewcommand{{\textfraction}}{{0.10}}
\renewcommand{{\floatpagefraction}}{{0.78}}
\setcounter{{topnumber}}{{2}}
\setcounter{{bottomnumber}}{{2}}
\setcounter{{totalnumber}}{{3}}
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000
\renewcommand{{\figurename}}{{Fig.}}
\renewcommand{{\tablename}}{{Table}}
\makeatletter
\renewcommand\section{{\@startsection {{section}}{{1}}{{\z@}}%
  {{-3.2ex \@plus -0.8ex \@minus -.2ex}}%
  {{1.8ex \@plus.2ex}}%
  {{\normalfont\Large\bfseries\raggedright}}}}
\renewcommand\subsection{{\@startsection{{subsection}}{{2}}{{\z@}}%
  {{-2.8ex\@plus -0.8ex \@minus -.2ex}}%
  {{1.2ex \@plus .2ex}}%
  {{\normalfont\large\bfseries\raggedright}}}}
\makeatother
\usepackage{{fancyhdr}}
\setlength{{\headheight}}{{13.6pt}}
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[R]{{\small Air-gapped multimodal flow matching in \textit{{NLRP7}}-mutant iPSCs}}
\fancyfoot[C]{{\small\thepage}}
\renewcommand{{\headrulewidth}}{{0pt}}

\title{{\bfseries\Large {doc_title_tex}}}
\author{{
Xiao Zhang$^{{1,\ast}}$\\[6pt]
\small\itshape $^1$ Zhejiang Chinese Medical University, Hangzhou, Zhejiang, China\\[4pt]
\small $^\ast$Corresponding author: Xiao Zhang ([corresponding author email to be inserted]).
}}
\date{{}}

\begin{{document}}
\maketitle
\thispagestyle{{empty}}
"""
    OUT_TEX_MAIN.write_text(
        preamble_main + _make_tex_breakable("\n".join(pure_tex_body)) + "\n\\end{document}\n",
        encoding="utf-8",
    )
    print(f"[DONE] Saved LaTeX Main Manuscript to {OUT_TEX_MAIN}")

    pandoc_main_tex = (
        "\\documentclass{article}\n\\usepackage{amsmath,amssymb,bm,hyperref}\n\\begin{document}\n"
        f"@@TITLE@@ {doc_title_tex}\n\n"
        "@@AUTHOR_BLOCK@@\n\n"
        + "\n".join(pandoc_tex_body)
        + "\n\\end{document}\n"
    )
    pandoc_prod_tex = (
        "\\documentclass{article}\n\\usepackage{amsmath,amssymb,bm,hyperref}\n\\begin{document}\n"
        f"@@TITLE@@ {doc_title_tex}\n\n"
        "@@AUTHOR_BLOCK@@\n\n"
        + "\n".join(pandoc_prod_body)
        + "\n\\end{document}\n"
    )

    # =========================================================================
    # Build Supplementary Information (Nature Communications: Supplementary Figs. 1–4, Supplementary Tables 1–8)
    # =========================================================================
    si_tables = build_si_tables_latex()
    si_notes_tex = r"""\section*{Supplementary Note 1: Unified 128D corpus quarantine, 3,938,284 active diagonal symmetric positive-definite (SPD) parameter architecture, and multi-cohort benchmarks}

To prevent post-hoc metric selection or cross-modality leakage across heterogeneous public Cell Painting and transcriptomic atlases, all modeling and translational stages of MorphoFlow-Pre were governed by 17 pre-specified quantitative gates in \texttt{go\_nogo\_gates.yaml} (Gates 0.1--4.3, summarized in 13 display rows in Supplementary Table 1 with Gate 0.4 separated alongside post-hoc endogenous replication audit 4.4$^{\ast}$; automated in-package scripts verify Gates 0.1--0.2 and synced Phase 1--4 artifacts, whereas standalone \texttt{phase0\_gates\_02\_03\_report.json} for Gate 0.3 is recorded as a historical pass only; bracketed citation numbers @@SI_REF_RANGE@@ follow independent sequential Supplementary References numbering at the end of this document). Automated runtime and static assertions (\texttt{tests/test\_anti\_leakage\_audit.py}) verify four hard invariants across every frozen split, parquet, and persisted checkpoint. First, achirally standardized (\texttt{isomericSmiles=False}) InChIKey-14 compounds (118,070 unique entities: 82,647 train / 17,711 validation / 17,712 test) are partitioned with zero cross-split overlap using cyclic Bemis--Murcko frameworks [20] paired with 2,048-bit Morgan-fingerprint clustering at Tanimoto $\ge 0.50$ (exact Taylor--Butina for $n \le 2{,}000$ and sequential RDKit \texttt{LeaderPicker} sphere-exclusion for $n > 2{,}000$) on acyclic molecules and monocyclic mega-scaffolds exceeding 3\% of the library, while all 19,299 HGNC protein-coding genes are partitioned across 6,968 whole-group paralog and protein-complex clusters (13,509 train / 2,895 validation / 2,895 test). Second, the 1,173-line DepMap 24Q4 Chronos dependency matrix [21] excludes all four benchmark cancer lineages---U2OS (\texttt{ACH-000364}), A549 (\texttt{ACH-000681} and engineered CRAF-knockdown derivative A549CRAFKD, \texttt{ACH-003012}), ES2 (\texttt{ACH-000906}), and HCC44 (\texttt{ACH-000667})---and preventive exclusion of non-benchmark HeLa (\texttt{ACH-001086}; $0/6$ quarantined DepMap model IDs retained), while separately confirming absence of primary HUVEC. Third, unobserved lysosomal channels (dimensions 124--127 = NaN with zero gradient mask) remain 100\% unpopulated across all 7 public Cell Painting cohorts (161,407 profiles across 5 lineages) and all 4 Phase-4 screening outputs (48,405 rows). Fourth, L1000 transcriptomics [43] is physically disconnected ($\mathrm{airgap\_mode\_id} = 0$, $w_{c,3} \equiv 0$) across all 13 persisted checkpoints.

All seven public cohorts project onto a unified, block-orthogonal 128-dimensional morphology space fitted once on modality-balanced U2OS training profiles (1/3 each CRISPR, ORF, and compound; $n = 5{,}616$, $8{,}414$, and $10{,}000$). The 128 dimensions partition into eight channel-orthogonal blocks: nuclear (\texttt{Nuc} $[0{:}31]$, 32 dims), mitochondrial (\texttt{Mito} $[32{:}63]$, 32 dims), endoplasmic reticulum (\texttt{ER} $[64{:}79]$, 16 dims), RNA (\texttt{RNA} $[80{:}95]$, 16 dims), actin/Golgi/plasma membrane (\texttt{AGP} $[96{:}111]$, 16 dims), cell shape (\texttt{CellShape} $[112{:}119]$, 8 dims), cell health (\texttt{CellHealth} $[120{:}123]$, 4 dims), and reserved lysosomal (\texttt{Lyso} $[124{:}127]$, 4 dims, masked NaN across all public cohorts), where \texttt{Aux} $[64{:}119]$ combines the 56 non-nuclear, non-mitochondrial morphology channels (and \texttt{Aux+Hlth} $[64{:}123]$ spans the 60 dimensions grouped in Supplementary Fig.\ 4c). Single-cell core benchmarks evaluate the 10-dimensional core subspace at indices $[0, 1, 2, 3, 4, 5, 32, 37, 38, 39]$ (nuclear area $[0]$, eccentricity $[1]$, solidity $[2]$, top three nuclear residual PCs $[3{:}5]$, cytoplasmic/perinuclear mitochondrial intensity $[32]$ aligned to endogenous 12-px Voronoi rings, and top three mitochondrial residual PCs $[37{:}39]$), while endogenous patient iPSC measurements map onto the four shared physical anchors $[0, 1, 2, 32]$. Well-level predictive accuracy across all cohorts is evaluated by element-wise masked variance-explained skill relative to zero-shift prediction:

@@SI_EQ_S1@@

$$\mathrm{MSE\text{-}skill} = 1 - \frac{\sum_{i,j} m_{ij}(\hat{y}_{ij} - y_{ij})^2}{\sum_{i,j} m_{ij} y_{ij}^2},$$

where $m_{ij} \in \{0, 1\}$ is the cohort observability mask and values above zero outperform predicting no perturbation shift.

Architecturally, MorphoFlow-Pre unifies well-level and single-cell transport within 3,938,284 active trainable diagonal-SPD parameters (Fig.\ 1, Supplementary Figs.\ 2--3, Supplementary Note 3): DoseModeEncoder (7,140 parameters; nanomolar zero-anchored Fourier + 8-Hill gates), CompartmentGatedRouter (723,507 parameters; $3 \times 3$ GELU expert MLPs with FP32 SiLU routing achieving Mito vs.\ DNA omnibus 10,000-permutation $P = 0.0002$ while differing by at most 0.0027 in MSE-skill from matched single-seed MF-Flat [two-sided paired bootstrap $P = 0.19\text{--}0.95$]), active SetContextCalibrator [26] (380,128 parameters: 16,512 diagonal \texttt{alpha\_head} parameters plus 363,616 Set Transformer ISAB[16, 4h] + PMA[4, 4h] encoder parameters active during single-cell conditioning, paired in well-level training with an 896-parameter four-lineage embedding table), and Module-1 CompartmentDiT [27] plus readout heads (2,827,509 parameters: token/env/cond projections 104,112, four 6-head blocks \texttt{B1}--\texttt{B4} 2,271,488, three zero-initialized FinalAdaLNLayer heads 247,040, \texttt{priv\_head} 138,560, and \texttt{viability\_head} 66,309). Linear CKA [33] confirms $0.70\text{--}0.88$ dual-granularity warm-start retention across transformer layers and the viability head ($0.97$ at the modality router; Fig.\ 5d) and progressive $11 \times 11$ layerwise alignment onto primary HUVEC OpenPhenom [8, 9] ($0.294 \to 0.554$ [$+88\%$] on $n = 110$ unseen test knockouts and $0.135 \to 0.457$ [$3.4\times$] across $n = 733$ matched knockouts; Fig.\ 6b, Supplementary Fig.\ 2a). Supplementary Tables 1--3 detail all falsification gates, extended single-cell distributional metrics, and multi-cohort benchmarks.

\section*{Supplementary Note 2: Dual-granularity semi-relaxed UOT-CFM formulation, implementation details, single-cell metrics, and cross-granularity concordance}

Both public single-cell plates [2, 6] and endogenous patient iPSC assays apply control-anchored Soft-MAD scaling: raw or pre-linearized features $x$ are centered by the plate control median $\mathrm{med}_{\mathrm{ctrl}}$ and divided by the floored control MAD scale $s_{\mathrm{ctrl}}$, yielding $z_{\mathrm{raw}} = (x - \mathrm{med}_{\mathrm{ctrl}}) / s_{\mathrm{ctrl}}$, followed by smooth $C^1$ rational tail saturation beyond $c = 5.0$ SD with asymptotic bound $|z| \le 8.5$ SD ($w = 3.5$). Pre-quality-control 10D local microenvironment vectors $\mathbf{c}_{\mathrm{env}}$ are computed over all non-debris nuclei (area $\ge 20$ px): (1) log FOV density, (2) log $\mathrm{kNN}_1$ distance, (3) log $\mathrm{kNN}_5$ distance, (4) log $\mathrm{kNN}_{10}$ distance, (5) log $50\ \mu$m local density, (6) log $150\ \mu$m local density, (7) log Voronoi area, (8) nuclear packing fraction, (9) colony-edge anisotropy, and (10) nearest-neighbor distance coefficient of variation. Conditional patient-iPSC density matching (Supplementary Note 4) excludes (8) nuclear packing fraction (outcome-bearing collider) and (1) coarse FOV density (tested separately in 9D sensitivity).

Well-level models train in BF16 on an NVIDIA RTX PRO 6000 GPU via AdamW ($\mathrm{wd} = 10^{-2}$, grad clip $2.0$, batch size $512$ [$256$ Cell Health/LINCS], learning rate $10^{-3}$ [$5 \times 10^{-4}$ LINCS] cosine-decayed to $5\%$ of initial learning rate [$5 \times 10^{-5}$ U2OS/Cell Health, $2.5 \times 10^{-5}$ LINCS] over $28/22/25$ epochs, early-stopping patience $5$, capping U2OS compounds at $45{,}000$ rows [$59{,}030$ total] with $30\%$ stochastic compound target/DepMap slot dropout) under differentiable $K = 4$ midpoint ODE rollout from $\mathbf{x}_0 = \mathbf{0}$, masked Huber+MSE ($0.5$ each, $\delta = 1.5$), path-curvature ($0.01/[(K - 1)\Delta t]$ per step, $\Delta t = 1/K$), detached $t = 0.5$ adapter/private shrinkage ($0.01$ each), and survival Huber ($0.35$) losses. Single-cell models train for $25$ epochs (learning rate $2 \times 10^{-4}$ warm-start, $4 \times 10^{-4}$ scratch, accumulating $8$ conditions per step; control context pool $64/128/256$ cells) under the minibatch semi-relaxed unbalanced OT conditional flow-matching (UOT-CFM) objective [30, 57--59] on FOV-weighted clouds ($N_0 \le 160$, $N_1 \le 128$; Figs.\ 2--3, Supplementary Fig.\ 1):

@@SI_EQ_S2@@

$$\mathcal{L}_{\mathrm{UOT\text{-}CFM}}(\theta) = \mathbb{E}_{t,\,(\mathbf{x}_0, \mathbf{x}_1) \sim \pi_{\varepsilon, \tau},\,\boldsymbol{\xi}}\!\left[\frac{1}{\|\mathbf{m}_s\|_1}\left\|\left(\mathbf{v}_\theta(\mathbf{x}_t, \mathbf{m}_s, t \mid \mathbf{h}_c, d, \mathbf{c}_{\mathrm{env}}, \mathbf{u}_s) - (\mathbf{x}_1 - \mathbf{x}_0)\right) \odot \mathbf{m}_s\right\|_2^2\right],$$

where observed-dimension scaling $\frac{1}{\|\mathbf{m}_s\|_1}$ normalizes subspace dropout, $\mathbf{x}_t = \big((1 - t)\mathbf{x}_0 + t\mathbf{x}_1 + \sigma_{\min}\boldsymbol{\xi}\big)\odot\mathbf{m}_s$ applies Gaussian bridge smoothing ($\sigma_{\min} = 0.02$), and $\pi_{\varepsilon,\tau}$ runs 40-iteration log-domain Sinkhorn scaling [30] ($\mathbf{f} \leftarrow \rho_{\mathrm{src}}\varepsilon[\log \mathbf{a} - \mathrm{logsumexp}((\mathbf{g} - C)/\varepsilon)]$, $\mathbf{g} \leftarrow \varepsilon[\log \mathbf{b} - \mathrm{logsumexp}((\mathbf{f} - C)/\varepsilon)]$, with kernel $\log\pi_{ij} = (-C_{ij} + f_i + g_j)/\varepsilon$ omitting explicit $\log a_i + \log b_j$ offsets so non-uniform FOV weights $a_i$ undergo $a_i^{\rho_{\mathrm{src}}}$ tempering, followed by exact column-normalized source sampling $p(i \mid j) = \pi_{ij}/\sum_k \pi_{kj}$ per target cell $j$, which neutralizes target-marginal reweighting on $b_j$) over joint morphology--microenvironment cost $C_{ij} = \frac{1}{\|\mathbf{m}_s\|_1}\|(\mathbf{x}_{0,i}-\mathbf{x}_{1,j})\odot\mathbf{m}_s\|_2^2 + \frac{0.25}{10}\|\tilde{\mathbf{c}}_{\mathrm{env},0,i}-\tilde{\mathbf{c}}_{\mathrm{env},1,j}\|_2^2$ (where $\tilde{\mathbf{c}}_{\mathrm{env}}$ is pooled-minibatch standardized inside $C_{ij}$ and control-plate standardized in $\mathbf{v}_\theta$) with $\varepsilon = \max(0.05\,\mathrm{med}(C), 10^{-2})$, $\rho_{\mathrm{tgt}} = 1$, and teacher-forced survival relaxation $\tau_{\mathrm{eff}} = \frac{0.15\,\mathrm{med}(C)}{\max(1-s, 10^{-3})}$, $\rho_{\mathrm{src}} = \frac{\tau_{\mathrm{eff}}}{\tau_{\mathrm{eff}}+\varepsilon}$ for $s \in [0.05, 0.98)$ ($\rho_{\mathrm{src}} = 1$ for $s \ge 0.98$). Single-cell training jointly adds survival loss ($+0.20\,\mathcal{L}_{\mathrm{surv}}$) and shared--private disentanglement regularization ($+0.05\,\mathcal{L}_{\mathrm{dis}}$):

@@SI_EQ_S3@@

$$\mathcal{L}_{\mathrm{dis}} = 10^{-3}\,\mathrm{mean}\!\left((\boldsymbol{\alpha}_{\mathrm{cal}} - \mathbf{1})^2\right) + 10^{-2}\,\mathrm{mean}\!\left(\mathbf{r}_{\mathrm{priv}}^2\right) + 10^{-3}\,\mathrm{ReLU}\!\left(0.35 - \frac{1}{3}\sum_{c} H(\mathbf{w}_c)\right),$$

which shrinks diagonal lineage gains toward identity, penalizes private residuals, and maintains a $0.35$-nat mean Shannon entropy floor across the three compartment routing gates. Simultaneously, the decoupled survival branch models well-level survival ratio $\hat{s}_p \in (0, 1]$ via a zero-anchored hazard gate ($\psi_\theta(\mathbf{h},\mathbf{u}_s) = \mathrm{softplus}(\mathrm{MLP}_0([\mathbf{h}_{\mathrm{comp}},\mathbf{u}_s]) - 2.0)$):

@@SI_EQ_S4@@

$$\hat{s}_p(d, \mathbf{h}, \mathbf{u}_s) = \exp\!\left(-g_{\mathrm{viab}}(d)\,\psi_\theta(\mathbf{h}, \mathbf{u}_s)\right), \quad g_{\mathrm{viab}}(0) = 0.$$

In single-cell evaluation (Supplementary Table 2, Fig.\ 2), distributional fidelity is quantified across nine metrics: unbiased squared U-statistic Energy Distance ($\mathrm{ED} = 2\mathbb{E}\|X - Y\| - \mathbb{E}\|X - X^\prime\| - \mathbb{E}\|Y - Y^\prime\|$) [28], Sliced-$W_2$, Multi-RBF MMD, Mean 1D-$W_1$, Q10/Q90 Tail MAE, NucBin, EnvBin ($n = 34$), sharp-$\varepsilon$ Sinkhorn divergence [29], and Gaussian Bures covariance distance. An additive three-seed $2 \times 2$ + OT factorial ablation (\texttt{tier1\_single\_cell\_factorial\_ablation\_20261228.json}, seeds 42/142/242) confirmed that well-level pretraining drives the majority of gains at matched 1-seed (WarmStart vs.\ Scratch All ED $0.733 \pm 0.038$ vs.\ $0.817 \pm 0.034$, MSE $0.462 \pm 0.021$ vs.\ $0.540 \pm 0.025$, severe AUROC $0.959 \pm 0.013$ vs.\ $0.886 \pm 0.022$) and matched 3-Ens scales (MSE $0.435$ vs.\ $0.517$, $P = 0.030$), while balanced Sinkhorn OT ($\rho = 1.0$) with identical survival-head supervision matched semi-relaxed UOT on test ED ($0.686$ vs.\ $0.690$, $P = 0.58$; UOT lowering 1-seed SD $0.038$ vs.\ $0.056$). MorphoFlow\_WarmStart averages ODE trajectories per control cell across $M = 3$ ensemble members on public plates, whereas pooling all $M = 3$ member clouds ($3N_q$ cells) as an epistemic posterior mixture in patient-iPSC transport (Fig.\ 8c) obeys the law of total covariance:

@@SI_EQ_S5@@

$$\boldsymbol{\Sigma}_{\mathrm{mix}} = \frac{1}{M}\sum_{m=1}^M \boldsymbol{\Sigma}_m + \frac{1}{M}\sum_{m=1}^M (\boldsymbol{\mu}_m - \bar{\boldsymbol{\mu}})(\boldsymbol{\mu}_m - \bar{\boldsymbol{\mu}})^\top.$$

Auditing single-cell versus well-level concordance on matched patient iPSC clouds (Plate 34, 760 matched pairs; Plate 3, a 1,536-pair subset of 10,982 caliper-matched pairs; Source Data sheet \texttt{Fig8\_Gate41\_Tier1\_CCCP}) revealed three important boundaries. First, a rigid constant shift equal to the single-cell model's own mean predicted displacement still achieved a larger 4D ED reduction on Plate 34 than nonlinear single-cell ODE transport on several top leads (e.g., seocalcitol rigid constant shift $+48.7\%$ vs.\ per-member mean ODE $+45.0\%$ and pooled-mixture ODE $+27.8\%$), reflecting limited three-plate single-cell training diversity. Second, whereas well-level primary-structure predictions scored held-out CCCP negative across all five concentrations ($-0.054$ at $1\ \mu$M, driven at $0.1\text{--}1\ \mu$M by nuclear-geometry penalties despite slight positive predicted $\Delta\mathrm{PeriMito}$ of $+0.054/+0.023$ SD before mitochondrial decline at $\ge 5\ \mu$M), three-plate single-cell flows exhibited positive perinuclear condensation sign inversion on 48-h mitochondrial toxins (CCCP $+35.5\% \pm 21.6\%$, niclosamide $+35.9\% \pm 14.3\%$, antimycin-A $+40.7\% \pm 9.6\%$), potentially reflecting perinuclear mitochondrial clustering in cancer-line training plates. Third, single-cell flows produced severe positive PeriMito overshoot on lisofylline ($-378.6\%$) and deferiprone ($-483.4\%$). Large-library well-level pretraining therefore governs pharmacological sign, whereas single-cell flow serves as a secondary distributional, spatial, and toxicity filter.

\section*{Supplementary Note 3: Empirical-Bayes diagonal SPD calibration (3,938,284 active parameters) and studentized RMS split conformal uncertainty}

Across all persisted MorphoFlow-Pre checkpoints, the active diagonal-SPD operator comprises exactly 3,938,284 trainable parameters: DoseModeEncoder (7,140), CompartmentGatedRouter (723,507), active SetContextCalibrator (380,128), and Module-1 CompartmentDiT plus readout heads (2,827,509), alongside an inactive zero-initialized low-rank buffer (\texttt{u\_head}, 132,096 parameters; 4,070,380 total checkpoint parameters) that remains identically zero throughout first-order AdamW optimization. Single-cell Mahalanobis precision $(\boldsymbol{\Sigma} + 10^{-1}\mathbf{I})^{-1}$ is fitted on U2OS and A549 control embeddings $\mathbf{u}_s \in \mathbb{R}^{128}$ ($r_{90} = 1.44$, $\sigma_r = \max(\mathrm{IQR}(d)/1.349,\,\mathrm{std}(d),\,1.0)$), setting $\tau(\mathbf{u}_s) = \exp(-\tfrac{1}{2}[\max(0, d_{\mathrm{Mahal}}(\mathbf{u}_s) - r_{90})/\sigma_r]^2)$. In multi-lineage well-level training, only the four cancer lineages (U2OS, A549, ES2, HCC44) learn active diagonal SPD gains $\boldsymbol{\alpha}_{\mathrm{cal}} \in [0.25, 3.62]$, whereas primary HUVEC (\texttt{line\_idx = 4}, never trained) is evaluated strictly in zero-shot mode ($\tau \equiv 0$, $\boldsymbol{\alpha}_{\mathrm{eff}} \equiv \mathbf{1}$) and far-OOD endogenous iPSCs ($d_{\mathrm{Mahal}} = 21.27\text{--}25.92$ across 18-subsample medians in Supplementary Fig.\ 4a; Plate 34 matched-cloud mean $21.39$ in Fig.\ 8c) automatically contract to $\tau = 0.0000$ (Supplementary Fig.\ 4a--c).

For a held-out calibration split $\mathcal{D}_{\mathrm{cal}}$ of size $n$ disjoint from test entities, observed-dimension root-mean-square (RMS) locally studentized nonconformity scores [34, 35] normalize per-perturbation masked RMS prediction error $e_i \ge 0$ by the masked RMS spread $u_i > 0$ computed after flooring each per-dimension ensemble standard deviation at 0.01:

@@SI_EQ_S6@@

$$r_i = \frac{e_i}{u_i} = \frac{\sqrt{\|(\mathbf{y}_i - \hat{\mathbf{y}}_i) \odot \mathbf{m}_s\|_2^2 / \|\mathbf{m}_s\|_1}}{\sqrt{\|\max(\hat{\boldsymbol{\sigma}}(\mathbf{z}_i),\, 0.01) \odot \mathbf{m}_s\|_2^2 / \|\mathbf{m}_s\|_1}}, \quad \hat{q}_{1-\alpha} = \mathrm{Quantile}\!\left(\{r_i\}_{i=1}^n,\; \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}\right)$$

(returning $+\infty$ if $\lceil(n+1)(1-\alpha)\rceil > n$). One-sided RMS error intervals $[0,\, \hat{q}_{1-\alpha} u_i]$ are evaluated via the proper Winkler interval score [36] at nominal $\alpha = 0.10$:

@@SI_EQ_S7@@

$$W_\alpha(0,\, \hat{q}_{1-\alpha} u_i;\, e_i) = \hat{q}_{1-\alpha} u_i + \frac{2}{\alpha}\max\!\left(e_i - \hat{q}_{1-\alpha} u_i,\, 0\right),$$

averaged across finite test perturbations. In-domain Mondrian calibration on a test-disjoint seeded (\texttt{seed=42}) half-split of U2OS validation entities achieves 88.8\% coverage ($W = 1.559$, ID error--uncertainty $\rho = 0.466$). An additive split-disjoint sensitivity audit (\texttt{track5\_conformal\_strict\_sensitivity\_20261228.json}, exact 0.0 parity vs.\ the frozen snapshot) confirmed zero early-stopping optimism under strict MD5-odd half-split calibration ($n = 613$ CRISPR + $6{,}000$ compounds, zero overlap with MD5-even early stopping): empirical coverage rose slightly to 89.15\% (width 1.089, $W = 1.557$, $\rho = 0.466$; 89.22\% uncapped at $n = 8{,}941$ compounds). Under pooled LOCO testing ($1{,}020$ LINCS A549 compound--dose conditions plus $110$ RxRx3 HUVEC CRISPR rows), naive U2OS quantiles yield 61.4\% pooled coverage (57.4\% A549, 99.1\% HUVEC), covariate-shift reweighting [37] yields 49.0\% (pairing 0.01-floored adapted source scores against unfloored zero-shot test spread), and cross-modality leave-target-lineage-out calibration collapses to 16.9\% pooled (shortfall $+155.7\%$ vs.\ naive; 8.0\% A549 vs.\ 99.1\% HUVEC). Recalibrating per cohort using $n = 108$ A549 validation drugs and the $n = 624$ non-test HUVEC union yields 903/1,020 (88.5\%) A549 and 95/110 (86.4\%) HUVEC coverage (998/1,130 = 88.3\% pooled, $W = 5.433$, shortfall $-94.1\%$; LOCO $\rho = 0.168$, $P = 1.26 \times 10^{-8}$; Supplementary Fig.\ 4d). Restricting HUVEC recalibration strictly to the $n = 113$ unseen validation genes (zero overlap with the 511 global-train genes or 110 test genes) lowers HUVEC coverage to 83/110 (75.5\%, width 0.891, $W = 2.472$; HUVEC $\rho = 0.340$, $P = 2.76 \times 10^{-4}$, 25\% abstention drop 33.6\%) while preserving 986/1,130 (87.3\%) pooled coverage ($W = 5.481$, shortfall $-90.4\%$) and dropping cross-modality zero-shot coverage further to 13.5\% pooled (4.3\% A549, $W = 22.566$).

\section*{Supplementary Note 4: Repurposing Hub screening caveats, Q1 dual-modal intersection, target expression, and 10-plate conditional patient iPSC physiology}

Supplementary Tables 4--8 complement Figs.\ 7 and 8 across translational screening, pharmacological curation, and endogenous patient-and-control iPSC audits. Across 159,648 compound--dose pairs ($6{,}652$ Broad Drug Repurposing Hub [31] compounds---2,452 launched, 1,939 clinical-trial, and 2,261 preclinical/tool---$\times$ 24 doses $0.01\text{--}30\ \mu$M; physiological cap $7.454\ \mu$M), excluding 928 strict CADs [14] and 174 compounds failing Gate 4.2 viability or nuclear-geometry bounds retained 5,550 filter-passing compounds. Rankings before manual curation exhibited three caveats. First, 42/50 (84.0\%) of Top-50 filter-passing compounds (Supplementary Table 4; 18/50 $\le 0.05\ \mu$M [1 at $0.01\ \mu$M] and 24/50 $\ge 3.7\ \mu$M [19 at $7.454\ \mu$M]), 22/25 (88.0\%) of Hub Launched/Withdrawn entries (Supplementary Table 5; 11/25 at exact endpoints), and 23/34 (67.6\%) of Q1 dual-modal candidates (Supplementary Table 6; 5/34 at exact endpoints; 34 observed vs.\ 40.1 expected under independence, Fisher $P = 0.24$) had predicted optima at extreme concentration bounds ($\le 0.05\ \mu$M or $\ge 3.7\ \mu$M), reflecting single-dose JUMP-CP Hill extrapolation rather than true potency (e.g., deferiprone at $0.02\ \mu$M vs.\ $500\text{--}1{,}000\ \mu$M \textit{in vitro} [42]). Second, 48-h survival $\ge 0.80$ admitted slow-acting antineoplastics, veterinary thiostrepton, withdrawn ingenol mebutate, and tumor promoter TPA/PMA. Third, shared target priors induced shortcuts on \textit{ATP1A1} (9/9 negative StructOnly Top-50 entries) and inactive vitamin D metabolites (calcifediol, secalciferol) clustering with active VDR agonists (paricalcitol, seocalcitol [44]). Direct GSE309480 [17] expression checks confirmed R693Q transcription of \textit{PDE5A} (WT 1,041.0 / R693Q 921.7 FPKM), \textit{CTSC} (6,313.0 / 6,672.0 FPKM), \textit{AR} (310.1 / 314.2 FPKM, though pluripotency medium lacks exogenous androgens and Hub apalutamide lacks an \textit{AR} edge), \textit{NR3C1} (81.0 / 70.6 FPKM), \textit{PDE4A/B/D} (WT 126.7/70.4/22.4 vs.\ R693Q 149.0/106.6/34.4 FPKM), \textit{DRD3} (30.7 / 22.8 FPKM), and modest \textit{VDR} (4.8 / 7.4 FPKM; \textit{RXRA} 563.9/831.2 and \textit{RXRB} 726.5/689.1 FPKM), while filtering held-out genetic modifiers to expressed, non-contraindicated CRISPR knockouts and showing that the nine ORF predictions listed in Supplementary Table 7 sit near the noise floor ($+0.006$ to $+0.016$; Top-30 ORF Source Data $+0.006$ to $+0.017$).

Endogenous 10-plate, 645,319-cell raw 16-bit re-extraction (345,590 WT and 299,729 R693Q iPSCs; Cellpose-SAM [47]) and unpenalized overlap weighting [48] ($\mathrm{OW\ SMD} \le 0.0065$ [49]; Supplementary Table 8) estimated descriptive conditional contrasts at matched observed 8D colony geometry (acknowledging post-genotype proliferation/detachment collider paths and recording 95.8\%--97.2\% mutant Kish $N_{\mathrm{eff}}$ contraction to $1{,}354.3$ and $1{,}315.8$ cells on Plates 34 and 33 with 29--35$\times$ differences in mean cell counts per FOV at imaging, alongside $1.01\times\text{--}13.31\times$ FOV-clustered versus cell-pair caliper standard-error inflation). Five empirical findings emerged across the ten microplates. First, conditional perinuclear mitochondrial depletion appeared on Plate 34 (OW $-0.704$, archived $B = 200$ $P = 0.010$, $q = 0.021$; additive $B = 1{,}000$ FOV-refit sensitivity $P = 0.0020$, $q = 0.0052$, 32/49 tests at $q < 0.05$) and balanced Plate 3 (OW $-0.226$, $B = 200$ $P = 0.010$, $B = 1{,}000$ $P = 0.0120$, $q = 0.023$; FOV-clustered caliper $P = 0.020$, $5.70\times$ SE inflation), although Plate 3 unadjusted shift was not significant ($-0.079$, $P = 0.424$) and unsubtracted raw fluorescence before $71.6\ \mu$m-diameter disk background opening was slightly positive ($+0.021$). Second, after overlap weighting, neither Plate 2 TMRM (OW $+0.058$, $P = 0.259$) nor Plate 6 JC-1 polarized red J-aggregates (OW $+0.013$, $P = 0.965$) differed significantly between the two lines, whereas the log red-to-green JC-1 ratio remained higher in R693Q ($+0.268$, $P = 0.010$) alongside lower cytoplasmic green monomer fluorescence (FOV-clustered caliper $-0.133$, $P = 0.146$, $4.80\times$ SE inflation; OW $-0.118$, $P = 0.249$) and persisted within Plate 5 ($+0.248$, $P = 0.010$) even after acute CCCP reduced $\Delta\Psi_m$ across Plate 5 versus Plate 6 ($-0.989$ WT, $-0.857$ R693Q; no same-plate vehicle). Third, lysosomes diverged $19\times$ between Plate 34 (OW $+1.339$, $P = 0.010$) and balanced Plate 4 (OW $+0.071$, $P = 0.080$; FOV-clustered caliper $P = 0.090$, $3.23\times$ SE inflation), while opposite matched nuclear-area signs between Plate 34 ($+0.226$ SD) and Plate 3 ($-0.238$ SD) produced $0/20$ top-hit drug overlap across matched plates. Fourth, $2 + 2$ multi-well Plate 21 Calcein-AM showed lower esterase fluorescence in both mutant wells ($-0.232, -0.853$ SD) than both WT wells ($+0.172, -0.141$ SD; FOV-pooled OW $-0.460$, $P = 0.010$; exact 4-well permutation $P_{\min} = 0.333$), paired with higher fixed cleaved caspase-3 on Plate 35 ($+0.805$). Fifth, Plate 22 MitoSOX exhibited a $\sim$1.15 SD column-04 versus column-05 offset creating a Simpson's-paradox pooled OW shift ($-0.395$), disqualifying Plate 22. All ten plates derive from a single non-isogenic PBMC-derived 46,XX donor pair (patient line FAHZJUi001-A [18] and non-isogenic WT control [17], whose PC1 across the 2,000 most variable expressed autosomal genes explained 56.3\% of variance and separated the two lines, alongside 6.4-fold \textit{XIST} divergence and 1 well/genotype on 8/10 plates), requiring CRISPR-corrected isogenic multi-well validation.

@@SI_TABLE_1@@

@@SI_TABLE_2@@

@@SI_TABLE_3@@

@@SI_CLEARPAGE@@

\section*{Supplementary Figures}

@@SUPP_FIG_BLOCK_1@@

@@SUPP_FIG_BLOCK_2@@

@@SUPP_FIG_BLOCK_3@@

@@SUPP_FIG_BLOCK_4@@

@@SI_CLEARPAGE@@

@@SI_TABLE_4@@

@@SI_TABLE_5@@

@@SI_TABLE_6@@

@@SI_TABLE_7@@

@@SI_TABLE_8@@
"""

    # Independent sequential SI reference pruning & renumbering (ONLY references cited in SI body, numbered 1..K)
    refs_by_main_num = {int(rnum): rtex for rnum, rtex in refs_tex}
    si_old_to_new: Dict[int, int] = {}
    si_ordered_old: List[int] = []

    def _format_ref_group(nums: List[int]) -> str:
        uniq = sorted(set(nums))
        parts: List[str] = []
        idx_u = 0
        while idx_u < len(uniq):
            j_u = idx_u
            while j_u + 1 < len(uniq) and uniq[j_u + 1] == uniq[j_u] + 1:
                j_u += 1
            if j_u - idx_u >= 2:
                parts.append(f"{uniq[idx_u]}--{uniq[j_u]}")
            elif j_u - idx_u == 1:
                parts.append(f"{uniq[idx_u]}, {uniq[j_u]}")
            else:
                parts.append(f"{uniq[idx_u]}")
            idx_u = j_u + 1
        return "[" + ", ".join(parts) + "]"

    def _remap_si_citations(text: str) -> str:
        """Remap main-manuscript bracketed citations outside math/texttt to independent sequential SI 1..K."""
        stash: List[str] = []

        def _hold(m: re.Match) -> str:
            stash.append(m.group(0))
            return f"ZZZSIPROT{len(stash) - 1}ZZZ"

        prot_pat = re.compile(
            r"\\begin\{equation\}.*?\\end\{equation\}"
            r"|\$\$[\s\S]*?\$\$"
            r"|\$[^$]+\$"
            r"|\\texttt\{[^}]*\}",
            flags=re.DOTALL,
        )
        s = prot_pat.sub(_hold, text)

        def _rep(m: re.Match) -> str:
            tok = m.group(1)
            old_nums: List[int] = []
            for piece in tok.split(","):
                piece = piece.strip()
                if "--" in piece:
                    a, b = map(int, piece.split("--"))
                    old_nums.extend(range(a, b + 1))
                else:
                    old_nums.append(int(piece))
            if not old_nums or any(n < 1 or n > len(refs_by_main_num) for n in old_nums):
                return m.group(0)
            new_nums: List[int] = []
            for n in old_nums:
                if n not in si_old_to_new:
                    si_ordered_old.append(n)
                    si_old_to_new[n] = len(si_ordered_old)
                new_nums.append(si_old_to_new[n])
            return _format_ref_group(new_nums)

        s = re.sub(r"\[(\d+(?:--\d+|,\s*\d+)*)\]", _rep, s)
        for idx_p, val in enumerate(stash):
            s = s.replace(f"ZZZSIPROT{idx_p}ZZZ", val)
        return s

    def _remap_si_table(spec: dict) -> dict:
        sp = copy.deepcopy(spec)
        sp["caption_tex"] = _remap_si_citations(sp["caption_tex"])
        sp["headers"] = [_remap_si_citations(h) for h in sp["headers"]]
        sp["rows"] = [[_remap_si_citations(c) for c in r] for r in sp["rows"]]
        if sp.get("note_tex"):
            sp["note_tex"] = _remap_si_citations(sp["note_tex"])
        return sp

    # Walk SI in exact rendered order: Notes 1-4 -> Tables 1-3 -> Supp Figs 1-4 -> Tables 4-8
    si_notes_remapped = _remap_si_citations(si_notes_tex)
    si_tables_remapped: Dict[int, dict] = {}
    for tk_i in (1, 2, 3):
        si_tables_remapped[tk_i] = _remap_si_table(si_tables[tk_i])
    si_fig_caps_remapped: Dict[int, str] = {}
    for sf_k in range(1, 5):
        si_fig_caps_remapped[sf_k] = _remap_si_citations(SUPP_FIG_CAPTIONS_TEX[sf_k])
    for tk_i in (4, 5, 6, 7, 8):
        si_tables_remapped[tk_i] = _remap_si_table(si_tables[tk_i])

    si_tables = si_tables_remapped
    n_si_refs = len(si_ordered_old)
    si_notes_remapped = si_notes_remapped.replace("@@SI_REF_RANGE@@", f"[1--{n_si_refs}]")
    print(f"[INFO] SI independent references pruned & renumbered sequentially: {n_si_refs} cited (of {len(refs_tex)} main refs)")

    pure_si_body = si_notes_remapped.replace("@@SI_CLEARPAGE@@", r"\clearpage")
    pandoc_si_body = si_notes_remapped.replace("@@SI_CLEARPAGE@@", "")
    for sf_k in range(1, 5):
        rel_sf_pdf = f"figures/extended/{SUPP_FIG_PATHS[sf_k].with_suffix('.pdf').name}"
        sf_cap_t = si_fig_caps_remapped[sf_k]
        # Lock Supplementary Fig. 1 directly beneath `\section*{Supplementary Figures}` (`[!ht]`) and give Figs 2–4 clean dedicated pages
        fig_pos = "[!ht]" if sf_k == 1 else "[!p]"
        fig_w = "0.94" if sf_k == 1 else "0.96"
        sf_tex_fig = "\n".join([
            rf"\begin{{figure}}{fig_pos}",
            r"\centering",
            rf"\includegraphics[width={fig_w}\textwidth]{{{rel_sf_pdf}}}",
            rf"\caption{{{sf_cap_t}}}",
            rf"\label{{fig:suppfig{sf_k}}}",
            r"\end{figure}",
        ])
        sf_pandoc_fig = f"@@SUPP_FIG_{sf_k}@@\n\n@@SUPP_FIGCAP_{sf_k}@@ {sf_cap_t}"
        pure_si_body = pure_si_body.replace(f"@@SUPP_FIG_BLOCK_{sf_k}@@", sf_tex_fig)
        pandoc_si_body = pandoc_si_body.replace(f"@@SUPP_FIG_BLOCK_{sf_k}@@", sf_pandoc_fig)

    for k_t, tspec in si_tables.items():
        pure_si_body = pure_si_body.replace(f"@@SI_TABLE_{k_t}@@", render_table_latex(k_t, tspec, prefix="SUPPLEMENTARY TABLE"))
    for eq_s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7"):
        pure_si_body = re.sub(
            rf"@@SI_EQ_{eq_s}@@\s*\$\$(.+?)\$\$",
            lambda m: f"\\begin{{equation}}\n{m.group(1)}\n\\end{{equation}}",
            pure_si_body,
            flags=re.DOTALL,
        )
    pure_si_body = re.sub(
        r"(\\end\{equation\}\n\n)((?:where|which|averaged|\(returning)\b)",
        r"\1\\noindent \2",
        pure_si_body,
    )

    si_refs_pure = ["\\clearpage\n\\renewcommand{\\refname}{Supplementary References}\n\\begin{thebibliography}{99}"]
    si_refs_pandoc = ["\\section*{Supplementary References}", ""]
    for new_idx, old_num in enumerate(si_ordered_old, 1):
        rtex = refs_by_main_num[old_num]
        si_refs_pure.append(rf"\bibitem{{siref{new_idx}}} {rtex}")
        si_refs_pandoc.extend([f"@@REF_{new_idx}@@ {rtex}", ""])
    si_refs_pure.append("\\end{thebibliography}")
    pure_si_body = pure_si_body + "\n\n" + "\n".join(si_refs_pure)
    pandoc_si_body = pandoc_si_body + "\n\n" + "\n".join(si_refs_pandoc)

    preamble_si = (
        preamble_main.replace(
            r"\usepackage[top=0.95in,bottom=0.95in,left=0.865in,right=0.865in]{geometry}",
            r"\usepackage[top=0.78in,bottom=0.78in,left=0.79in,right=0.79in]{geometry}",
        )
        .replace(
            r"{-3.2ex \@plus -0.8ex \@minus -.2ex}%" + "\n  " + r"{1.8ex \@plus.2ex}%",
            r"{-2.2ex \@plus -0.5ex \@minus -.2ex}%" + "\n  " + r"{1.0ex \@plus.2ex}%",
        )
        .replace(
            rf"\title{{\bfseries\Large {doc_title_tex}}}",
            rf"\title{{\bfseries\large Supplementary Information for: {doc_title_tex}}}",
        )
        .replace(
            r"\fancyhead[R]{\small Air-gapped multimodal flow matching in \textit{NLRP7}-mutant iPSCs}",
            r"\fancyhead[R]{\small Supplementary Information: Air-gapped multimodal flow matching in \textit{NLRP7}-mutant iPSCs}",
        )
        .replace(
            r"\renewcommand{\figurename}{Fig.}",
            r"\renewcommand{\figurename}{Supplementary Fig.}",
        )
        .replace(
            r"\renewcommand{\tablename}{Table}",
            "\\renewcommand{\\tablename}{Supplementary Table}\n\\renewcommand{\\thetable}{\\arabic{table}}\n\\renewcommand{\\theequation}{S\\arabic{equation}}\n\\setlength{\\floatsep}{8pt plus 2pt minus 2pt}\n\\setlength{\\abovedisplayskip}{5pt plus 2pt minus 2pt}\n\\setlength{\\belowdisplayskip}{5pt plus 2pt minus 2pt}\n\\makeatletter\\setlength{\\@fptop}{0pt}\\makeatother",
        )
    )
    pure_si_body = pure_si_body.replace(
        r"$C_{ij} = \frac{1}{\|\mathbf{m}_s\|_1}\|(\mathbf{x}_{0,i}-\mathbf{x}_{1,j})\odot\mathbf{m}_s\|_2^2 + \frac{0.25}{10}\|\tilde{\mathbf{c}}_{\mathrm{env},0,i}-\tilde{\mathbf{c}}_{\mathrm{env},1,j}\|_2^2$",
        r"$C_{ij} = \allowbreak \frac{1}{\|\mathbf{m}_s\|_1}\|(\mathbf{x}_{0,i}-\allowbreak\mathbf{x}_{1,j})\odot\allowbreak\mathbf{m}_s\|_2^2 + \allowbreak \frac{0.25}{10}\|\tilde{\mathbf{c}}_{\mathrm{env},0,i}-\allowbreak\tilde{\mathbf{c}}_{\mathrm{env},1,j}\|_2^2$",
    )
    OUT_TEX_SI.write_text(preamble_si + _make_tex_breakable(pure_si_body) + "\n\\end{document}\n", encoding="utf-8")
    print(f"[DONE] Saved LaTeX Supplementary Information to {OUT_TEX_SI}")

    pandoc_si_tex = (
        "\\documentclass{article}\n\\usepackage{amsmath,amssymb,bm,hyperref}\n\\begin{document}\n"
        f"@@SI_TITLE@@ Supplementary Information for: {doc_title_tex}\n\n"
        "@@SI_AUTHOR_BLOCK@@\n\n"
        + pandoc_si_body
        + "\n\\end{document}\n"
    )

    return {"main_tex": pandoc_main_tex, "prod_tex": pandoc_prod_tex, "si_tex": pandoc_si_tex}, si_tables


# =============================================================================
# 6. Pandoc (-f latex -t docx) Helper + Nature/EPIC XML Post-Styler
# =============================================================================

def latex_snippet_to_doc_paras(tex_snippet: str) -> Document:
    """Compile a mini LaTeX snippet via `pandoc -f latex -t docx` so inline math becomes real `<m:oMath>`."""
    full_tex = (
        "\\documentclass{article}\n\\usepackage{amsmath,amssymb,bm}\n\\begin{document}\n"
        + tex_snippet
        + "\n\\end{document}\n"
    )
    proc = subprocess.run(
        [str(PANDOC_BIN), "-f", "latex", "-t", "docx"],
        input=full_tex.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return Document(io.BytesIO(proc.stdout))


def set_run_font(
    run,
    name: str = "Times New Roman",
    size_pt: float = 10.5,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor = BLACK,
    superscript: bool | None = None,
) -> None:
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = color
    if superscript is not None:
        run.font.superscript = superscript


def set_para_spacing_xml(
    p,
    *,
    before_dxa: int = 0,
    after_dxa: int = 120,
    line_dxa: int | None = 283,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    keep_next: bool = False,
    widow: bool = True,
) -> None:
    p.alignment = align
    pPr = p._p.get_or_add_pPr()
    for tag in ("w:spacing", "w:ind", "w:keepNext", "w:widowControl"):
        old = pPr.find(qn(tag))
        if old is not None:
            pPr.remove(old)
    if keep_next:
        pPr.append(OxmlElement("w:keepNext"))
    if widow:
        pPr.append(OxmlElement("w:widowControl"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), str(before_dxa))
    sp.set(qn("w:after"), str(after_dxa))
    if line_dxa is not None:
        sp.set(qn("w:line"), str(line_dxa))
        sp.set(qn("w:lineRule"), "auto")
    pPr.append(sp)


def set_para_border(p, *, top: Tuple[int, int, str] | None = None, bottom: Tuple[int, int, str] | None = None) -> None:
    pPr = p._p.get_or_add_pPr()
    old = pPr.find(qn("w:pBdr"))
    if old is not None:
        pPr.remove(old)
    pBdr = OxmlElement("w:pBdr")
    if top is not None:
        el = OxmlElement("w:top")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(top[0]))
        el.set(qn("w:space"), str(top[1]))
        el.set(qn("w:color"), top[2])
        pBdr.append(el)
    if bottom is not None:
        el = OxmlElement("w:bottom")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(bottom[0]))
        el.set(qn("w:space"), str(bottom[1]))
        el.set(qn("w:color"), bottom[2])
        pBdr.append(el)
    pPr.append(pBdr)


def style_omath_runs(p_el, *, size_pt: float, color: RGBColor, force_bold: bool | None = None) -> None:
    """Scale every `<m:r>` inside `<m:oMath>` / `<m:oMathPara>` to match `size_pt` (prevents 10.5 pt math bloat in 7.4–9.5 pt tables/notes!)."""
    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    half_pts = str(int(round(size_pt * 2.0)))
    hex_col = f"{color[0]:02X}{color[1]:02X}{color[2]:02X}"
    for mr in p_el.iter(f"{{{m_ns}}}r"):
        rPr = mr.find(qn("w:rPr"))
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            mr_p = mr.find(f"{{{m_ns}}}rPr")
            if mr_p is not None:
                mr_p.addnext(rPr)
            else:
                mr.insert(0, rPr)
        for old_tag in ("w:rFonts", "w:sz", "w:szCs", "w:color"):
            old_el = rPr.find(qn(old_tag))
            if old_el is not None:
                rPr.remove(old_el)
        if force_bold:
            if rPr.find(qn("w:b")) is None:
                rPr.append(OxmlElement("w:b"))
        rf = OxmlElement("w:rFonts")
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(attr), "Cambria Math")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), half_pts)
        sz_cs = OxmlElement("w:szCs")
        sz_cs.set(qn("w:val"), half_pts)
        col_el = OxmlElement("w:color")
        col_el.set(qn("w:val"), hex_col)
        rPr.insert(0, rf)
        rPr.append(sz)
        rPr.append(sz_cs)
        rPr.append(col_el)


def style_all_runs_in_para(p, *, size_pt: float = 10.5, color: RGBColor = BLACK, force_bold: bool | None = None) -> None:
    for r in p.runs:
        b = force_bold if force_bold is not None else r.bold
        set_run_font(r, "Times New Roman", size_pt, bold=b, italic=r.italic, color=color, superscript=r.font.superscript)
    for hl in p._p.findall(qn("w:hyperlink")):
        for r_el in hl.findall(qn("w:r")):
            r = docx.text.run.Run(r_el, p)
            set_run_font(r, "Times New Roman", size_pt, bold=False, italic=False, color=color)
            rPr = r_el.find(qn("w:rPr"))
            if rPr is not None:
                u = rPr.find(qn("w:u"))
                if u is not None:
                    rPr.remove(u)
    style_omath_runs(p._p, size_pt=size_pt, color=color, force_bold=force_bold)


def insert_para_before(ref_p) -> docx.text.paragraph.Paragraph:
    new_p_el = OxmlElement("w:p")
    ref_p._p.addprevious(new_p_el)
    return docx.text.paragraph.Paragraph(new_p_el, ref_p._parent)


def remove_paragraph(p) -> None:
    parent = p._element.getparent()
    if parent is not None:
        parent.remove(p._element)


def insert_epic_author_block(ref_p, *, is_si: bool = False) -> None:
    """Insert clean Author + Affiliation block (Xiao Zhang, Zhejiang Chinese Medical University)."""
    p_au = insert_para_before(ref_p)
    set_para_spacing_xml(p_au, before_dxa=0, after_dxa=100, line_dxa=276, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True, widow=False)
    authors_spec = [
        ("Xiao Zhang", "1,*"),
    ]
    for txt, sup in authors_spec:
        r = p_au.add_run(txt)
        set_run_font(r, "Times New Roman", 11.0, bold=False, color=BLACK)
        if sup:
            rs = p_au.add_run(sup)
            set_run_font(rs, "Times New Roman", 10.0, bold=False, color=BLACK, superscript=True)

    affs = [
        ("1", " Zhejiang Chinese Medical University, Hangzhou, Zhejiang, China"),
    ]
    for num, aff_txt in affs:
        p_af = insert_para_before(ref_p)
        set_para_spacing_xml(p_af, before_dxa=0, after_dxa=30, line_dxa=269, align=WD_ALIGN_PARAGRAPH.LEFT, widow=False)
        rn = p_af.add_run(num)
        set_run_font(rn, "Times New Roman", 9.0, italic=True, color=DARK_GRAY, superscript=True)
        rt = p_af.add_run(aff_txt)
        set_run_font(rt, "Times New Roman", 9.5, italic=True, color=DARK_GRAY)

    p_cor = insert_para_before(ref_p)
    set_para_spacing_xml(p_cor, before_dxa=40, after_dxa=200, line_dxa=None, align=WD_ALIGN_PARAGRAPH.LEFT, widow=False)
    if is_si:
        set_para_border(p_cor, bottom=(6, 8, "333333"))
    r_ast = p_cor.add_run("*")
    set_run_font(r_ast, "Times New Roman", 9.0, color=DARK_GRAY, superscript=True)
    r_cl = p_cor.add_run(" Corresponding author: ")
    set_run_font(r_cl, "Times New Roman", 9.5, color=DARK_GRAY)
    r_em = p_cor.add_run("Xiao Zhang ([corresponding author email to be inserted]).")
    set_run_font(r_em, "Times New Roman", 9.5, color=LINK_BLUE)


def copy_pandoc_para_contents(src_p, dst_p, *, size_pt: float, color: RGBColor, default_bold: bool = False) -> None:
    """Copy all runs & native `<m:oMath>` children from a Pandoc-compiled paragraph into `dst_p`, scaling both text and math."""
    for child in list(src_p._p):
        if child.tag != qn("w:pPr"):
            dst_p._p.append(copy.deepcopy(child))
    for r in dst_p.runs:
        b = True if default_bold else r.bold
        set_run_font(r, "Times New Roman", size_pt, bold=b, italic=r.italic, color=color, superscript=r.font.superscript)
    style_omath_runs(dst_p._p, size_pt=size_pt, color=color, force_bold=True if default_bold else None)


def insert_epic_table_via_pandoc_latex(ref_p, spec: dict) -> None:
    """Compile ALL table texts (caption, headers, cells, footnote) in ONE `pandoc -f latex -t docx` call for native `<m:oMath>`."""
    batch_items: List[str] = [spec["caption_tex"]]
    batch_items.extend(spec["headers"])
    for rdata in spec["rows"]:
        batch_items.extend(c if c else "EMPTYCELL" for c in rdata)
    if spec.get("note_tex"):
        batch_items.append(spec["note_tex"])

    for bi in batch_items:
        assert "\n\n" not in bi, f"Double newline inside table cell breaks batch cursor: {bi[:80]}"

    mini_doc = latex_snippet_to_doc_paras("\n\n".join(batch_items))
    m_paras = list(mini_doc.paragraphs)
    assert len(m_paras) == len(batch_items), f"Pandoc table para count mismatch: {len(m_paras)} vs {len(batch_items)}"
    cursor = 0

    # 1. Caption above table
    p_cap = insert_para_before(ref_p)
    set_para_spacing_xml(p_cap, before_dxa=200, after_dxa=80, line_dxa=269, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=True)
    r_ct = p_cap.add_run(spec["caption_title"])
    set_run_font(r_ct, "Times New Roman", 9.5, bold=True, color=BLACK)
    copy_pandoc_para_contents(m_paras[cursor], p_cap, size_pt=9.5, color=NEAR_BLACK, default_bold=False)
    cursor += 1

    # 2. Pure-black 9,403-dxa 3-line booktabs table
    ncols = len(spec["headers"])
    n_total_rows = 1 + len(spec["rows"])
    tbl = ref_p._parent.add_table(rows=n_total_rows, cols=ncols, width=Inches(6.53))
    ref_p._p.addprevious(tbl._tbl)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        if child.tag in (qn("w:tblW"), qn("w:tblBorders"), qn("w:tblLayout"), qn("w:jc"), qn("w:tblCellMar")):
            tblPr.remove(child)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{TOTAL_TWIPS}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:right w:val="none"/>'
            '<w:insideH w:val="none"/>'
            '<w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl._tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for w_dxa in spec["col_widths"]:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        grid.append(gc)
    tblPr.addnext(grid)

    font_pt = float(spec.get("font_pt", 8.5))
    group_rows = set(spec.get("group_rows", set()))
    all_rows_raw = [spec["headers"]] + spec["rows"]

    for ri, rdata in enumerate(all_rows_raw):
        row = tbl.rows[ri]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if ri == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")} w:val="on"/>'))

        is_group_hdr = (ri > 0) and ((ri - 1) in group_rows)
        if is_group_hdr and all(c == "" for c in rdata[1:]):
            merged = row.cells[0]
            for ci in range(1, ncols):
                merged.merge(row.cells[ci])
            tcPr = merged._tc.get_or_add_tcPr()
            for old_t in list(tcPr):
                if old_t.tag in (qn("w:tcW"), qn("w:tcBorders"), qn("w:tcMar"), qn("w:shd")):
                    tcPr.remove(old_t)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{TOTAL_TWIPS}" w:type="dxa"/>'))
            bdr_top = '<w:top w:val="single" w:sz="4" w:space="0" w:color="444444"/>' if ri > 1 else ""
            tcPr.append(
                parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    f'{bdr_top}'
                    '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="666666"/>'
                    '<w:left w:val="none"/><w:right w:val="none"/>'
                    '</w:tcBorders>'
                )
            )
            tcPr.append(
                parse_xml(
                    f'<w:tcMar {nsdecls("w")}>'
                    '<w:top w:w="65" w:type="dxa"/><w:bottom w:w="45" w:type="dxa"/>'
                    '<w:left w:w="65" w:type="dxa"/><w:right w:w="65" w:type="dxa"/>'
                    '</w:tcMar>'
                )
            )
            merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p0 = merged.paragraphs[0]
            set_para_spacing_xml(p0, before_dxa=0, after_dxa=0, line_dxa=250, align=WD_ALIGN_PARAGRAPH.LEFT, widow=False)
            copy_pandoc_para_contents(m_paras[cursor], p0, size_pt=font_pt, color=BLACK, default_bold=True)
            cursor += ncols
            continue

        for ci in range(ncols):
            cell = row.cells[ci]
            w_dxa = spec["col_widths"][ci]
            p_align = WD_ALIGN_PARAGRAPH.LEFT if spec["col_aligns"][ci] == "L" else WD_ALIGN_PARAGRAPH.CENTER

            tcPr = cell._tc.get_or_add_tcPr()
            for old_t in list(tcPr):
                if old_t.tag in (qn("w:tcW"), qn("w:tcBorders"), qn("w:tcMar"), qn("w:shd")):
                    tcPr.remove(old_t)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))

            if ri == 0:
                tcPr.append(
                    parse_xml(
                        f'<w:tcBorders {nsdecls("w")}>'
                        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
                        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                        '<w:left w:val="none"/><w:right w:val="none"/>'
                        '</w:tcBorders>'
                    )
                )
            elif ri == n_total_rows - 1:
                tcPr.append(
                    parse_xml(
                        f'<w:tcBorders {nsdecls("w")}>'
                        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
                        '<w:left w:val="none"/><w:right w:val="none"/>'
                        '</w:tcBorders>'
                    )
                )
            else:
                tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'))

            v_pad = 70 if (spec.get("row_gap_pt") and ri > 0) else 50
            tcPr.append(
                parse_xml(
                    f'<w:tcMar {nsdecls("w")}>'
                    f'<w:top w:w="{v_pad}" w:type="dxa"/><w:bottom w:w="{v_pad}" w:type="dxa"/>'
                    '<w:left w:w="55" w:type="dxa"/><w:right w:w="55" w:type="dxa"/>'
                    '</w:tcMar>'
                )
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p0 = cell.paragraphs[0]
            set_para_spacing_xml(p0, before_dxa=0, after_dxa=0, line_dxa=248, align=p_align, widow=False)
            if m_paras[cursor].text.strip() != "EMPTYCELL":
                copy_pandoc_para_contents(m_paras[cursor], p0, size_pt=font_pt, color=BLACK, default_bold=(ri == 0))
            cursor += 1

    # 3. Optional footnote below table
    if spec.get("note_tex") and cursor < len(m_paras):
        p_note = insert_para_before(ref_p)
        set_para_spacing_xml(p_note, before_dxa=60, after_dxa=180, line_dxa=255, align=WD_ALIGN_PARAGRAPH.JUSTIFY, widow=True)
        copy_pandoc_para_contents(m_paras[cursor], p_note, size_pt=8.5, color=DARK_GRAY, default_bold=False)
    else:
        p_sp = insert_para_before(ref_p)
        set_para_spacing_xml(p_sp, before_dxa=0, after_dxa=140, line_dxa=240, align=WD_ALIGN_PARAGRAPH.LEFT, widow=False)


def wrap_omml_in_epic_eq_table(marker_p, math_p, eq_label: str) -> None:
    tbl = marker_p._parent.add_table(rows=1, cols=3, width=Inches(6.53))
    marker_p._p.addprevious(tbl._tbl)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        if child.tag in (qn("w:tblW"), qn("w:tblBorders"), qn("w:tblLayout"), qn("w:jc")):
            tblPr.remove(child)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{TOTAL_TWIPS}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    widths = [792, 7819, 792]
    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl._tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for w_dxa in widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        grid.append(gc)
    tblPr.addnext(grid)

    for ci, w_dxa in enumerate(widths):
        cell = tbl.rows[0].cells[ci]
        tcPr = cell._tc.get_or_add_tcPr()
        for old_t in list(tcPr):
            if old_t.tag in (qn("w:tcW"), qn("w:tcBorders"), qn("w:tcMar")):
                tcPr.remove(old_t)
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))
        tcPr.append(
            parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="55" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/>'
                '<w:left w:w="20" w:type="dxa"/><w:right w:w="20" w:type="dxa"/>'
                '</w:tcMar>'
            )
        )
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_mid = tbl.rows[0].cells[1].paragraphs[0]
    set_para_spacing_xml(p_mid, before_dxa=40, after_dxa=40, line_dxa=None, align=WD_ALIGN_PARAGRAPH.CENTER, widow=False)
    for child in list(math_p._p):
        if child.tag != qn("w:pPr"):
            p_mid._p.append(copy.deepcopy(child))
    style_omath_runs(p_mid._p, size_pt=10.5, color=BLACK)

    p_rhs = tbl.rows[0].cells[2].paragraphs[0]
    set_para_spacing_xml(p_rhs, before_dxa=0, after_dxa=0, line_dxa=None, align=WD_ALIGN_PARAGRAPH.RIGHT, widow=False)
    r_num = p_rhs.add_run(f"({eq_label})")
    set_run_font(r_num, "Times New Roman", 10.5, bold=False, color=BLACK)


def configure_epic_page_and_headers(doc: Document, header_text: str) -> None:
    for s in doc.sections:
        s.page_width = Inches(8.27)
        s.page_height = Inches(11.69)
        s.top_margin = Inches(0.95)
        s.bottom_margin = Inches(0.95)
        s.left_margin = Inches(0.87)
        s.right_margin = Inches(0.87)
        s.different_first_page_header_footer = True

        hp = s.header.paragraphs[0]
        hp.text = ""
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for part in re.split(r"(\*[^*]+\*)", header_text):
            if not part:
                continue
            if part.startswith("*") and part.endswith("*"):
                hr = hp.add_run(part[1:-1])
                set_run_font(hr, "Times New Roman", 8.5, italic=True, color=RGBColor(0x55, 0x55, 0x55))
            else:
                hr = hp.add_run(part)
                set_run_font(hr, "Times New Roman", 8.5, italic=False, color=RGBColor(0x55, 0x55, 0x55))

        fp = s.footer.paragraphs[0]
        fp.text = ""
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run()
        set_run_font(fr, "Times New Roman", 9.5, color=RGBColor(0x44, 0x44, 0x44))
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = " PAGE "
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "separate")
        fld3 = OxmlElement("w:fldChar")
        fld3.set(qn("w:fldCharType"), "end")
        fr._r.extend([fld1, instr, fld2, fld3])

    if "Normal" in doc.styles:
        ns = doc.styles["Normal"]
        ns.font.name = "Times New Roman"
        ns.font.size = Pt(10.5)
        ns.font.color.rgb = BLACK


def compile_latex_stream_to_epic_docx(
    tex_stream: str,
    out_docx_path: Path,
    *,
    is_si: bool,
    tables_map: Dict[int, dict],
    header_text: str,
) -> None:
    # Apply non-breaking spaces before figure, table, and plate numbers outside @@...@@ markers
    tex_stream_nb = "\n".join(
        ln if ln.lstrip().startswith("@@") else re.sub(
            r"\b((?:Supplementary\s+)?(?:Figs?\.|Figures?|Tables?|Plates?))(?:\\ +| +)(?=\d)",
            r"\1~",
            ln,
        )
        for ln in tex_stream.splitlines()
    )
    proc = subprocess.run(
        [str(PANDOC_BIN), "-f", "latex", "-t", "docx"],
        input=tex_stream_nb.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    doc = Document(io.BytesIO(proc.stdout))
    configure_epic_page_and_headers(doc, header_text)

    paras = list(doc.paragraphs)
    idx = 0
    to_remove: List[docx.text.paragraph.Paragraph] = []

    while idx < len(paras):
        p = paras[idx]
        txt = p.text.strip()
        sname = p.style.name if p.style else ""

        if txt.startswith(("@@TITLE@@ ", "@@SI_TITLE@@ ")):
            prefix = "@@SI_TITLE@@" if txt.startswith("@@SI_TITLE@@") else "@@TITLE@@"
            for r in p.runs:
                if prefix in r.text:
                    r.text = re.sub(rf"^{re.escape(prefix)}\s*", "", r.text)
                    break
            p.style = doc.styles["Normal"]
            set_para_spacing_xml(p, before_dxa=0, after_dxa=160, line_dxa=276, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True, widow=False)
            style_all_runs_in_para(p, size_pt=14.0 if is_si else 15.0, color=BLACK, force_bold=True)
            idx += 1
            continue

        if txt in ("@@AUTHOR_BLOCK@@", "@@SI_AUTHOR_BLOCK@@"):
            insert_epic_author_block(p, is_si=is_si)
            to_remove.append(p)
            idx += 1
            continue

        if txt == "@@ABSTRACT_HDR@@":
            p.text = ""
            p.style = doc.styles["Normal"]
            set_para_spacing_xml(p, before_dxa=120, after_dxa=80, line_dxa=None, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True, widow=False)
            set_para_border(p, top=(6, 8, "333333"))
            r = p.add_run("Abstract")
            set_run_font(r, "Times New Roman", 11.5, bold=True, color=BLACK)
            idx += 1
            continue

        if txt.startswith("@@ABSTRACT_BODY@@"):
            for r in p.runs:
                if "@@ABSTRACT_BODY@@" in r.text:
                    r.text = re.sub(r"^@@ABSTRACT_BODY@@\s*", "", r.text)
                    break
            set_para_spacing_xml(p, before_dxa=0, after_dxa=200, line_dxa=276, align=WD_ALIGN_PARAGRAPH.JUSTIFY, widow=True)
            set_para_border(p, bottom=(6, 8, "333333"))
            style_all_runs_in_para(p, size_pt=10.0, color=NEAR_BLACK, force_bold=False)
            idx += 1
            continue

        m_sfig = re.match(r"^@@SUPP_FIG_(\d+)@@$", txt)
        if m_sfig:
            sfnum = int(m_sfig.group(1))
            p.text = ""
            p.style = doc.styles["Normal"]
            set_para_spacing_xml(p, before_dxa=160, after_dxa=60, line_dxa=None, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True, widow=False)
            p.add_run().add_picture(str(SUPP_FIG_PATHS[sfnum]), width=Inches(6.40))
            idx += 1
            continue

        m_sfcap = re.match(r"^@@SUPP_FIGCAP_(\d+)@@\s*", txt)
        if m_sfcap:
            sfnum = int(m_sfcap.group(1))
            for r in p.runs:
                if f"@@SUPP_FIGCAP_{sfnum}@@" in r.text:
                    r.text = re.sub(rf"^@@SUPP_FIGCAP_{sfnum}@@\s*", "", r.text)
                    break
            style_all_runs_in_para(p, size_pt=9.5, color=NEAR_BLACK)
            r_pre_el = OxmlElement("w:r")
            t_el = OxmlElement("w:t")
            t_el.set(qn("xml:space"), "preserve")
            t_el.text = f"Supplementary Fig. {sfnum}. "
            r_pre_el.append(t_el)
            p._p.get_or_add_pPr().addnext(r_pre_el)
            r_pre = docx.text.run.Run(r_pre_el, p)
            set_run_font(r_pre, "Times New Roman", 9.5, bold=True, color=BLACK)
            set_para_spacing_xml(p, before_dxa=40, after_dxa=240, line_dxa=269, align=WD_ALIGN_PARAGRAPH.JUSTIFY, widow=True)
            idx += 1
            continue

        m_fig = re.match(r"^@@FIG_(\d+)@@$", txt)
        if m_fig:
            fnum = int(m_fig.group(1))
            p.text = ""
            p.style = doc.styles["Normal"]
            set_para_spacing_xml(p, before_dxa=160, after_dxa=60, line_dxa=None, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True, widow=False)
            p.add_run().add_picture(str(FIG_PATHS[fnum]), width=Inches(6.40))
            idx += 1
            continue

        m_fcap = re.match(r"^@@FIGCAP_(\d+)@@\s*", txt)
        if m_fcap:
            fnum = int(m_fcap.group(1))
            for r in p.runs:
                if f"@@FIGCAP_{fnum}@@" in r.text:
                    r.text = re.sub(rf"^@@FIGCAP_{fnum}@@\s*", "", r.text)
                    break
            style_all_runs_in_para(p, size_pt=9.5, color=NEAR_BLACK)
            r_pre_el = OxmlElement("w:r")
            t_el = OxmlElement("w:t")
            t_el.set(qn("xml:space"), "preserve")
            t_el.text = f"Fig. {fnum}. "
            r_pre_el.append(t_el)
            p._p.get_or_add_pPr().addnext(r_pre_el)
            r_pre = docx.text.run.Run(r_pre_el, p)
            set_run_font(r_pre, "Times New Roman", 9.5, bold=True, color=BLACK)
            set_para_spacing_xml(p, before_dxa=40, after_dxa=240, line_dxa=269, align=WD_ALIGN_PARAGRAPH.JUSTIFY, widow=True)
            idx += 1
            continue

        m_tbl = re.match(r"^@@(?:SI_)?TABLE_([A-Za-z0-9]+)@@$", txt)
        if m_tbl:
            raw_tk = m_tbl.group(1)
            tkey = int(raw_tk) if raw_tk.isdigit() and int(raw_tk) in tables_map else raw_tk
            insert_epic_table_via_pandoc_latex(p, tables_map[tkey])
            to_remove.append(p)
            idx += 1
            continue

        m_eq = re.match(r"^@@(?:SI_)?EQ_([A-Za-z0-9]+)@@$", txt)
        if m_eq and idx + 1 < len(paras):
            wrap_omml_in_epic_eq_table(p, paras[idx + 1], m_eq.group(1))
            to_remove.append(p)
            to_remove.append(paras[idx + 1])
            idx += 2
            continue

        m_ref = re.match(r"^@@REF_(\d+)@@\s*", txt)
        if m_ref:
            rnum = m_ref.group(1)
            for r in p.runs:
                if f"@@REF_{rnum}@@" in r.text:
                    r.text = re.sub(rf"^@@REF_{rnum}@@\s*", "", r.text)
                    break
            r_pre_el = OxmlElement("w:r")
            t_num = OxmlElement("w:t")
            t_num.set(qn("xml:space"), "preserve")
            t_num.text = f"{rnum}. "
            r_pre_el.append(t_num)
            r_pre_el.append(OxmlElement("w:tab"))
            pPr = p._p.get_or_add_pPr()
            pPr.addnext(r_pre_el)
            set_para_spacing_xml(p, before_dxa=0, after_dxa=70, line_dxa=269, align=WD_ALIGN_PARAGRAPH.LEFT, widow=True)
            pPr.append(parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:pos="461" w:val="left"/></w:tabs>'))
            pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="461" w:hanging="461"/>'))
            style_all_runs_in_para(p, size_pt=9.5, color=BLACK)
            idx += 1
            continue

        if sname == "Heading 1":
            set_para_spacing_xml(p, before_dxa=280, after_dxa=100, line_dxa=276, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True, widow=False)
            if is_si:
                set_para_border(p, bottom=(4, 8, "999999"))
            style_all_runs_in_para(p, size_pt=13.0, color=BLACK, force_bold=True)
            idx += 1
            continue

        if sname == "Heading 2":
            set_para_spacing_xml(p, before_dxa=220, after_dxa=80, line_dxa=276, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True, widow=False)
            style_all_runs_in_para(p, size_pt=11.5, color=BLACK, force_bold=True)
            idx += 1
            continue

        set_para_spacing_xml(p, before_dxa=0, after_dxa=120, line_dxa=283, align=WD_ALIGN_PARAGRAPH.JUSTIFY, widow=True)
        style_all_runs_in_para(p, size_pt=10.5, color=BLACK)
        idx += 1

    for p_rem in to_remove:
        remove_paragraph(p_rem)

    for p_chk in doc.paragraphs:
        assert "@@" not in p_chk.text, f"Unprocessed @@ marker in {out_docx_path.name}: {p_chk.text[:120]}"
    for t_chk in doc.tables:
        for row_c in t_chk.rows:
            for cell_c in row_c.cells:
                for p_chk in cell_c.paragraphs:
                    assert "@@" not in p_chk.text, f"Unprocessed @@ marker in table of {out_docx_path.name}: {p_chk.text[:120]}"

    doc.save(str(out_docx_path))
    print(f"[DONE] Saved Nature Communications styled Word document to {out_docx_path}")


# =============================================================================
# 7. Zero-Dependency ISO/IEC 29500 OOXML Source Data Workbook (.xlsx)
# =============================================================================

_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _col_letter(col_idx_1based: int) -> str:
    letters = []
    n = col_idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def _coerce_excel_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return "" if (math.isnan(val) or math.isinf(val)) else val
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return ""
    # Parse strict numeric strings (avoid turning IDs with leading zeros or scientific-free strings wrongly)
    if re.fullmatch(r"[+-]?\d+", s) and (len(s) == 1 or not s.lstrip("+-").startswith("0")):
        try:
            return int(s)
        except ValueError:
            return s
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d+[eE][+-]?\d+)", s):
        try:
            f = float(s)
            if not (math.isnan(f) or math.isinf(f)):
                return f
        except ValueError:
            return s
    return _ILLEGAL_XML_RE.sub("", s)


def write_ooxml_xlsx(out_path: Path, sheets: Sequence[Tuple[str, Sequence[Sequence[Any]]]]) -> None:
    """Write a standards-compliant multi-sheet OOXML `.xlsx` workbook with sharedStrings, styled headers, & frozen panes."""
    shared_strings: List[str] = []
    ss_index: Dict[str, int] = {}

    def _intern(text: str) -> int:
        clean = _ILLEGAL_XML_RE.sub("", text)
        idx = ss_index.get(clean)
        if idx is None:
            idx = len(shared_strings)
            ss_index[clean] = idx
            shared_strings.append(clean)
        return idx

    sheet_xmls: List[str] = []
    for sname, rows in sheets:
        assert len(sname) <= 31, f"Excel sheet name exceeds 31 chars: {sname}"
        nrows = len(rows)
        ncols = max((len(r) for r in rows), default=1)
        col_max_lens = [10] * ncols

        row_chunks: List[str] = []
        for r_idx, row in enumerate(rows, 1):
            style_id = 1 if r_idx == 1 else (2 if sname == "README" else 0)
            cell_chunks: List[str] = []
            for c_idx, raw_v in enumerate(row, 1):
                v = _coerce_excel_val(raw_v)
                ref = f"{_col_letter(c_idx)}{r_idx}"
                if v == "":
                    cell_chunks.append(f'<c r="{ref}" s="{style_id}"/>')
                    continue
                if isinstance(v, (int, float)):
                    s_len = len(str(v))
                    col_max_lens[c_idx - 1] = max(col_max_lens[c_idx - 1], min(s_len + 3, 24))
                    cell_chunks.append(f'<c r="{ref}" s="{style_id}"><v>{v}</v></c>')
                else:
                    s_str = str(v)
                    col_max_lens[c_idx - 1] = max(col_max_lens[c_idx - 1], min(len(s_str) + 3, 56 if sname == "README" else 42))
                    si = _intern(s_str)
                    cell_chunks.append(f'<c r="{ref}" t="s" s="{style_id}"><v>{si}</v></c>')
            row_chunks.append(f'<row r="{r_idx}">{"".join(cell_chunks)}</row>')

        cols_xml = "".join(
            f'<col min="{ci}" max="{ci}" width="{w:.1f}" customWidth="1"/>'
            for ci, w in enumerate(col_max_lens, 1)
        )
        dim_ref = f"A1:{_col_letter(ncols)}{max(nrows, 1)}"
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<dimension ref="{dim_ref}"/>'
            '<sheetViews><sheetView workbookViewId="0">'
            '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
            '</sheetView></sheetViews>'
            '<sheetFormatPr defaultRowHeight="15"/>'
            f'<cols>{cols_xml}</cols>'
            f'<sheetData>{"".join(row_chunks)}</sheetData>'
            '</worksheet>'
        )
        sheet_xmls.append(sheet_xml)

    ss_items = []
    for s in shared_strings:
        pres = ' xml:space="preserve"' if (s.startswith(" ") or s.endswith(" ") or "\n" in s) else ""
        ss_items.append(f"<si><t{pres}>{xml_escape(s)}</t></si>")
    shared_strings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
        f'{"".join(ss_items)}</sst>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="10"/><name val="Arial"/></font>'
        '<font><b/><sz val="10"/><name val="Arial"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE8EEF5"/><bgColor indexed="64"/></patternFill></fill>'
        '</fills>'
        '<borders count="2">'
        '<border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border><left/><right/><top style="thin"><color rgb="FF333333"/></top><bottom style="medium"><color rgb="FF333333"/></bottom><diagonal/></border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="3">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
        '</cellXfs>'
        '</styleSheet>'
    )

    wb_sheets_xml = "".join(
        f'<sheet name="{xml_escape(sname)}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, (sname, _) in enumerate(sheets, 1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{wb_sheets_xml}</sheets>'
        '</workbook>'
    )

    n_sh = len(sheets)
    wb_rels_items = [
        f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
        for idx in range(1, n_sh + 1)
    ]
    wb_rels_items.append(
        f'<Relationship Id="rId{n_sh + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    wb_rels_items.append(
        f'<Relationship Id="rId{n_sh + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(wb_rels_items)}</Relationships>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )

    ct_overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>',
    ]
    for idx in range(1, n_sh + 1):
        ct_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'{"".join(ct_overrides)}</Types>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        for idx, sxml in enumerate(sheet_xmls, 1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sxml)


def _csv_to_sheet_rows(csv_name: str, *, normalize_gates: bool = False) -> List[List[Any]]:
    with (TBL_DIR / csv_name).open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if normalize_gates:
        norm_rows: List[List[Any]] = [rows[0]]
        for r in rows[1:]:
            nr = [
                c.replace("Extended Data Figure", "Supplementary Fig.")
                .replace("Pre-registered", "Pre-specified")
                .replace("pre-registered", "pre-specified")
                for c in r
            ]
            norm_rows.append(nr)
        return norm_rows
    return rows


def build_source_data_xlsx() -> List[Tuple[str, int, int]]:
    """Build verified 15-sheet `Source_Data_Nature_Communications.xlsx` directly from `paper/tables/*.csv` + `results_synced/` + `.npz` probes."""
    import numpy as np

    t1_json = json.loads((RESULTS_DIR / "tier1_single_cell_benchmark.json").read_text(encoding="utf-8"))
    e8_json = json.loads((RESULTS_DIR / "phase4_virtual_screen" / "endogenous_ipsc_gate41_and_cccp_report.json").read_text(encoding="utf-8"))
    npz_dir = (
        ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data"
        if (ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data").exists()
        else PAPER_DIR / "figures" / "dl_candidates" / "data"
    )

    # 1. README cover sheet (row counts synced dynamically below after loading CSVs/JSONs/NPZs)
    readme_rows: List[List[Any]] = [
        ["Sheet Name", "Manuscript / SI Mapping", "Rows (Data)", "Exact Source File & Provenance"],
        ["README", "Cover sheet & numerical invariant manifest", 21, "Programmatically generated from MorphoFlow-Pre disk artifacts"],
        ["SuppTable1_Gates", "Supplementary Table 1; Figs. 1–8 & Supplementary Figs. 1–4 audits", 0, "paper/tables/TableS5_PreRegistered_GoNoGo_Gates_and_Figure_Audits.csv (pre-specified Gates 0.1–4.4, Failure Modes 1–3, & 12 figure audits)"],
        ["Fig2_Tier1_SC", "Main Table 1 (Single-cell flow), Fig. 2a–d, Supplementary Table 2", 0, "paper/tables/TableS1a_Tier1_SingleCell_Benchmark.csv + results_synced/tier1_single_cell_benchmark.json (viability AUROC & Spearman)"],
        ["Fig3_SuppFig1_ODE_UOT", "Fig. 1c–d, Fig. 3a–d, Supplementary Fig. 1a–d", 0, "paper/figures/dl_candidates/data/dl_cand1_ode_flow.npz + dl_cand2_uot_solver.npz (ODE trajectories, patient phase-plane, 843-condition UOT relaxation, solver scaling, & BF16 latency Pareto)"],
        ["Fig4_Fig6_Tier2_CrossLin", "Main Table 1 (Cell Health/JUMP-CP/HUVEC/LINCS/Conformal), Fig. 4a,b,d, Fig. 6a–d, Supplementary Table 3", 0, "paper/tables/TableS1b_Tier2_Multimodal_CrossLineage_and_Cohorts.csv (161,407 harmonized profiles across 5 lineages / 7 cohorts + full 108-row JSON-backed Tracks 1–5)"],
        ["Fig5_Latent_Dose_CKA", "Fig. 5a–d (intra-MOA cohesion, unseen-scaffold kNN purity, 41-dose Fisher bifurcation, & warm-start CKA)", 0, "paper/figures/dl_candidates/data/dl_cand3_latent_umap_dose.npz (persisted checkpoint representation, Fisher dose sweep, & 6x6 CKA probes)"],
        ["SuppFig2_CKA_MoE_Router", "Fig. 4c, Fig. 6b, Supplementary Fig. 2a–d (11x11 OpenPhenom CKA, MoE simplices, 6x3 Jacobians, & 9x9 expert orthogonality)", 0, "paper/figures/dl_candidates/data/dl_cand4_cka_moe_simplex.npz (layerwise HUVEC OpenPhenom CKA, barycentric centroids, counterfactual Jacobians, & expert cosines)"],
        ["SuppFig3_DiT_SetAttn", "Fig. 1b, Supplementary Fig. 3a–d (4x6 DiT attention entropy, AdaLN-Zero norms, B4 t=0->1 routing, Plate 34 colony ISAB, & 8-Hill gates)", 0, "paper/figures/dl_candidates/data/dl_cand5_dit_attn_spatial.npz (persisted CompartmentDiT, SetContextCalibrator, & DoseModeEncoder probes)"],
        ["SuppFig4_OOD_SPD_Conformal", "Fig. 1c, Fig. 6d, Supplementary Fig. 4a–d (Mahalanobis OOD landscape, 6x128 SPD gains, 128-eigenvalue fan, & 95-level conformal curves)", 0, "paper/figures/dl_candidates/data/dl_cand6_ood_spd_conformal.npz (whitened OOD coordinates, diagonal SPD spectrum, tau contraction curve, & split conformal calibration)"],
        ["Fig7_StageA_Top50", "Fig. 7a–c, Main Table 2, Supplementary Table 4", 0, "paper/tables/TableS2_Top50_Safe_Clinical_Drugs.csv (50/5,550 safe non-CAD clinical drugs; 84.0% dose-boundary bimodality)"],
        ["Fig7_FDA25", "Fig. 7a–c, Main Table 2, Supplementary Table 5", 0, "paper/tables/TableS2b_Top25_Launched_FDA_Drugs.csv (all 25 Repurposing Hub Launched/Withdrawn non-CAD catalog entries, incl. US FDA Rx, ex-US Rx, veterinary/withdrawn entries, nutraceuticals, & vitamin D secosteroids)"],
        ["Fig7_Q1_DualModal34", "Fig. 7d, Main Table 2, Supplementary Table 6", 0, "paper/tables/TableS3_Q1_DualModal_Imaging_x_L1000_CLEAR.csv (34 Q1 dual-modal Imaging Top-15% x L1000 CLEAR Top-25% hypotheses)"],
        ["Fig7_CRISPR_ORF", "Fig. 7c, Supplementary Table 7", 0, "paper/tables/TableS4_Top30_Safe_CRISPR_and_ORF.csv (Top-30 safe CRISPR KO + Top-30 safe ORF whole-proteome modifiers)"],
        ["Fig8_Endogenous_10Plate", "Fig. 8a, Supplementary Table 8", 0, "paper/tables/TableS6_Endogenous_iPSC_10Plate_Audit_and_Gate41.csv (10 plates, 645,319 raw 16-bit patient iPSCs, all 49 plate x axis rows)"],
        ["Fig8_Gate41_Tier1_CCCP", "Main Table 2, Fig. 8b–d, Supplementary Notes 2 & 4", 0, "results_synced/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json (Module 2 scenarios incl. P3OW n=5,558; Module 3 Tier-1 patient transport; Module 4 CCCP dose curves; P21/P22 per-well breakdown)"],
        ["", "", "", ""],
        ["Verified Key Invariant", "Exact Value", "Scope", "Notes"],
        ["Active diagonal-SPD parameters", 3938284, "MorphoFlow-Pre architecture", "DoseModeEncoder 7,140 + Router 723,507 + active SetContextCalibrator 380,128 + Module-1 DiT/heads 2,827,509 (persisted checkpoints retain 132,096-param inactive zero-initialized u_head buffer -> 4,070,380 total)"],
        ["Balanced Plate 3 OW safe-drug denominator (P3OW)", 5558, "Gate 4.1 dynamic guardrails", "Published P34 = 5,550; P34OW = 2,996; P3OW = 5,558; P3 Caliper = 5,558 across 6,652 screened drugs"],
        ["Harmonized public / single-cell / patient iPSC scale", "161,407 / 1,506,605 / 645,319", "5 lineages / 7 public cohorts + patient iPSCs", "U2OS, A549, ES2, HCC44, primary HUVEC; Lyso [124:127] = 100% NaN across all public cohorts; Slot 3 L1000 = 0 air-gap"],
        ["Stage-A dose-boundary bimodality & cytotox median", "84.0% (42/50) / 0.8528", "Unfiltered Stage-A audit", "42/50 Top-50 at <=0.05 or >=3.7 uM (38.0% at 7.454 uM cap); 380 cytotoxic MOAs median 10 uM survival = 0.8528 vs 0.9160 non-cytotoxic"],
    ]

    # 2. SuppTable1_Gates
    gates_rows = _csv_to_sheet_rows("TableS5_PreRegistered_GoNoGo_Gates_and_Figure_Audits.csv", normalize_gates=True)

    # 3. Fig2_Tier1_SC (augment TableS1a with exact viability head eval from JSON)
    t1_rows = _csv_to_sheet_rows("TableS1a_Tier1_SingleCell_Benchmark.csv")
    viab_eval = t1_json.get("viability_head_eval", {})
    t1_rows[0] = list(t1_rows[0]) + ["viab_tox_lt_050_auroc", "viab_tox_lt_070_auroc", "viab_entity_spearman", "viab_cond_spearman", "viab_mae"]
    for row in t1_rows[1:]:
        mkey = row[0]
        ve = viab_eval.get(mkey)
        if ve:
            row.extend([
                round(ve["auroc_tox_lt_050"], 6),
                round(ve["auroc_tox_lt_070"], 6),
                round(ve["spearman_entity"], 6),
                round(ve["spearman_cond"], 6),
                round(ve["mae"], 6),
            ])
        else:
            row.extend(["", "", "", "", ""])

    # 4. Fig3_SuppFig1_ODE_UOT (from dl_cand1_ode_flow.npz + dl_cand2_uot_solver.npz)
    f3_rows: List[List[Any]] = [[
        "panel", "series_or_entity", "step_or_nfe", "value_1", "value_2", "value_3", "value_4", "notes",
    ]]
    z1 = np.load(npz_dir / "dl_cand1_ode_flow.npz", allow_pickle=True)
    z2 = np.load(npz_dir / "dl_cand2_uot_solver.npz", allow_pickle=True)
    for k_idx, tv in enumerate(np.linspace(0.0, 1.0, 25)):
        for dname in ("seocalcitol", "apalutamide", "rolipram", "AZD7986", "dasatinib", "cladribine"):
            tr = z1[f"p34_mean_{dname}"][k_idx]
            meta = z1[f"p34_meta_{dname}"]
            f3_rows.append([
                "Fig3b_Patient_ODE_Trajectory", dname, round(float(tv), 4),
                round(float(tr[0]), 6), round(float(tr[3]), 6),
                round(float(meta[2]), 6), round(float(meta[3]), 6),
                "Col4=NucArea_SD; Col5=PeriMito_SD; Col6=curvature_kappa; Col7=straightness_S",
            ])
    for t_v, ed_m, ed_s, sd_m, sd_s in zip(z1["t_grid_9"], z1["ed_mean_9"], z1["ed_se_9"], z1["sd_mean_9"], z1["sd_se_9"]):
        f3_rows.append([
            "Fig3d_ODE_Contraction", "Active57_Unseen", round(float(t_v), 4),
            round(float(ed_m), 6), round(float(ed_s), 6), round(float(sd_m), 6), round(float(sd_s), 6),
            "Col4=10D_ED_mean; Col5=10D_ED_SE; Col6=128D_Sinkhorn_mean; Col7=128D_Sinkhorn_SE",
        ])
    for coh_lbl, st_arr in (("Public_Tier1_Test", z1["str_tier1_stats"]), ("Patient_iPSC_P34", z1["str_ipsc_stats"])):
        f3_rows.append([
            "Fig3d_Straightness_Summary", coh_lbl, "",
            round(float(st_arr[0]), 6), round(float(st_arr[1]), 6), round(float(st_arr[2]), 6), round(float(st_arr[3]), 6),
            "Summary quantiles/mean of ODE trajectory straightness S",
        ])
    gs = z2["gan_stats"]
    f3_rows.append([
        "SuppFig1a_Ganetespib_Sinkhorn_UOT", "ganetespib_160x128", "40_iter",
        round(float(gs[0]), 6), round(float(gs[1]), 6), round(float(gs[2]), 6), round(float(gs[3]), 6),
        f"extra_stat={float(gs[4]):.6f}; balanced_OT_vs_semi_relaxed_UOT_summary",
    ])
    for nm, sp, st, spred, rho_v, q10_v, cr_v in zip(
        z2["names_843"], z2["splits_843"], z2["s_true_843"], z2["s_pred_843"],
        z2["rho_843"], z2["q10_rel_843"], z2["cost_red_843"],
    ):
        f3_rows.append([
            "SuppFig1b_843_UOT_Relaxation", f"{nm} ({sp})", "",
            round(float(st), 6), round(float(spred), 6), round(float(rho_v), 6), round(float(q10_v), 6),
            f"Col4=measured_s; Col5=pred_s_hat; Col6=rho(s); Col7=Q10_src_weight; cost_red_pct={float(cr_v):.4f}",
        ])
    for solver_lbl, nfe_a, m_a, q25_a, q75_a in (
        ("Euler", z2["disc_euler_nfe"], z2["disc_euler_mean"], z2["disc_euler_q25"], z2["disc_euler_q75"]),
        ("Midpoint_RK2", z2["disc_midpoint_nfe"], z2["disc_midpoint_mean"], z2["disc_midpoint_q25"], z2["disc_midpoint_q75"]),
        ("Classic_RK4", z2["disc_rk4_nfe"], z2["disc_rk4_mean"], z2["disc_rk4_q25"], z2["disc_rk4_q75"]),
    ):
        for nfe_v, mv, q25v, q75v in zip(nfe_a, m_a, q25_a, q75_a):
            f3_rows.append([
                "SuppFig1c_FP32_Discretization", solver_lbl, int(nfe_v),
                round(float(mv), 8), round(float(q25v), 8), round(float(q75v), 8), "",
                "Col3=NFE; Col4=mean_L2_err_vs_RK4_K64; Col5=Q25; Col6=Q75",
            ])
    for solver_lbl, k_a, nfe_a, ms_a, ed_a in (
        ("Euler", z2["par_euler_K"], z2["par_euler_nfe"], z2["par_euler_ms"], z2["par_euler_ed"]),
        ("Midpoint_RK2", z2["par_midpoint_K"], z2["par_midpoint_nfe"], z2["par_midpoint_ms"], z2["par_midpoint_ed"]),
        ("Classic_RK4", z2["par_rk4_K"], z2["par_rk4_nfe"], z2["par_rk4_ms"], z2["par_rk4_ed"]),
    ):
        for kv, nfe_v, msv, edv in zip(k_a, nfe_a, ms_a, ed_a):
            f3_rows.append([
                "SuppFig1d_BF16_Latency_Pareto", solver_lbl, int(nfe_v),
                int(kv), round(float(msv), 5), round(float(edv), 6), "",
                "Col3=NFE; Col4=steps_K; Col5=RTX_PRO_6000_BF16_ms_per_cond; Col6=active57_10D_ED",
            ])

    # 5. Direct Tier-2 CSV sheet
    tier2_rows = _csv_to_sheet_rows("TableS1b_Tier2_Multimodal_CrossLineage_and_Cohorts.csv")

    # 6. Fig5_Latent_Dose_CKA (from dl_cand3_latent_umap_dose.npz)
    f5_rows: List[List[Any]] = [[
        "panel", "entity_or_class", "parameter_or_dose", "value_1", "value_2", "value_3", "notes",
    ]]
    z3 = np.load(npz_dir / "dl_cand3_latent_umap_dose.npz", allow_pickle=True)
    for cname, ccnt, cs0, crt, cd4 in zip(
        z3["cohesion_names"], z3["cohesion_counts"], z3["cohesion_s0"], z3["cohesion_router"], z3["cohesion_dit4"]
    ):
        f5_rows.append([
            "Fig5b_IntraMOA_Cohesion", str(cname), int(ccnt),
            round(float(cs0), 6), round(float(crt), 6), round(float(cd4), 6),
            "Col3=n_drugs; Col4=Slot0_cos; Col5=Router_cos; Col6=DiT_L4_cos",
        ])
    chance_p = round(float(z3["knn_purity_chance"]), 6)
    for kv, ps0, prt, pd4 in zip(z3["knn_k_grid"], z3["knn_purity_s0"], z3["knn_purity_router"], z3["knn_purity_dit4"]):
        f5_rows.append([
            "Fig5b_UnseenScaffold_kNN_Purity", "n=909_unseen_queries", int(kv),
            round(float(ps0), 6), round(float(prt), 6), round(float(pd4), 6),
            f"Col3=k; Col4=Slot0; Col5=Router; Col6=DiT_L4 (chance={chance_p})",
        ])
    d41 = z3["bif_doses_41"]
    for flbl, fik, fz, fs in zip(z3["bif_focal_labels"], z3["bif_focal_iks"], z3["bif_focal_z"], z3["bif_focal_surv"]):
        for d_uM, zv, sv in zip(d41, fz, fs):
            f5_rows.append([
                "Fig5c_Fisher_41Dose_Sweep", f"{flbl} ({fik})", round(float(d_uM), 5),
                round(float(zv), 6), round(float(sv), 6), "",
                "Col3=dose_uM; Col4=Fisher_z_SD; Col5=pred_survival",
            ])
    f5_rows.append([
        "Fig5c_Cladribine_Biphasic_Landmarks", "Cladribine", round(float(z3["bif_clad_zero_cross_uM"]), 5),
        round(float(z3["bif_clad_peak_dose_uM"]), 5), round(float(z3["bif_clad_peak_z"]), 6), round(float(z3["bif_clad_min_z"]), 6),
        "Col3=zero_cross_uM; Col4=peak_dose_uM; Col5=peak_z; Col6=min_z",
    ])
    mnames = [str(x) for x in z3["warm_mod_names"]]
    for idx_m, mnm in enumerate(mnames):
        f5_rows.append([
            "Fig5d_WarmStart_Diagonal_CKA", mnm, idx_m,
            round(float(z3["diag_mlin_warm"][idx_m]), 6),
            round(float(z3["diag_u2os_warm"][idx_m]), 6),
            round(float(z3["diag_init_warm"][idx_m]), 6),
            "Col4=MultiLineage_WarmStart; Col5=U2OS_Only_WarmStart; Col6=Random_Init",
        ])

    # 7. SuppFig2_CKA_MoE_Router (from dl_cand4_cka_moe_simplex.npz)
    sf2_rows: List[List[Any]] = [[
        "panel", "row_label", "col_label_or_compartment", "value_1", "value_2", "value_3", "notes",
    ]]
    z4 = np.load(npz_dir / "dl_cand4_cka_moe_simplex.npz", allow_pickle=True)
    c11_lbls = [str(x) for x in z4["cka11_labels"]]
    for r_i, r_l in enumerate(c11_lbls):
        for c_i, c_l in enumerate(c11_lbls):
            sf2_rows.append([
                "SuppFig2a_11x11_Layerwise_CKA", r_l, c_l,
                round(float(z4["cka11_test"][r_i, c_i]), 6),
                round(float(z4["cka11_all"][r_i, c_i]), 6),
                "", "Col4=unseen_test_n110_CKA; Col5=all_matched_n733_CKA",
            ])
    for st_i, st_nm in enumerate([str(x) for x in z4["depth_stage_names"]]):
        sf2_rows.append([
            "SuppFig2a_Depthwise_OpenPhenom_CKA", st_nm, f"stage_{st_i}",
            round(float(z4["ens_depth_te"][st_i]), 6),
            round(float(z4["ens_depth_all"][st_i]), 6),
            round(float(z4["mem_cka_te"][:, st_i].std()), 6),
            "Col4=ens_unseen_n110; Col5=ens_all_n733; Col6=5member_SD_unseen",
        ])
    for c_idx, c_nm in enumerate([str(x) for x in z4["centroid_names"]]):
        for comp_i, comp_lbl in enumerate(("Nuc", "Mito", "Aux")):
            gw = z4["centroid_gates"][c_idx, comp_i]
            sf2_rows.append([
                "SuppFig2b_MoE_Simplex_Centroid", c_nm, comp_lbl,
                round(float(gw[0]), 6), round(float(gw[1]), 6), round(float(gw[2]), 6),
                "Col4=Slot0_SeqChem; Col5=Slot1_PPI_GO; Col6=Slot2_DepMap (Slot3_L1000=0.000)",
            ])
    for org_i, org_nm in enumerate([str(x) for x in z4["org_names"]]):
        for s_i, s_lbl in enumerate(("S0_SeqChem", "S1_PPI_GO", "S2_DepMap")):
            sf2_rows.append([
                "SuppFig2c_Counterfactual_Jacobian", org_nm, s_lbl,
                round(float(z4["jac_rms"][org_i, s_i]), 6),
                round(float(z4["jac_share"][org_i, s_i]), 6),
                "", "Col4=RMS_shift_n3235_unseen; Col5=percentage_share",
            ])
    for e_lbl, e_med in zip(z4["ent_labels"], z4["ent_medians"]):
        sf2_rows.append([
            "SuppFig2d_Routing_Entropy_Median", str(e_lbl), "Shannon_H_nats",
            round(float(e_med), 6), "", "", "Bounded by ln(3)=1.0986 nats",
        ])
    e9_lbls = [str(x) for x in z4["exp_9x9_labels"]]
    for r_i, r_l in enumerate(e9_lbls):
        for c_i, c_l in enumerate(e9_lbls):
            sf2_rows.append([
                "SuppFig2d_9x9_Expert_Orthogonality", r_l, c_l,
                round(float(z4["exp_9x9_cos"][r_i, c_i]), 6), "", "", "Absolute cosine similarity |cos|",
            ])

    # 8. SuppFig3_DiT_SetAttn (from dl_cand5_dit_attn_spatial.npz)
    sf3_rows: List[List[Any]] = [[
        "panel", "block_or_cell", "index_or_time", "value_1", "value_2", "value_3", "value_4", "notes",
    ]]
    z5 = np.load(npz_dir / "dl_cand5_dit_attn_spatial.npz", allow_pickle=True)
    attn_ens = z5["dit_attn_ens_t_l_h_4x4"].mean(axis=0)  # (4, 6, 4, 4)
    for l_idx in range(4):
        for h_idx in range(6):
            p_mat = np.clip(attn_ens[l_idx, h_idx], 1e-8, 1.0)
            ent_lh = float(-(p_mat * np.log(p_mat)).sum(axis=-1).mean())
            sf3_rows.append([
                "SuppFig3a_DiT_Head_Entropy", f"B{l_idx+1}", f"H{h_idx}",
                round(ent_lh, 6), "", "", "", "Mean self-attention Shannon entropy (nats; uniform ceiling ln(4)=1.3863)",
            ])
        mod_names = ("shift_mha", "scale_mha", "gate_mha", "shift_ffn", "scale_ffn", "gate_ffn")
        for m_i, m_lbl in enumerate(mod_names):
            sf3_rows.append([
                "SuppFig3a_AdaLN_Frobenius_Norm", f"B{l_idx+1}", m_lbl,
                round(float(z5["adaln_fro_norms_ens_l_6"][l_idx, m_i]), 6),
                round(float(z5["adaln_fro_norms_m0_l_6"][l_idx, m_i]), 6),
                "", "", "Col4=5_member_ensemble_norm; Col5=single_seed_norm",
            ])
    b4_m0 = z5["dit_attn_m0_t_l_h_4x4"][:, 3].mean(axis=1)  # (25, 4, 4) plotted in Supp. Fig. 3b
    b4_ens = z5["dit_attn_ens_t_l_h_4x4"][:, 3].mean(axis=1)
    for tag_b4, b4_arr in (("Block_B4_L4_m0_plotted", b4_m0), ("Block_B4_L4_5ens", b4_ens)):
        for tv, mat4 in zip(z5["t_grid_25"], b4_arr):
            sf3_rows.append([
                "SuppFig3b_BlockB4_CrossToken_Routing", tag_b4, round(float(tv), 4),
                round(float(mat4[3, 1]), 6), round(float(mat4[0, 1]), 6),
                round(float(mat4[2, 1]), 6), round(float(mat4[0, 2]), 6),
                "Col3=ODE_t; Col4=Env->Mito; Col5=Nuc->Mito; Col6=Aux->Mito; Col7=Nuc->Aux",
            ])
    for c_i in range(len(z5["p34_x_um"])):
        sf3_rows.append([
            "SuppFig3c_Plate34_Colony_ISAB", str(z5["p34_fov_id"]), c_i,
            round(float(z5["p34_x_um"][c_i]), 3),
            round(float(z5["p34_y_um"][c_i]), 3),
            round(float(z5["p34_knn5_log"][c_i]), 5),
            round(float(z5["p34_attn_core"][c_i]), 6),
            f"Col7=core_attn_H0Q14; edge_attn_H1Q14={float(z5['p34_attn_edge'][c_i]):.6f}",
        ])
    for d_v, gc, gv in zip(z5["dose_uM_curve"][::4], z5["g_comp_81x3"][::4], z5["g_viab_81"][::4]):
        sf3_rows.append([
            "SuppFig3d_8Hill_Potency_Gates", "DoseModeEncoder", round(float(d_v), 6),
            round(float(gc[0]), 6), round(float(gc[1]), 6), round(float(gc[2]), 6), round(float(gv), 6),
            "Col3=dose_uM; Col4=g_Nuc; Col5=g_Mito; Col6=g_Aux; Col7=g_viab",
        ])

    # 9. SuppFig4_OOD_SPD_Conformal (from dl_cand6_ood_spd_conformal.npz)
    sf4_rows: List[List[Any]] = [[
        "panel", "lineage_or_regime", "index_or_level", "value_1", "value_2", "value_3", "value_4", "notes",
    ]]
    z6 = np.load(npz_dir / "dl_cand6_ood_spd_conformal.npz", allow_pickle=True)
    for grp_lbl, c2d, dm_arr in (
        ("U2OS_SC", z6["coords_u2os_sc_2d"], z6["dm_u2os_sc"]),
        ("A549_LINCS", z6["coords_a549_lincs_2d"], z6["dm_a549_lincs"]),
        ("Patient_iPSC_P34_WT", z6["coords_p34_wt_2d"], z6["dm_p34_wt"]),
        ("Patient_iPSC_P34_R693Q", z6["coords_p34_rq_2d"], z6["dm_p34_rq"]),
        ("Patient_iPSC_P3_WT", z6["coords_p3_wt_2d"], z6["dm_p3_wt"]),
        ("Patient_iPSC_P3_R693Q", z6["coords_p3_rq_2d"], z6["dm_p3_rq"]),
    ):
        for p_i, (xy, dmv) in enumerate(zip(c2d, dm_arr)):
            sf4_rows.append([
                "SuppFig4a_Mahalanobis_OOD_Clouds", grp_lbl, p_i,
                round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(dmv), 5),
                round(float(z6["r90_m0"]), 5),
                "Col4=whitened_z1; Col5=orth_z2; Col6=d_Mahal; Col7=r90_trust_radius",
            ])
    spd_lins = [str(x) for x in z6["spd_lineage_names"]]
    for l_i, l_nm in enumerate(spd_lins):
        vec128 = z6["spd_6x128"][l_i]
        for blk_nm, sl in (
            ("Nuc_0_31", slice(0, 32)),
            ("Mito_32_63", slice(32, 64)),
            ("ER_64_79", slice(64, 80)),
            ("RNA_80_95", slice(80, 96)),
            ("AGP_96_111", slice(96, 112)),
            ("CellShape_112_119", slice(112, 120)),
            ("CellHealth_120_123", slice(120, 124)),
            ("Lyso_124_127", slice(124, 128)),
        ):
            sub_v = vec128[sl]
            sf4_rows.append([
                "SuppFig4b_Diagonal_SPD_Block_Summary", l_nm, blk_nm,
                round(float(sub_v.min()), 6), round(float(np.median(sub_v)), 6),
                round(float(sub_v.mean()), 6), round(float(sub_v.max()), 6),
                "Col4=min_alpha; Col5=median_alpha; Col6=mean_alpha; Col7=max_alpha",
            ])
    for dm_v, tau_v, fan_row in zip(
        z6["d_mahal_grid_281"][::7], z6["tau_curve_281"][::7], z6["spectral_fan_281x128"][::7]
    ):
        sf4_rows.append([
            "SuppFig4c_128Eigenvalue_Contraction_Fan", "EB_Trust_Contraction", round(float(dm_v), 3),
            round(float(tau_v), 6), round(float(fan_row.min()), 6),
            round(float(np.median(fan_row)), 6), round(float(fan_row.max()), 6),
            "Col3=d_Mahal; Col4=trust_tau; Col5=min_alpha_eff; Col6=med_alpha_eff; Col7=max_alpha_eff",
        ])
    for nom_v, cid, czs, cnv, ctc in zip(
        z6["conformal_nom_95"], z6["cov_id_mondrian_95"], z6["cov_loco_zs_95"],
        z6["cov_loco_naive_95"], z6["cov_loco_tgt_cal_95"],
    ):
        sf4_rows.append([
            "SuppFig4d_95Point_Conformal_Calibration", "Nominal_vs_Empirical", round(float(nom_v), 4),
            round(float(cid), 6), round(float(czs), 6), round(float(cnv), 6), round(float(ctc), 6),
            "Col3=nominal_1_minus_alpha; Col4=ID_Mondrian; Col5=LOCO_Pure_ZS; Col6=LOCO_Naive; Col7=LOCO_Target_Cal",
        ])

    # 10–14. Direct Phase-4 & Endogenous CSV sheets
    s2_rows = _csv_to_sheet_rows("TableS2_Top50_Safe_Clinical_Drugs.csv")
    s2b_rows = _csv_to_sheet_rows("TableS2b_Top25_Launched_FDA_Drugs.csv")
    s3_rows = _csv_to_sheet_rows("TableS3_Q1_DualModal_Imaging_x_L1000_CLEAR.csv")
    s4_rows = _csv_to_sheet_rows("TableS4_Top30_Safe_CRISPR_and_ORF.csv")
    s6_rows = _csv_to_sheet_rows("TableS6_Endogenous_iPSC_10Plate_Audit_and_Gate41.csv")

    # 15. Fig8_Gate41_Tier1_CCCP (structured multi-module table from endogenous_ipsc_gate41_and_cccp_report.json)
    m8_rows: List[List[Any]] = [[
        "module", "plate_or_scenario", "entity_or_well", "category_or_split", "dose_uM",
        "primary_metric_1", "primary_metric_2", "primary_metric_3", "primary_metric_4", "notes",
    ]]
    # Module 2 scenarios (9 rows)
    for sc_name, sc_d in e8_json["module2_gate_4_1_density_stability"]["scenarios"].items():
        m8_rows.append([
            "Module2_Gate41_Scenario",
            sc_name,
            "Dynamic_Guardrail_Safe_Set",
            "Drugs/CRISPR/ORF",
            "",
            sc_d.get("n_safe_drugs_dynamic_guardrail", ""),
            sc_d.get("n_safe_crispr_dynamic_guardrail", ""),
            sc_d.get("n_safe_orf_dynamic_guardrail", ""),
            sc_d.get("tier2_const_shift_sc_delta_w1_vs_l2_spearman_all_safe", ""),
            "Col6=n_safe_drugs; Col7=n_safe_crispr; Col8=n_safe_orf; Col9=W1_vs_L2_Spearman",
        ])
    # Module 3 Tier-1 caliper-matched perturbations on Plate_34 and Plate_3 (22 + 22 = 44 rows)
    for ptag in ("20250618_P34_MitoLyso", "20250605_P3_Mito"):
        reg = e8_json["module3_tier1_single_cell_ipsc_transport"]["plates"][ptag]["local8d_caliper_matched"]
        for pt in reg["perturbations"]:
            m8_rows.append([
                "Module3_Tier1_CaliperMatched",
                ptag,
                pt["name"],
                f"{pt['category']} ({pt['split']})",
                pt["dose_uM"],
                pt["member_delta_ed_4d_rel_mean"],
                pt["member_delta_ed_4d_rel_sd"],
                pt["mixture_delta_w1_4d_rel"],
                pt["pred_survival_tier1"],
                f"delta_PeriMito={pt['mean_delta_4d'][3]:+.4f}; mix_dED={pt['mixture_delta_ed_4d_rel']:+.4f}",
            ])
    # Module 4 Tier-2 Slot-0 CCCP 6-dose curve + wet-lab WT/R693Q JC-1 shifts (6 + 2 = 8 rows)
    for pt in e8_json["module4_wetlab_cccp_positive_control"]["morphoflow_pre_tier2_zero_shot_cccp_curve"]:
        m8_rows.append([
            "Module4_Tier2_Slot0_CCCP",
            "Pure_Structure_Slot0",
            "CCCP",
            "val_leaderpicker_subcluster",
            round(pt["dose_uM"], 4),
            pt["rescue_frac_vs_nlrp7"],
            pt["delta_PeriMito"],
            pt["pred_survival_ratio"],
            pt["std_PeriMito"],
            "Col6=rescue_frac; Col7=delta_PeriMito; Col8=pred_surv; Col9=std_PeriMito",
        ])
    for geno in ("WT", "R693Q"):
        ws = e8_json["module4_wetlab_cccp_positive_control"]["wetlab_ipsc_cccp_shifts"][geno]
        prim = ws["primary_softmad_shifts_unmatched_fov_equal"]
        m8_rows.append([
            "Module4_WetLab_P5_vs_P6_CCCP",
            "20250605_P5_vs_P6",
            geno,
            "JC1_Acute_Uncoupling",
            "",
            prim["JC1_LogRG"]["delta_med"],
            prim["JC1_Red"]["delta_med"],
            prim["JC1_Green"]["delta_med"],
            prim["JC1_LogRG"]["p_boot"],
            "Col6=JC1_LogRG; Col7=JC1_Red; Col8=JC1_Green; Col9=p_boot",
        ])
    # Module 1 P21 & P22 per-well breakdown (4 + 4 = 8 rows)
    for ptag, ax_col in (("20250613_P21_Calcein", "CalceinAM_med_softmad"), ("20250613_P22_MitoSOX", "MitoSOX_med_softmad")):
        wb = e8_json["module1_multiplate_10plate_audit"][ptag]["well_breakdown"]
        for wname, wd in wb.items():
            m8_rows.append([
                "Module1_MultiWell_Audit",
                ptag,
                wname,
                wd["genotype"],
                "",
                wd["n_cells"],
                wd[ax_col],
                wd["NucArea_med_softmad"],
                wd["n_fov"],
                f"Col6=n_cells; Col7={ax_col}; Col8=NucArea_softmad; Col9=n_fov",
            ])

    sheets = [
        ("README", readme_rows),
        ("SuppTable1_Gates", gates_rows),
        ("Fig2_Tier1_SC", t1_rows),
        ("Fig3_SuppFig1_ODE_UOT", f3_rows),
        ("Fig4_Fig6_Tier2_CrossLin", tier2_rows),
        ("Fig5_Latent_Dose_CKA", f5_rows),
        ("SuppFig2_CKA_MoE_Router", sf2_rows),
        ("SuppFig3_DiT_SetAttn", sf3_rows),
        ("SuppFig4_OOD_SPD_Conformal", sf4_rows),
        ("Fig7_StageA_Top50", s2_rows),
        ("Fig7_FDA25", s2b_rows),
        ("Fig7_Q1_DualModal34", s3_rows),
        ("Fig7_CRISPR_ORF", s4_rows),
        ("Fig8_Endogenous_10Plate", s6_rows),
        ("Fig8_Gate41_Tier1_CCCP", m8_rows),
    ]
    sheet_data_rows = {sname: len(srows) - 1 for sname, srows in sheets if sname != "README"}
    for r in readme_rows[1:]:
        if r and r[0] in sheet_data_rows:
            r[2] = sheet_data_rows[r[0]]
    readme_rows[1][2] = len(readme_rows) - 1
    try:
        import xlsxwriter  # type: ignore
        wb = xlsxwriter.Workbook(str(OUT_XLSX_SOURCE))
        fmt_hdr = wb.add_format({"bold": True, "font_name": "Arial", "font_size": 10, "bg_color": "#E8EEF5", "top": 1, "bottom": 2})
        fmt_norm = wb.add_format({"font_name": "Arial", "font_size": 10})
        fmt_wrap = wb.add_format({"font_name": "Arial", "font_size": 10, "text_wrap": True, "valign": "top"})
        for sname, srows in sheets:
            ws = wb.add_worksheet(sname)
            ws.freeze_panes(1, 0)
            ncols = max((len(r) for r in srows), default=1)
            col_w = [10.0] * ncols
            for r_idx, r in enumerate(srows):
                fmt = fmt_hdr if r_idx == 0 else (fmt_wrap if sname == "README" else fmt_norm)
                for c_idx, raw_v in enumerate(r):
                    v = _coerce_excel_val(raw_v)
                    if v == "":
                        ws.write_blank(r_idx, c_idx, None, fmt)
                    elif isinstance(v, (int, float)):
                        ws.write_number(r_idx, c_idx, v, fmt)
                        col_w[c_idx] = max(col_w[c_idx], min(len(str(v)) + 3.0, 24.0))
                    else:
                        ws.write_string(r_idx, c_idx, str(v), fmt)
                        col_w[c_idx] = max(col_w[c_idx], min(len(str(v)) + 3.0, 56.0 if sname == "README" else 42.0))
            for c_idx, w in enumerate(col_w):
                ws.set_column(c_idx, c_idx, w)
            if sname != "README" and len(srows) > 1:
                ws.autofilter(0, 0, len(srows) - 1, ncols - 1)
        wb.close()
        print(f"[DONE] Saved Nature Communications Source Data workbook (xlsxwriter) to {OUT_XLSX_SOURCE}")
    except ImportError:
        write_ooxml_xlsx(OUT_XLSX_SOURCE, sheets)
        print(f"[DONE] Saved Nature Communications Source Data workbook (OOXML) to {OUT_XLSX_SOURCE}")
    return [(name, len(r) - 1, max(len(x) for x in r)) for name, r in sheets]


def main() -> None:
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser(description="Build Nature Communications LaTeX, Word (.docx), and Source Data (.xlsx) artifacts.")
    parser.add_argument("--docx-mode", choices=("both", "review", "production"), default="both")
    args = parser.parse_args()

    streams, si_tables = build_latex_files()
    if args.docx_mode in ("both", "review"):
        compile_latex_stream_to_epic_docx(
            streams["main_tex"],
            OUT_DOCX_MAIN,
            is_si=False,
            tables_map=MAIN_TABLES,
            header_text="Air-gapped multimodal flow matching in *NLRP7*-mutant iPSCs",
        )
    if args.docx_mode in ("both", "production"):
        compile_latex_stream_to_epic_docx(
            streams["prod_tex"],
            OUT_DOCX_PROD,
            is_si=False,
            tables_map=MAIN_TABLES,
            header_text="Air-gapped multimodal flow matching in *NLRP7*-mutant iPSCs",
        )
    compile_latex_stream_to_epic_docx(
        streams["si_tex"],
        OUT_DOCX_SI,
        is_si=True,
        tables_map=si_tables,
        header_text="Supplementary Information: Air-gapped multimodal flow matching in *NLRP7*-mutant iPSCs",
    )

    exp_script = (
        ROOT / "code" / "paper" / "scripts" / "export_source_data_xlsx.py"
        if (ROOT / "code" / "paper" / "scripts" / "export_source_data_xlsx.py").exists()
        else PAPER_DIR / "scripts" / "export_source_data_xlsx.py"
    )
    spec = importlib.util.spec_from_file_location("export_source_data_xlsx", str(exp_script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    npz_dir = (
        ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data"
        if (ROOT / "code" / "paper" / "figures" / "dl_candidates" / "data").exists()
        else PAPER_DIR / "figures" / "dl_candidates" / "data"
    )
    summary = mod.build_source_data_workbook(
        tbl_dir=TBL_DIR,
        results_dir=RESULTS_DIR,
        npz_dir=npz_dir,
        out_path=OUT_XLSX_SOURCE,
    )
    for name, nrows, ncols in summary:
        print(f"  [XLSX] {name:26s}: {nrows:5d} data rows x {ncols:2d} cols")


if __name__ == "__main__":
    main()
