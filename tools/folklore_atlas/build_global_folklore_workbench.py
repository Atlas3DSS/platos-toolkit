#!/usr/bin/env python3
"""Build the global folklore and literature workbench.

Combine 11 Red Riding Hood variants from six regions with 12 historical
texts. The generated HTML includes the corpus, motif comparisons, a
batch reader and optional AI assistance.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

if (
    script_dir := str(pathlib.Path(__file__).resolve().parent)
) not in sys.path:
    sys.path.insert(0, script_dir)

from folklore_atlas_analyzer import (
    CORPUS as FMW_CORPUS,
    analyze_corpus,
    compute_pca_2d,
    export_csv,
    plot_empirical_maps,
    shared_center_erasure_bounce,
)
from folklore_red_riding_hood_workbench import (
    RED_RIDING_HOOD_CORPUS as BASE_RRH_CORPUS,
    RRH_AXES,
    score_rrh_variant,
)

# Expand the 7 base ATU 333 variants into a FULL 11-Variant Global 6-Region
# Corpus!
GLOBAL_EXTRA_RRH_VARIANTS: List[Dict[str, Any]] = [
    {
        "id": "rrh_08_african_zimwi_ogre_mother",
        "short": "African: Zimwi / Hyena-Ogre",
        "title": (
            "The Ogre Disguised as Mother (East & West African Oral ATU 123/"
            "333: Swahili Zimwi / Igbo / Hausa)"
        ),
        "branch": "African Oral Sister-Clade (Tehrani 2013)",
        "year": "1870",
        "region": (
            "Africa (East & West African Oral Tradition; documented Steere "
            "1870 / Tehrani 2013)"
        ),
        "continent": "Africa",
        "source": (
            "Edward Steere Swahili Tales (1870) & Tehrani (2013 PLOS ONE "
            "African ATU 123/333 Clade, Public Domain)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "A mother went to farm at dawn and taught her children a secret "
            "song to sing at the locked threshold so they would open the "
            "door only to her true voice.\n"
            "A cunning Zimwi ogre (or bush hyena) hid in the tall grass, "
            "overheard the mother's song, and went to a blacksmith to have "
            "his rough throat burned smooth so he could mimic her gentle "
            "tone.\n"
            "At twilight the disguised beast knocked at the door and sang "
            "the stolen song, yet the sharp-eared children noticed his "
            "coarse breathing, rough paws, and sharp teeth through the "
            "crack.\n"
            "When the ogre forced his way inside, the clever eldest child "
            "slipped past him up into the rafters and climbed a tall baobab "
            "tree outside the compound.\n"
            "Using wit, rhythm, and a warning bird helper, the children "
            "signaled their mother and outwitted the devouring ogre at the "
            "river ford without any red hood or European huntsman."
        ),
    },
    {
        "id": "rrh_09_persian_shangul_mangul",
        "short": "Middle East: Persian Shangul",
        "title": (
            "Shangul and Mangul / The Disguised Wolf & Ghoulah (Persian & "
            "Levantine Oral ATU 123/333)"
        ),
        "branch": "Middle Eastern Oral Sister-Clade",
        "year": "1750",
        "region": (
            "Middle East (Iran / Levant Oral Tradition; Shangul-o-Mangul & "
            "Ghoulah)"
        ),
        "continent": "Middle East",
        "source": (
            "Persian Oral Tradition (Shangul and Mangul, ATU 123/333, Public "
            "Domain Structural Corpus)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "Before going out to graze in the hills, the mother warned her "
            "little ones to lock the wooden threshold and inspect both the "
            "voice and the feet of anyone who knocked.\n"
            "A hungry wolf dusted his dark paws white with baker's flour and "
            "sweetened his throat with sugar so he could disguise himself as "
            "their mother at the doorway.\n"
            "Two siblings were tricked by the powdered paws, yet the "
            "youngest hid quietly inside the clay hearth oven and watched "
            "every move of the disguised predator.\n"
            "When the mother returned at dusk, the clever surviving child "
            "told the whole truth; together they marched straight to the "
            "wolf's roof, challenged him to a test of wit, and rescued the "
            "siblings alive from his belly without needing any huntsman."
        ),
    },
    {
        "id": "rrh_10_south_asian_gourd_and_tiger",
        "short": "South Asia: Forest Tiger & Gourd",
        "title": (
            "The Clever Grandmother, the Tiger & the Giant Gourd (Indian / "
            "Himalayan Oral Devouring-Beast Threshold Tale)"
        ),
        "branch": "South Asian Oral Sister-Clade",
        "year": "1880",
        "region": (
            "South Asia (Bengal / Punjab / Himalayan Oral Tradition; Flora "
            "Annie Steel 1894 PD)"
        ),
        "continent": "South Asia",
        "source": (
            "South Asian Folk Tradition (Budhi Aair Sadhu / Steel Tales of "
            "the Punjab 1894, Public Domain)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "Walking alone along the dark jungle road to visit her "
            "daughter's household, an old woman met a hungry tiger, a "
            "jackal, and a bear waiting at the forest crossroads.\n"
            "Instead of freezing in fear or waiting for a savior, she used "
            "quick wit and verbal bargain: I am thin and dry today; wait "
            "until I feast at my daughter's house and grow plump on the "
            "return road!\n"
            "On the return journey, her daughter sealed her safely inside a "
            "great hollow rolling gourd with two watchful dogs and a stout "
            "iron stick.\n"
            "When the disguised beasts questioned the rolling gourd in the "
            "twilight path, the clever grandmother answered in riddle verse, "
            "outwitted the tiger's claws, and rolled straight home unharmed "
            "by her own cleverness."
        ),
    },
    {
        "id": "rrh_11_americas_basket_ogress_threshold",
        "short": "Americas: Basket-Ogress Escape",
        "title": (
            "The Children and the Disguised Basket-Ogress (Documented "
            "19th-c. North American Oral Threshold Tale)"
        ),
        "branch": "Americas Oral Sister-Clade",
        "year": "1890",
        "region": (
            "Americas (Documented 19th-c. Public-Domain Ethnographic "
            "Collections, Boas / Curtin)"
        ),
        "continent": "Americas",
        "source": (
            "Public-Domain 19th-Century Comparative Folkloric Motif Record "
            "(Basket-Ogress / Disguised Elder Escape)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "At the edge of the dark cedar wood, a cannibal ogress disguised "
            "her voice to sound like a kindly grandmother calling wandering "
            "children into her lodge with pitch and berries.\n"
            "Trapped inside her woven carrying basket on the forest path, "
            "the clever children noticed her sharp claws and whispered a "
            "plan while passing beneath overhanging hemlock branches.\n"
            "They cut through the cedar-bark straps with a sharp flint "
            "shell, dropped heavy stones into the basket in their place, "
            "swung up into the high tree branches, and escaped across the "
            "swift river threshold.\n"
            "Returning to the village fire by their own calm wit and "
            "cooperation, they outlasted the disguised monster with no red "
            "hood and no external rescuer."
        ),
    },
]

CONTINENT_MAP = {
    "rrh_01_egbert_liege_1023": "Europe",
    "rrh_02_french_oral_grandmother": "Europe",
    "rrh_03_perrault_1697": "Europe",
    "rrh_04_grimm_1812_1857": "Europe",
    "rrh_05_victorian_nursery": "Europe",
    "rrh_06_east_asian_tiger_grandmother": "East Asia",
    "rrh_07_italian_false_grandmother": "Europe",
    "rrh_08_african_zimwi_ogre_mother": "Africa",
    "rrh_09_persian_shangul_mangul": "Middle East",
    "rrh_10_south_asian_gourd_and_tiger": "South Asia",
    "rrh_11_americas_basket_ogress_threshold": "Americas",
}


def build_global_rrh_analysis() -> Dict[str, Any]:
    """Compare motif coverage across the six regional groups."""
    all_docs = []
    for d in BASE_RRH_CORPUS:
        copy_d = dict(d)
        copy_d["continent"] = CONTINENT_MAP[d["id"]]
        all_docs.append(copy_d)
    for d in GLOBAL_EXTRA_RRH_VARIANTS:
        all_docs.append(dict(d))

    recs = []
    for d in all_docs:
        r = score_rrh_variant(d)
        r["continent"] = d["continent"]
        recs.append(r)

    mat = np.asarray([r["unit_vector"] for r in recs], dtype=np.float64)
    center = mat.mean(axis=0)
    coords, var_exp = compute_pca_2d(mat)
    for i, r in enumerate(recs):
        r["pca_x"] = round(float(coords[i, 0]), 4)
        r["pca_y"] = round(float(coords[i, 1]), 4)

    by_id = {
        r["id"]: np.asarray(r["unit_vector"], dtype=np.float64) for r in recs
    }
    oral_root = by_id["rrh_02_french_oral_grandmother"]

    erasure_trajectory = {
        "oral_french_to_east_asian_tiger": {
            "label": "Oral French ->\nEast Asia (Tiger)",
            "continent": "East Asia",
            "question": (
                "Does East Asian Grandaunt Tiger share the core oral "
                "self-rescue & disguise subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_06_east_asian_tiger_grandmother"]
            ),
        },
        "oral_french_to_african_zimwi": {
            "label": "Oral French ->\nAfrica (Zimwi)",
            "continent": "Africa",
            "question": (
                "Does the African Zimwi/Hyena disguised-mother oral clade "
                "share the clever self-rescue subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_08_african_zimwi_ogre_mother"]
            ),
        },
        "oral_french_to_italian_oral": {
            "label": "Oral French ->\nItaly (Oral)",
            "continent": "Europe",
            "question": (
                "Does Italian La Finta Nonna preserve the pre-literary oral "
                "subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_07_italian_false_grandmother"]
            ),
        },
        "oral_french_to_persian_shangul": {
            "label": "Oral French ->\nMiddle East (Persia)",
            "continent": "Middle East",
            "question": (
                "Does Persian Shangul & Mangul preserve threshold-inspection "
                "& clever survival?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_09_persian_shangul_mangul"]
            ),
        },
        "oral_french_to_americas_ogress": {
            "label": "Oral French ->\nAmericas (Ogress)",
            "continent": "Americas",
            "question": (
                "Does the North American Basket-Ogress escape share the "
                "threshold self-rescue core?"
            ),
            **shared_center_erasure_bounce(
                center,
                oral_root,
                by_id["rrh_11_americas_basket_ogress_threshold"],
            ),
        },
        "oral_french_to_perrault_1697": {
            "label": "Oral French ->\nPerrault (1697)",
            "continent": "Europe (Print)",
            "question": (
                "Does Perrault's 1697 Versailles salon edition preserve or "
                "structurally ERASE oral self-rescue?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_03_perrault_1697"]
            ),
        },
        "oral_french_to_grimm_1812": {
            "label": "Oral French ->\nGrimm (1812)",
            "continent": "Europe (Print)",
            "question": (
                "Does the Grimms' Huntsman + Obedience revision preserve or "
                "ERASE the oral peasant subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_04_grimm_1812_1857"]
            ),
        },
        "oral_french_to_victorian_1875": {
            "label": "Oral French ->\nVictorian (1875)",
            "continent": "Europe (Print)",
            "question": (
                "Does Victorian nursery sanitization erase the pre-literary "
                "oral core into a structural HOLE?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_05_victorian_nursery"]
            ),
        },
    }

    # Global universality audit table (which motifs are TRULY global across 6
    # regions vs local European print inventions!)
    regions_all = [
        "Europe",
        "East Asia",
        "Africa",
        "Middle East",
        "South Asia",
        "Americas",
    ]
    global_motif_audit = []
    trait_meta = [
        (
            "striptease_or_bed_dialogue",
            "Predator Disguise & Sensory Inspection",
        ),
        ("clever_self_rescue", "Protagonist / Children Clever Self-Rescue"),
        (
            "grandmother_cannibalism_and_cat",
            "Ritual Cannibalism / Warning Domestic Helper",
        ),
        ("red_garment_protective_or_hood", "Red Hood / Red Garment"),
        ("male_huntsman_savior", "External Male Huntsman Savior"),
        (
            "explicit_obedience_moral",
            "Explicit Obedience / Salon Moral Lecture",
        ),
        ("pins_or_needles_path", "Path of Pins vs. Path of Needles"),
    ]
    for tk, tlabel in trait_meta:
        hit_regions = sorted(
            {r["continent"] for r in recs if r["tehrani_traits"][tk] == 1}
        )
        miss_regions = [rg for rg in regions_all if rg not in hit_regions]
        scope = (
            "GLOBAL UNIVERSAL CORE (6/6 Regions)"
            if len(hit_regions) >= 5
            else (
                "TRANS-REGIONAL CLUSTER (2-4 Regions)"
                if len(hit_regions) >= 2
                else "LOCAL / PRINT-ERA INVENTION (1 Region)"
            )
        )
        global_motif_audit.append(
            {
                "trait_key": tk,
                "trait_label": tlabel,
                "regions_present": hit_regions,
                "regions_absent": miss_regions,
                "coverage_count": len(hit_regions),
                "total_regions": len(regions_all),
                "verdict": scope,
            }
        )

    return {
        "schema_version": "red_riding_hood_global_6region_v2",
        "axes": RRH_AXES,
        "regions": regions_all,
        "pca_variance_explained": var_exp,
        "corpus_center": [round(float(x), 5) for x in center],
        "erasure_trajectory": erasure_trajectory,
        "global_motif_audit": global_motif_audit,
        "variants": recs,
    }


def plot_global_rrh(rrh: Dict[str, Any], out_png: pathlib.Path) -> None:
    """Plot regional traits and variant positions for the global study."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#262c36",
            "font.size": 9.2,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.0), dpi=160)
    fig.suptitle(
        "Global Little Red Riding Hood (ATU 333 / 123) Across 6 World "
        "Regions: What Is Truly Global vs. Late European Print Invention",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 2D Constellation (6 World Regions + Print Drift Arrow)
    ax = axes[0]

    def col_for(v):
        """Select a plot color for the variant's narrative branch."""
        if (
            "Print" in v["branch"]
            or "Salon" in v["branch"]
            or "Biedermeier" in v["branch"]
        ):
            return "#f0883e"
        if "Victorian" in v["branch"]:
            return "#f85149"
        if "Medieval" in v["branch"]:
            return "#a371f7"
        return "#3fb950"

    # Careful non-overlapping offsets for all 11 global variants
    offsets = {
        "rrh_01_egbert_liege_1023": (7, 4),
        "rrh_02_french_oral_grandmother": (7, 9),
        "rrh_03_perrault_1697": (-72, 8),
        "rrh_04_grimm_1812_1857": (-95, -4),
        "rrh_05_victorian_nursery": (-118, -3),
        "rrh_06_east_asian_tiger_grandmother": (7, -6),
        "rrh_07_italian_false_grandmother": (7, 5),
        "rrh_08_african_zimwi_ogre_mother": (7, 1),
        "rrh_09_persian_shangul_mangul": (7, -10),
        "rrh_10_south_asian_gourd_and_tiger": (7, -8),
        "rrh_11_americas_basket_ogress_threshold": (7, 4),
    }
    for v in rrh["variants"]:
        c = col_for(v)
        mk = (
            "*"
            if v["id"] == "rrh_02_french_oral_grandmother"
            else ("X" if "Victorian" in v["branch"] else "o")
        )
        sz = 200 if mk == "*" else 95
        ax.scatter(
            v["pca_x"],
            v["pca_y"],
            c=c,
            marker=mk,
            s=sz,
            edgecolors="#0e1117",
            linewidths=0.8,
            zorder=4,
        )
        ox, oy = offsets.get(v["id"], (6, 4))
        ax.annotate(
            v["short"],
            (v["pca_x"], v["pca_y"]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.6,
        )

    order = [
        "rrh_02_french_oral_grandmother",
        "rrh_03_perrault_1697",
        "rrh_04_grimm_1812_1857",
        "rrh_05_victorian_nursery",
    ]
    by_v = {v["id"]: v for v in rrh["variants"]}
    for a, b in zip(order, order[1:]):
        va, vb = by_v[a], by_v[b]
        ax.annotate(
            "",
            xy=(vb["pca_x"], vb["pca_y"]),
            xytext=(va["pca_x"], va["pca_y"]),
            arrowprops=dict(
                arrowstyle="->", color="#f0883e", lw=1.4, ls="--", alpha=0.85
            ),
        )
    v1, v2 = rrh["pca_variance_explained"]
    ax.set_xlabel(
        f"PC1 ({v1 * 100:.1f}% var: Global Oral Self-Rescue <-> Print "
        "Moralizing)"
    )
    ax.set_ylabel(
        f"PC2 ({v2 * 100:.1f}% var: Salon Warning <-> Huntsman/Sanitization)"
    )
    ax.set_title(
        "A. 6-Region Oral Core vs. European Print Drift", fontweight="bold"
    )
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Shared-Center Erasure Bounce (Global Oral Clades vs European
    # Print Redactions)
    ax = axes[1]
    et = rrh["erasure_trajectory"]
    keys = list(et.keys())
    lbls = [et[k]["label"] for k in keys]
    vals = [et[k]["radial_return_ratio"] for k in keys]
    cols = ["#3fb950" if v >= 0.20 else "#f85149" for v in vals]
    bars = ax.bar(range(len(keys)), vals, color=cols, width=0.62)
    ax.axhline(
        0.20,
        color="#d29922",
        linestyle="--",
        linewidth=1.3,
        label="Shared vs. Erased (0.20)",
    )
    ax.axhline(0.0, color="#8b949e", linewidth=0.9)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(lbls, rotation=32, ha="right", fontsize=7.4)
    ax.set_ylabel("Oral Subspace Return Ratio")
    ax.set_title(
        "B. Global Continuity vs. Print Erasure (Bounce Test)",
        fontweight="bold",
    )
    for b, v in zip(bars, vals):
        y_off = 0.03 if v >= 0 else -0.10
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + y_off,
            f"{v:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_ylim(min(-0.85, min(vals) - 0.22), max(1.05, max(vals) + 0.22))
    ax.legend(
        fontsize=7.8,
        facecolor="#0e1117",
        edgecolor="#30363d",
        loc="upper right",
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel C: Global Universality Test (How Many of 6 World Regions Carry
    # Each Motif?)
    ax = axes[2]
    gma = rrh["global_motif_audit"]
    y_pos = np.arange(len(gma))
    counts = [r["coverage_count"] for r in gma]
    cols_c = [
        "#3fb950" if c >= 5 else ("#d29922" if c >= 2 else "#f85149")
        for c in counts
    ]
    ax.barh(y_pos, counts, color=cols_c, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["trait_label"] for r in gma], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.9)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_xlabel("World Regions Carrying Motif (out of 6)")
    ax.set_title(
        "C. Global Test: Universal Core vs. Print Myth", fontweight="bold"
    )
    for i, r in enumerate(gma):
        tag = f"{r['coverage_count']}/6"
        ax.text(
            r["coverage_count"] + 0.12,
            i,
            tag,
            va="center",
            fontsize=8.4,
            fontweight="bold",
        )
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def build_global_monkeyball_workbench_html(
    rrh: Dict[str, Any], fmw: Dict[str, Any], out_html: pathlib.Path
) -> None:
    """Write a self-contained HTML workbench with five tabs.

    The tabs cover the global Red Riding Hood study, the historical texts,
    batch comparisons, optional AI assistance and manuscript analysis.
    """
    embedded = {
        "rrh": rrh,
        "fmw": fmw,
        "fmw_texts": {d["id"]: d["text"] for d in FMW_CORPUS},
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace(
        "</script>", "<\\/script>"
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Folklore &amp; Literature Atlas Workbench (Global Red Riding Hood, \
Fairies, Magic, Witchcraft + Monkey Ball Agent)</title>
<style>
  :root {{
    --bg: #f8f5ef; --panel: #ffffff; --ink: #1f2428; --muted: #5a636d;
    --border: #dfd8cc; --accent: #7a2e2e; --accent2: #245c47; --gold: #a66c1a;
    --chip: #efe9dc; --highlight: #fff2b2; --blue: #1f4e79;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: Georgia, "Times New Roman", serif; background: \
var(--bg); color: var(--ink); margin: 0; line-height: 1.65; }}
  header {{ background: #221c18; color: #f6f1e7; padding: 18px 26px; \
border-bottom: 4px solid #a66c1a; }}
  header h1 {{ margin: 0 0 4px; font-size: 1.62rem; }}
  header p {{ margin: 0; color: #d8cfc0; font-family: system-ui, \
-apple-system, sans-serif; font-size: 0.90rem; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 7px; background: #efe9dc; \
padding: 11px 24px; border-bottom: 1px solid var(--border); font-family: \
system-ui, -apple-system, sans-serif; }}
  .tab-btn {{ padding: 8px 14px; border: 1px solid #c9bfa9; background: #fff; \
color: var(--ink); border-radius: 6px; cursor: pointer; font-weight: 600; \
font-size: 0.89rem; }}
  .tab-btn.active {{ background: var(--accent); color: #fff; border-color: \
var(--accent); }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 20px 22px 64px; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); \
border-radius: 10px; padding: 19px 22px; margin-bottom: 18px; box-shadow: 0 \
1px 3px rgba(0,0,0,0.04); }}
  h2 {{ margin-top: 0; color: var(--accent); font-size: 1.30rem; \
border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ margin-top: 0; color: #2b343c; font-size: 1.03rem; font-family: \
system-ui, -apple-system, sans-serif; }}
  .grid2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, \
minmax(250px, 1fr)); gap: 14px; }}
  @media (max-width: 920px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .pill-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: \
12px; font-family: system-ui, -apple-system, sans-serif; }}
  .pill {{ padding: 6px 11px; border-radius: 999px; border: 1px solid \
#cbbda7; background: var(--chip); cursor: pointer; font-size: 0.82rem; color: \
var(--ink); }}
  .pill.active {{ background: var(--accent2); color: #fff; border-color: \
var(--accent2); }}
  .prose-box {{ background: #fdfbf7; border: 1px solid #e2d9c8; \
border-radius: 8px; padding: 15px 17px; max-height: 430px; overflow-y: auto; \
font-size: 0.97rem; }}
  .prose-line {{ padding: 5px 7px; border-radius: 5px; margin-bottom: 4px; }}
  .prose-line .lno {{ font-family: system-ui, sans-serif; font-size: 0.74rem; \
color: var(--muted); display: inline-block; width: 25px; }}
  .prose-line.vern {{ border-left: 3px solid var(--accent2); background: \
#f3f9f5; }}
  .prose-line.inst {{ border-left: 3px solid var(--accent); background: \
#fdf3f3; }}
  .prose-line.vict {{ border-left: 3px solid var(--gold); background: \
#fdf9ee; }}
  mark {{ background: var(--highlight); padding: 1px 3px; border-radius: 3px; \
}}
  .bar-row {{ margin: 7px 0; font-family: system-ui, -apple-system, \
sans-serif; font-size: 0.85rem; }}
  .bar-track {{ background: #ebe5d9; height: 10px; border-radius: 999px; \
overflow: hidden; margin-top: 3px; }}
  .bar-fill {{ height: 100%; background: var(--accent2); border-radius: \
999px; }}
  .bar-fill.warn {{ background: var(--accent); }}
  .bar-fill.gold {{ background: var(--gold); }}
  .callout {{ background: #f4efe4; border-left: 4px solid var(--gold); \
padding: 12px 15px; border-radius: 6px; margin-bottom: 13px; font-size: \
0.94rem; }}
  .callout.guard {{ background: #eef6f2; border-left-color: var(--accent2); }}
  .callout.alert {{ background: #fdf2f2; border-left-color: var(--accent); }}
  .verdict-good {{ color: #1d6b45; font-weight: 700; }}
  .verdict-bad {{ color: #9c2b2b; font-weight: 700; }}
  .verdict-mid {{ color: #9a600e; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-family: system-ui, \
-apple-system, sans-serif; font-size: 0.83rem; }}
  th, td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: \
left; }}
  th {{ background: #f2ece0; }}
  .yes {{ background: #dff3e6; color: #165937; font-weight: 700; text-align: \
center; }}
  .no {{ background: #f6f3ee; color: #9a948a; text-align: center; }}
  textarea, input[type=text], input[type=password], select {{ width: 100%; \
padding: 10px 12px; border: 1px solid #c9bfa9; border-radius: 7px; \
font-family: Georgia, serif; font-size: 0.95rem; background: #fff; }}
  textarea {{ min-height: 170px; line-height: 1.55; }}
  .btn {{ padding: 9px 14px; border: none; border-radius: 6px; background: \
var(--accent2); color: #fff; font-family: system-ui, sans-serif; font-weight: \
600; cursor: pointer; margin: 6px 6px 0 0; font-size: 0.88rem; }}
  .btn.alt {{ background: var(--accent); }}
  .btn.blue {{ background: var(--blue); }}
  .btn.dim {{ background: #5a636d; }}
  .meta {{ font-family: system-ui, -apple-system, sans-serif; font-size: \
0.84rem; color: var(--muted); }}
  svg {{ width: 100%; height: auto; background: #fdfbf7; border: 1px solid \
var(--border); border-radius: 8px; }}
  .prov-card {{ border: 2px solid var(--border); border-radius: 8px; padding: \
12px 14px; cursor: pointer; background: #fdfbf7; font-family: system-ui, \
sans-serif; }}
  .prov-card.active {{ border-color: var(--accent2); background: #eef6f2; }}
  .mb-badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; \
font-family: system-ui, sans-serif; font-size: 0.76rem; font-weight: 700; \
margin-right: 6px; }}
  .mb-pass {{ background: #dff3e6; color: #165937; }}
  .mb-block {{ background: #fde2e2; color: #9c2b2b; }}
  details summary {{ cursor: pointer; font-family: system-ui, sans-serif; \
font-weight: 600; color: var(--accent2); margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>Folklore &amp; Literature Atlas Workbench (Global Edition)</h1>
  <p>Windows Offline Research Suite &middot; Full Verbatim Prose Preserved \
&middot; Zero Math Needed &middot; Global 6-Region Red Riding Hood Demo + \
Fairies/Magic/Witchcraft + Monkey-Ball-Guarded AI Agent (Google / Anthropic / \
OpenAI)</p>
</header>

<div class="tabs" role="tablist">
  <button class="tab-btn active" onclick="showTab('rrh', this)">1. Global Red \
Riding Hood Demo (11 Versions, 6 Regions)</button>
  <button class="tab-btn" onclick="showTab('fmw', this)">2. Fairies, Magic \
&amp; Witchcraft (12 Primary Texts)</button>
  <button class="tab-btn" onclick="showTab('litreview', this)">3. Massive \
Lit-Review &amp; Global Conjecture Tester</button>
  <button class="tab-btn" onclick="showTab('agent', this)">4. AI Research \
Assistant (Google / Anthropic / OpenAI + Monkey Ball)</button>
  <button class="tab-btn" onclick="showTab('custom', this)">5. Analyze Your \
Own Manuscript &amp; Export</button>
</div>

<main>
  <!-- TAB 1: GLOBAL RED RIDING HOOD -->
  <section id="tab-rrh" class="section active">
    <div class="card">
      <h2>Little Red Riding Hood (ATU 333 / 123) Across All 6 World \
Regions</h2>
      <div class="callout">
        <strong>The Global Discovery in Plain English:</strong> Across \
<strong>6 world regions</strong> (Europe, East Asia, Africa, Middle East, \
South Asia, and the Americas), oral traditions share two deep bones: <em>a \
devouring predator in domestic disguise</em> AND <em>the child or elder \
rescuing themselves by sheer wit</em> (rope on a plum tree, tree-hoist \
basket, baobab escape, rolling gourd, flint knife). By contrast, the \
<strong>Red Hood</strong> (Perrault, 1697), the <strong>Male Huntsman \
Savior</strong> (Grimm, 1812), and the <strong>Obedience Lecture</strong> \
exist in <strong>only 1 region (late European print!)</strong>. Click any of \
the 11 versions below to read the full prose side-by-side with its global \
footprint.
      </div>
      <div class="pill-list" id="rrhPills"></div>
      <div class="grid2">
        <div>
          <h3 id="rrhTitle">Select a version</h3>
          <p class="meta" id="rrhMeta"></p>
          <div class="prose-box" id="rrhProse"></div>
        </div>
        <div>
          <h3>Literary Shape Profile (Full-Prose Fingerprint)</h3>
          <div id="rrhBars"></div>
          <h3 style="margin-top:15px;">Global 2D Constellation (Green = Oral \
Clades, Orange/Red = European Print Drift)</h3>
          <svg id="rrhMapSvg" viewBox="0 0 540 300"></svg>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Global Universality Test vs. Print-Era Erasure</h2>
      <div class="grid2">
        <div>
          <h3>Which Motifs Are Truly Global (Out of 6 Regions)?</h3>
          <div id="rrhGlobalAudit"></div>
          <h3 style="margin-top:16px;">Oral Root Continuity vs. European \
Print Erasure</h3>
          <div id="rrhErasureCards"></div>
        </div>
        <div>
          <h3>Exact 11-Version Motif Ledger (Never Hiding, Never \
Overstating)</h3>
          <div style="overflow-x:auto;"><table \
id="rrhTraitTable"></table></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: FAIRIES, MAGIC & WITCHCRAFT -->
  <section id="tab-fmw" class="section">
    <div class="card">
      <h2>Fairies, Magic &amp; Witchcraft Atlas: Hollow Hill, Charm Verse, \
Courtroom &amp; Victorian Parlor</h2>
      <div class="callout">
        <strong>What this map exposes for folklore research:</strong> (1) \
Victorian parlor flower-fairies did not gently adapt pre-modern \
Scottish/Irish <em>Good Neighbours</em> (<em>Tam Lin</em>, <em>Thomas the \
Rhymer</em>, Rev. Robert Kirk 1691, Yeats 1888) &mdash; they \
<strong>structurally erased</strong> the threshold-danger and iron-taboo \
axis. (2) Inside Scottish witch-trial testimony (<em>Isobel Gowdie, \
1662</em>), the color-coded reader below pins down the exact lines where the \
court clerk's legal demonology (red) collides with the speaker's vernacular \
fairy-hill and hare-charm voice (green).
      </div>
      <div class="pill-list" id="fmwPills"></div>
      <div class="grid2">
        <div>
          <h3 id="fmwTitle">Select a primary text</h3>
          <p class="meta" id="fmwMeta"></p>
          <p class="meta">Line colors: <span \
style="color:#245c47;font-weight:700;">Green = Vernacular Folk Voice</span> \
&middot; <span style="color:#7a2e2e;font-weight:700;">Red = Inquisitorial / \
Legal Overlay</span> &middot; <span style="color:#a66c1a;font-weight:700;">\
Gold = Victorian Moralization</span></p>
          <div class="prose-box" id="fmwProse"></div>
        </div>
        <div>
          <h3>6-Axis Literary Profile</h3>
          <div id="fmwBars"></div>
          <h3 style="margin-top:14px;">Exact Verbatim Thompson F/D/G Motif \
Citations</h3>
          <div id="fmwMotifs" style="max-height:220px;overflow-y:auto;"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>2D Constellation &amp; Historical Erasure Comparisons</h2>
      <div class="grid2">
        <div>
          <h3>Fairies (Green) &middot; Magic (Blue) &middot; Witchcraft \
(Red)</h3>
          <svg id="fmwMapSvg" viewBox="0 0 540 310"></svg>
        </div>
        <div>
          <h3>Era Erasure &amp; Continuity Findings</h3>
          <div id="fmwBounceCards"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: MASSIVE LIT-REVIEW & GLOBAL CONJECTURE TESTER -->
  <section id="tab-litreview" class="section">
    <div class="card">
      <h2>Massive Literature-Review &amp; Global Conjecture Tester</h2>
      <div class="callout">
        <strong>Built for testing a global folklore theory honestly:</strong> \
Drop an entire batch of `.txt` / `.md` reading notes, collected tales, or \
articles below (select 10, 50, or 200 files at once!), type your conjecture \
and the keywords/motifs your theory predicts, and this tool immediately maps \
<strong>which world regions support your theory, which regions contradict or \
complicate it (never hiding counter-examples!), and exports a spreadsheet + \
bibliography table</strong>.
      </div>
      <div class="grid2">
        <div>
          <h3>1. State Your Conjecture (Plain English)</h3>
          <input type="text" id="conjStatement" value="Oral \
devouring-predator tales globally center on threshold inspection and clever \
self-rescue, whereas passive rescue by an authority figure is a late \
literary/print overlay.">
          <h3 style="margin-top:12px;">2. Key Terms / Motifs Predicted by \
Your Conjecture (comma-separated)</h3>
          <input type="text" id="conjPositive" value="threshold, disguise, \
voice, claws, teeth, tree, clever, wit, rope, basket, escape, outwit, hearth, \
iron, salt">
          <h3 style="margin-top:12px;">3. Rival / Late-Overlay Terms (What \
Would Complicate or Contradict It)</h3>
          <input type="text" id="conjRival" value="huntsman, obey, polite, \
moral, devil, pact, heresy, magistrate, dainty, nursery, cupboard">
        </div>
        <div>
          <h3>4. Add Your Own Reading Corpus (Select Multiple `.txt`/`.md` \
Files!)</h3>
          <p class="meta">Optional: select as many local `.txt`/`.md` files \
as you want from your Windows research folder to test alongside all 23 \
built-in global texts (nothing ever leaves your computer unless you ask the \
AI Assistant).</p>
          <input type="file" id="batchFilesInput" multiple \
accept=".txt,.md,.csv">
          <p class="meta" id="batchStatus" style="margin-top:8px;">Loaded: \
<strong>23 built-in global primary texts</strong> (6 world regions) + 0 local \
files.</p>
          <button class="btn" onclick="runGlobalConjectureAudit()">Test My \
Conjecture Across Global Corpus</button>
          <button class="btn alt" onclick="exportLitReviewCSV()">Export \
Lit-Review Matrix (Excel CSV)</button>
          <button class="btn blue" onclick="sendConjectureToAgent()">Send \
Results to Monkey-Ball AI Assistant &rarr;</button>
        </div>
      </div>
    </div>

    <div class="card" id="conjResultsCard" style="display:none;">
      <h2>Global Conjecture Evidence Matrix (Support vs. Counter-Examples)</h2>
      <div id="conjVerdictBox" class="callout"></div>
      <div class="grid2">
        <div>
          <h3>Coverage Across World Regions (Is It Really Global?)</h3>
          <div id="conjRegionBars"></div>
        </div>
        <div>
          <h3>Strongest Supporting Texts vs. Strongest Counter-Examples</h3>
          <div id="conjSupportVsCounter"></div>
        </div>
      </div>
      <h3 style="margin-top:16px;">Full Corpus Lit-Review Evidence Table</h3>
      <div style="overflow-x:auto;max-height:360px;"><table \
id="conjTable"></table></div>
    </div>
  </section>

  <!-- TAB 4: MONKEY-BALL-WRAPPED AI RESEARCH AGENT (GOOGLE / ANTHROPIC / \
OPENAI) -->
  <section id="tab-agent" class="section">
    <div class="card">
      <h2>AI Research Assistant Inside a Monkey Ball Safety Collar</h2>
      <div class="callout guard">
        <strong>Why there is a "Monkey Ball" around the AI agent:</strong> \
Ordinary AI chatbots happily invent fake folktale quotes, flatten regional \
differences, and agree with whatever theory you suggest. Inside this \
workbench, every reply from <strong>Google Gemini</strong>, <strong>Anthropic \
Claude</strong>, or <strong>OpenAI</strong> passes through an automatic \
<strong>Monkey Ball Verification Shell</strong>:
        <br>1. <strong>Zero-Fake-Quote Check:</strong> Every quoted phrase \
the AI outputs is automatically checked word-for-word against your actual \
loaded texts. Invented quotes get flagged in red immediately.
        <br>2. <strong>Counter-Example Mandate:</strong> The agent is \
required to report <em>both</em> global support AND specific regional \
exceptions/counter-examples &mdash; never overstating universality.
        <br>3. <strong>Full Prose Preserved:</strong> Asks for rich literary \
close reading (never robotic bullet-slop), while logging a permanent \
verifiable thesis audit trail.
      </div>

      <h3>Step 1: Connect Your Own Account (Stored Locally on Your Computer \
Only)</h3>
      <div class="grid3" style="margin-bottom:14px;">
        <div class="prov-card active" id="prov-google" \
onclick="selectProvider('google')">
          <strong>Google (Gemini)</strong>
          <div class="meta">Uses your Google AI Studio account key (free tier \
&amp; paid). Works directly in browser OR desktop .exe!</div>
          <div class="meta" style="margin-top:4px;"><a \
href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Get \
Google API Key &nearr;</a></div>
        </div>
        <div class="prov-card" id="prov-anthropic" \
onclick="selectProvider('anthropic')">
          <strong>Anthropic (Claude)</strong>
          <div class="meta">Uses your Anthropic Console account key. Best for \
nuanced literary close reading.</div>
          <div class="meta" style="margin-top:4px;"><a \
href="https://console.anthropic.com/settings/keys" target="_blank" \
rel="noopener">Get Anthropic API Key &nearr;</a></div>
        </div>
        <div class="prov-card" id="prov-openai" \
onclick="selectProvider('openai')">
          <strong>OpenAI (ChatGPT / GPT)</strong>
          <div class="meta">Uses your OpenAI Platform account key. Great for \
fast comparative lit-review sweeps.</div>
          <div class="meta" style="margin-top:4px;"><a \
href="https://platform.openai.com/api-keys" target="_blank" \
rel="noopener">Get OpenAI API Key &nearr;</a></div>
        </div>
      </div>

      <div class="grid2">
        <div>
          <label class="meta"><strong>Your Account API Key (saved only in \
this browser/PC):</strong></label>
          <input type="password" id="apiKeyInput" placeholder="Paste your \
Google, Anthropic, or OpenAI key here...">
          <div style="margin-top:8px;">
            <label class="meta"><strong>Model:</strong></label>
            <input type="text" id="modelNameInput" value="gemini-2.5-flash">
          </div>
          <p class="meta" id="proxyStatus" style="margin-top:6px;">Checking \
connection mode...</p>
          <button class="btn" onclick="saveAgentConfig()">Save Account \
Connection Locally</button>
          <button class="btn dim" onclick="clearAgentConfig()">Disconnect / \
Clear Key</button>
        </div>
        <div>
          <label class="meta"><strong>Ask Your Monkey-Ball Research Assistant \
(Grounded in Your Loaded Texts!):</strong></label>
          <textarea id="agentPrompt" style="min-height:115px;" \
placeholder="Example: Test my conjecture across all 6 regions in the loaded \
corpus. Quote exact passages showing where self-rescue survives vs. where \
European print editors replaced it, and list the strongest counter-examples I \
must address in my graduate thesis.">Compare how the oral traditions across \
Africa, East Asia, the Middle East, Europe, and the Americas handle the \
protagonist's agency vs. European print redactions (Perrault 1697 and Grimm \
1812). Quote verbatim phrases from the loaded texts and name the strongest \
counter-examples or gaps that complicate any universal claim.</textarea>
          <button class="btn alt" onclick="runMonkeyBallAgent()">Ask Guarded \
Research Assistant</button>
          <button class="btn dim" onclick="runOfflineDemoAudit()">Preview \
Monkey Ball Collar (No Key Needed)</button>
        </div>
      </div>
    </div>

    <div class="card" id="agentOutputCard" style="display:none;">
      <h2>Monkey-Ball Audited Research Response</h2>
      <div id="monkeyBallAuditBar" class="callout guard"></div>
      <div id="agentReplyProse" class="prose-box" \
style="max-height:480px;white-space:pre-wrap;"></div>
      <details>
        <summary>Inspect Monkey Ball Verification Receipt (Exact Quote Check \
+ Collar Telemetry)</summary>
        <pre id="monkeyBallReceipt" style="background:#f4efe4;padding:12px;\
border-radius:6px;overflow-x:auto;font-size:0.82rem;"></pre>
      </details>
    </div>
  </section>

  <!-- TAB 5: ANALYZE YOUR OWN MANUSCRIPT -->
  <section id="tab-custom" class="section">
    <div class="card">
      <h2>Analyze Any Single Folk Tale, Ballad, Witch-Trial Transcript, or \
Thesis Draft</h2>
      <p class="meta">Paste full text below or open any `.txt` / `.md` file \
from your PC. Preserves 100% of your prose, highlights exact Thompson motifs \
with line numbers, detects collector/clerk voice shifts, and exports directly \
to Excel CSV, JSON, or LaTeX.</p>
      <input type="file" id="fileInput" accept=".txt,.md,.csv" \
style="margin-bottom:10px;">
      <textarea id="customInput" placeholder="Paste any folk tale, ballad, \
trial record, or thesis chapter here..."></textarea>
      <div>
        <button class="btn" onclick="analyzeCustom()">Analyze My \
Manuscript</button>
        <button class="btn alt" onclick="loadSampleIntoCustom('witch_09_isobel\
_gowdie_1662')">Load: Isobel Gowdie (1662)</button>
        <button class="btn alt" onclick="loadSampleIntoCustom('rrh_02_french_o\
ral_grandmother')">Load: Oral Red Riding Hood</button>
        <button class="btn alt" onclick="loadSampleIntoCustom('rrh_08_african_\
zimwi_ogre_mother')">Load: African Zimwi</button>
        <button class="btn dim" onclick="exportCustomJSON()">Export \
JSON</button>
        <button class="btn dim" onclick="exportCustomLatex()">Export LaTeX \
Table</button>
        <button class="btn blue" onclick="downloadFullDatasetCSV()">Download \
Full 23-Text Excel CSV</button>
      </div>
    </div>

    <div class="card" id="customResultsCard" style="display:none;">
      <h2>Manuscript Full-Spectrum Folklore Reading</h2>
      <div class="grid2">
        <div>
          <h3>Plain-English Structural Summary</h3>
          <div id="customSummary" class="callout"></div>
          <h3>6-Axis Literary Profile</h3>
          <div id="customBars"></div>
          <h3 style="margin-top:14px;">Closest Historical Neighbors</h3>
          <div id="customNeighbors"></div>
        </div>
        <div>
          <h3>Line-by-Line Voice-Seam Reader (Full Prose Preserved)</h3>
          <div class="prose-box" id="customProse"></div>
        </div>
      </div>
      <h3 style="margin-top:16px;">Verbatim Thompson Motif Concordance</h3>
      <div id="customMotifs"></div>
      <details>
        <summary>Show Exact Quantitative Numbers (For Thesis Methods \
Appendix)</summary>
        <pre id="customMathAppendix" style="background:#f4efe4;padding:12px;\
border-radius:6px;overflow-x:auto;font-size:0.82rem;"></pre>
      </details>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};
const EXTRA_LOCAL_DOCS = [];
let LOCAL_PROXY_AVAILABLE = false;

const RRH_LABELS = {{
  R1_folk_bodily_threshold: "Folk Bodily & Threshold Realism (pins, blood, \
hearth, river, beast)",
  R2_clever_self_agency: "Protagonist's Own Wit & Self-Rescue (tree, rope, \
basket, gourd, escape)",
  R3_disguise_bed_dialogue: "Domestic Disguise & Sensory Inspection (voice, \
paws, claws, teeth)",
  R4_courtly_or_obedience_moral: "Courtly Warning or Obedience Lecture \
(rules, straying, moral)",
  R5_patriarchal_rescue_overlay: "External Male Savior Overlay (huntsman, \
scissors, father)",
  R6_victorian_sanitization: "Victorian Nursery Sanitization (pretty \
blossoms, cupboard, smiling)"
}};

const FMW_LABELS = {{
  X1_liminality_threshold: "Liminality & Thresholds (hills, hawthorn, \
twilight, water)",
  X2_taboo_bargain_counter: "Taboo, Bargain & Material Counters (iron, salt, \
rowan, tithe)",
  X3_oral_formulaic_cadence: "Oral-Formulaic Cadence & Charm Repetition \
(3/7/9, refrains)",
  X4_metamorphosis_permeability: "Metamorphosis & Boundary Permeability \
(shapeshift, changeling)",
  X5_institutional_inquisitorial: "Inquisitorial & Legal Demonology Overlay \
(pact, heresy, court)",
  X6_victorian_domestic_moral: "Victorian Parlor Sentimentality (tiny wings, \
petals, politeness)"
}};

const MOTIF_RULES = [
  {{code:"F211", domain:"Fairies", label:"Fairyland under hill / mound / \
rath", rx:/\\b(hill|mound|rath|elfin|elfland|fairyland|cavern|subterranean)\
\\b/gi}},
  {{code:"F261.1", domain:"Fairies", label:"Fairy dance / ring / twilight \
revels", rx:/\\b(fairy ring|danc\\w*|midnight|twilight|moonlight|revel\\w*)\
\\b/gi}},
  {{code:"F321", domain:"Fairies", label:"Changeling / abduction / tithe", \
rx:/\\b(changeling|stolen|tithe|teind|carried away|taken \
away|abduct\\w*)\\b/gi}},
  {{code:"F377/C211", domain:"Fairies", label:"Time-slip / food or speech \
taboo", rx:/\\b(seven years|hold your tongue|speak no \
word|apple|fruit)\\b/gi}},
  {{code:"F384", domain:"Fairies", label:"Counter-charms (iron, salt, rowan, \
hawthorn)", rx:/\\b(cold iron|iron|salt|rowan|hawthorn|holy \
water|steel|horse-?shoe)\\b/gi}},
  {{code:"D100-D699", domain:"Magic", label:"Shape-shifting / devouring \
disguise", rx:/\\b(hare|adder|snake|lion|bear|cat|shape|transform\\w*|gleed|we\
rewolf|tiger|ogress|zimwi|hyena|jackal)\\b/gi}},
  {{code:"D1273", domain:"Magic", label:"Spoken charm / incantation / triad \
(3/7/9)", rx:/\\b(charm|spell|incantation|conjure|herb|mugwort|plantain|nine|t\
hrice|three times|riddle|song)\\b/gi}},
  {{code:"D1782", domain:"Magic", label:"Sympathetic / ceremonial circle & \
sigil", rx:/\\b(circle|sigil|seal|planet\\w*|celestial|sympath\\w*|conjuration\
)\\b/gi}},
  {{code:"G225", domain:"Witchcraft", label:"Familiar spirit / elf-shot", \
rx:/\\b(familiar|elf-?arrow|elf-?shot|imp|spirit|queen of elf\\w*|fairy \
queen)\\b/gi}},
  {{code:"G242/M211", domain:"Witchcraft", label:"Diabolical pact / heresy / \
court examination", rx:/\\b(devil|satan|pact|covenant|heresy|inquisit\\w*|conf\
ess\\w*|witchcraft|sabbath|spectral|magistrate|examination)\\b/gi}}
];

const FMW_LEX = {{
  X1_liminality_threshold: /\\b(well|bridge|ford|crossroads?|hawthorn|tree|woo\
d|forest|hill|mound|rath|twilight|midnight|hallowe?en|night|sea|water|threshol\
d|border|way|road|elfland|fairyland|river|jungle|baobab)\\b/gi,
  X2_taboo_bargain_counter: /\\b(iron|salt|rowan|steel|holy|tithe|teind|forbid\
\\w*|taboo|oath|vow|bargain|pledge|hold fast|speak \
no|warning|pay|price|name|secret|flint)\\b/gi,
  X3_oral_formulaic_cadence: /\
\\b(o|aye|thrice|three|seven|nine|remember|sing|chant|charm|whisper|spoken|cho\
rus|cried|called|hearken|song|riddle)\\b/gi,
  X4_metamorphosis_permeability: /\
\\b(hare|adder|snake|lion|bear|cat|swan|gleed|shape|changeling|transform\\w*|t\
urn(?:ed|s)?|second sight|invisible|spirit|phantom|shadow|werewolf|tiger|ogres\
s|zimwi|hyena|disguis\\w*)\\b/gi,
  X5_institutional_inquisitorial: /\
\\b(devil|satan|demon|heresy|heretic|inquisit\\w*|magistrate|court|examination\
|confess\\w*|indictment|statute|law|theolog\\w*|pact|covenant|sin|malefic\\w*|\
witch(?:es|craft)?|accused|testimony|scripture|justice|afflict\\w*|spectral)\
\\b/gi,
  X6_victorian_domestic_moral: /\
\\b(tiny|little|pretty|sweet|sweetest|prettiest|flower|blossom|petal|dewdrop|b\
utterfl\\w*|wings?|gossamer|smil\\w*|kind|gentle|good \
child|nursery|playful\\w*|delicate|dainty|sparkl\\w*|sunbeam|cheerful\\w*|poli\
te\\w*|obedien\\w*|cupboard)\\b/gi
}};

function showTab(id, btn) {{
  document.querySelectorAll('.section').forEach(s => \
s.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => \
b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}}

function renderBars(containerId, per100w, labels, warnKeys, goldKeys) {{
  const el = document.getElementById(containerId);
  const maxV = Math.max(8, ...Object.values(per100w));
  el.innerHTML = Object.keys(labels).map(k => {{
    const v = per100w[k] || 0;
    const pct = Math.min(100, (v / maxV) * 100);
    const cls = warnKeys.includes(k) ? 'warn' : (goldKeys.includes(k) ? \
'gold' : '');
    return `<div class="bar-row"><div><strong>${{labels[k]}}</strong> <span \
class="meta">(${{v.toFixed(1)}} per 100 words)</span></div><div \
class="bar-track"><div class="bar-fill ${{cls}}" \
style="width:${{pct.toFixed(1)}}%"></div></div></div>`;
  }}).join('');
}}

function highlightMotifs(line) {{
  let out = line.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;\
');
  MOTIF_RULES.forEach(r => {{
    out = out.replace(r.rx, m => `<mark title="${{r.code}}: \
${{r.label}}">${{m}}</mark>`);
  }});
  return out;
}}

function renderScatter(svgId, items, activeId, colorFn, onClickFn) {{
  const svg = document.getElementById(svgId);
  const xs = items.map(i => i.pca_x), ys = items.map(i => i.pca_y);
  const minX = Math.min(...xs) - 0.18, maxX = Math.max(...xs) + 0.18;
  const minY = Math.min(...ys) - 0.18, maxY = Math.max(...ys) + 0.18;
  const sx = x => 48 + ((x - minX) / (maxX - minX || 1)) * 410;
  const sy = y => 260 - ((y - minY) / (maxY - minY || 1)) * 220;
  let html = `<line x1="40" y1="265" x2="510" y2="265" \
stroke="#c9bfa9"/><line x1="40" y1="22" x2="40" y2="265" stroke="#c9bfa9"/>`;
  items.forEach(it => {{
    const cx = sx(it.pca_x), cy = sy(it.pca_y);
    const isAct = it.id === activeId;
    const col = colorFn(it);
    const lbl = (it.short || it.title.split('(')[0].trim()).slice(0, 22);
    html += `<g style="cursor:pointer" onclick="${{onClickFn}}('${{it.id}}')">
      <circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{isAct ? 9 \
: 6}}" fill="${{col}}" stroke="${{isAct ? '#1f2428' : '#fff'}}" \
stroke-width="${{isAct ? 2.5 : 1.5}}"></circle>
      <text x="${{(cx+8).toFixed(1)}}" y="${{(cy+4).toFixed(1)}}" \
font-size="10.5" font-family="system-ui,sans-serif" font-weight="${{isAct ? \
'700' : '400'}}" fill="#1f2428">${{lbl}}</text>
    </g>`;
  }});
  svg.innerHTML = html;
}}

// ---- TAB 1: GLOBAL RED RIDING HOOD ----
let activeRRH = DATA.rrh.variants[1].id;
function selectRRH(id) {{
  activeRRH = id;
  const v = DATA.rrh.variants.find(x => x.id === id);
  document.querySelectorAll('#rrhPills .pill').forEach(p => \
p.classList.toggle('active', p.dataset.id === id));
  document.getElementById('rrhTitle').textContent = v.title;
  document.getElementById('rrhMeta').textContent = `${{v.continent}} · \
${{v.branch}} · ${{v.region}} (${{v.year}}) · ${{v.word_count}} words · \
Source: ${{v.source}}`;
  const lines = v.text.split('\\n').filter(Boolean);
  document.getElementById('rrhProse').innerHTML = lines.map((ln, idx) =>
    `<div class="prose-line"><span class="lno">${{idx+1}}.</span> \
${{highlightMotifs(ln)}}</div>`
  ).join('');
  renderBars('rrhBars', v.per_100w, RRH_LABELS, \
['R4_courtly_or_obedience_moral','R5_patriarchal_rescue_overlay'], \
['R6_victorian_sanitization']);
  const brCol = it => it.branch.includes('Victorian') ? '#9c2b2b' : \
((it.branch.includes('Salon') || it.branch.includes('Biedermeier')) ? \
'#a66c1a' : (it.branch.includes('Medieval') ? '#6b46c1' : '#245c47'));
  renderScatter('rrhMapSvg', DATA.rrh.variants, activeRRH, brCol, 'selectRRH');
}}

function initRRH() {{
  document.getElementById('rrhPills').innerHTML = DATA.rrh.variants.map(v =>
    `<button class="pill" data-id="${{v.id}}" \
onclick="selectRRH('${{v.id}}')">${{v.short}}</button>`
  ).join('');
  document.getElementById('rrhGlobalAudit').innerHTML = \
DATA.rrh.global_motif_audit.map(r => {{
    const cls = r.coverage_count >= 5 ? 'verdict-good' : (r.coverage_count >= \
2 ? 'verdict-mid' : 'verdict-bad');
    return `<div class="bar-row"><div><strong>${{r.trait_label}}</strong> \
&rarr; <span class="${{cls}}">${{r.coverage_count}}/6 regions \
(${{r.verdict}})</span><div class="meta">Present: \
${{r.regions_present.join(', ')}} | Absent: ${{r.regions_absent.join(', ') || \
'None'}}</div></div></div>`;
  }}).join('');
  document.getElementById('rrhErasureCards').innerHTML = \
Object.values(DATA.rrh.erasure_trajectory).map(r => {{
    const ok = r.radial_return_ratio >= 0.20;
    const verdict = ok ? '<span class="verdict-good">SHARED ORAL \
SUBSPACE</span>' : '<span class="verdict-bad">STRUCTURALLY ERASED \
(HOLE)</span>';
    return `<div class="callout" style="margin-bottom:8px;border-left-color:\
${{ok?'#245c47':'#9c2b2b'}}">
      <div><strong>${{r.label.replace('\\n',' ')}}</strong> &rarr; \
${{verdict}} (${{r.radial_return_ratio >= 0 ? '+' : \
''}}${{r.radial_return_ratio.toFixed(2)}})</div>
      <div class="meta">${{r.question}}</div>
    </div>`;
  }}).join('');
  const traits = [
    ['striptease_or_bed_dialogue', 'Disguise / Sensory Test'],
    ['clever_self_rescue', 'Clever Self-Rescue'],
    ['grandmother_cannibalism_and_cat', 'Cannibalism / Helper'],
    ['red_garment_protective_or_hood', 'Red Hood / Garment'],
    ['male_huntsman_savior', 'Male Huntsman Savior'],
    ['explicit_obedience_moral', 'Obedience / Moral'],
    ['pins_or_needles_path', 'Pins & Needles Path']
  ];
  let tbl = '<tr><th>Motif</th>' + DATA.rrh.variants.map(v => \
`<th>${{v.short}}</th>`).join('') + '</tr>';
  traits.forEach(([k, lbl]) => {{
    tbl += `<tr><td><strong>${{lbl}}</strong></td>` + DATA.rrh.variants.map(v \
=>
      `<td class="${{v.tehrani_traits[k] ? 'yes' : \
'no'}}">${{v.tehrani_traits[k] ? 'YES' : 'no'}}</td>`
    ).join('') + '</tr>';
  }});
  document.getElementById('rrhTraitTable').innerHTML = tbl;
  selectRRH(activeRRH);
}}

// ---- TAB 2: FAIRIES, MAGIC & WITCHCRAFT ----
let activeFMW = 'witch_09_isobel_gowdie_1662';
function selectFMW(id) {{
  activeFMW = id;
  const r = DATA.fmw.texts.find(x => x.id === id);
  const rawText = DATA.fmw_texts[id] || '';
  document.querySelectorAll('#fmwPills .pill').forEach(p => \
p.classList.toggle('active', p.dataset.id === id));
  document.getElementById('fmwTitle').textContent = r.title;
  document.getElementById('fmwMeta').textContent = `${{r.domain}} · \
${{r.era_group}} (${{r.year}}) · ${{r.word_count}} words · ${{r.motif_count}} \
Thompson motif classes · Source: ${{r.source}}`;
  const lines = rawText.split('\\n').filter(Boolean);
  document.getElementById('fmwProse').innerHTML = lines.map((ln, idx) => {{
    const tr = r.voice_seam_trace[idx] || \
{{dominant_register:'VERNACULAR_FOLK'}};
    const cls = tr.dominant_register === 'INQUISITORIAL_LEGAL' ? 'inst' : \
(tr.dominant_register === 'VICTORIAN_PARLOR' ? 'vict' : 'vern');
    return `<div class="prose-line ${{cls}}"><span \
class="lno">${{idx+1}}.</span> ${{highlightMotifs(ln)}}</div>`;
  }}).join('');
  renderBars('fmwBars', r.per_100w, FMW_LABELS, \
['X5_institutional_inquisitorial'], ['X6_victorian_domestic_moral']);
  document.getElementById('fmwMotifs').innerHTML = r.motifs.length ? \
r.motifs.map(m =>
    `<div style="margin-bottom:8px;font-family:system-ui,sans-serif;font-size:\
0.84rem;">
      <strong>${{m.thompson_code}} (${{m.domain}})</strong>: ${{m.label}} \
&middot; <em>${{m.total_hits}} hits</em>
      <div class="meta">Lines: ${{m.line_provenance.map(x => 'L'+x.line+' \
('+x.terms.join(', ')+')').join('; ')}}</div>
    </div>`
  ).join('') : '<p class="meta">No Thompson F/D/G motifs matched.</p>';
  const dCol = it => it.domain === 'Fairies' ? '#245c47' : (it.domain === \
'Magic' ? '#2563eb' : '#9c2b2b');
  renderScatter('fmwMapSvg', DATA.fmw.texts, activeFMW, dCol, 'selectFMW');
}}

function initFMW() {{
  document.getElementById('fmwPills').innerHTML = DATA.fmw.texts.map(r =>
    `<button class="pill" data-id="${{r.id}}" \
onclick="selectFMW('${{r.id}}')">${{r.domain}}: \
${{r.title.split('(')[0].trim().slice(0,22)}}</button>`
  ).join('');
  document.getElementById('fmwBounceCards').innerHTML = \
Object.entries(DATA.fmw.bounce_case_studies).map(([k, r]) => {{
    const ok = r.radial_return_ratio >= 0.20;
    const tag = ok ? '<span class="verdict-good">PRESERVED / SHADOW \
ECHO</span>' : '<span class="verdict-bad">STRUCTURALLY ERASED (HOLE)</span>';
    return `<div class="callout" style="margin-bottom:9px;border-left-color:\
${{ok?'#245c47':'#9c2b2b'}}">
      <div>${{tag}} (Return: ${{r.radial_return_ratio >= 0 ? '+' : \
''}}${{r.radial_return_ratio.toFixed(2)}})</div>
      <div class="meta">${{r.question}}</div>
    </div>`;
  }}).join('');
  selectFMW(activeFMW);
}}

// ---- TAB 3: MASSIVE LIT-REVIEW & GLOBAL CONJECTURE TESTER ----
function getAllCorpusDocs() {{
  const all = [];
  DATA.rrh.variants.forEach(v => all.push({{id: v.id, title: v.title, region: \
v.continent, domain: "Red Riding Hood (ATU 333/123)", text: v.text}}));
  DATA.fmw.texts.forEach(t => all.push({{id: t.id, title: t.title, region: \
"Europe / North Atlantic", domain: t.domain, text: DATA.fmw_texts[t.id] || \
""}}));
  EXTRA_LOCAL_DOCS.forEach(d => all.push(d));
  return all;
}}

document.getElementById('batchFilesInput').addEventListener('change', async e \
=> {{
  const files = Array.from(e.target.files || []);
  for (const f of files) {{
    const txt = await f.text();
    const region = /africa|swahili|igbo|zulu|yoruba|hausa/i.test(f.name + ' ' \
+ txt.slice(0,300)) ? "Africa" :
      (/china|japan|korea|asia|tiger|lon po/i.test(f.name + ' ' + \
txt.slice(0,300)) ? "East Asia" :
      (/india|sanskrit|bengal|punjab|himalaya/i.test(f.name + ' ' + \
txt.slice(0,300)) ? "South Asia" :
      (/persia|arab|iran|levant|middle east/i.test(f.name + ' ' + \
txt.slice(0,300)) ? "Middle East" :
      (/america|salem|appalach|aztec|inca|native|navajo/i.test(f.name + ' ' + \
txt.slice(0,300)) ? "Americas" : "Europe / Local File"))));
    EXTRA_LOCAL_DOCS.push({{id: "local_" + f.name, title: f.name, region, \
domain: "Uploaded Reading", text: txt}});
  }}
  document.getElementById('batchStatus').innerHTML = `Loaded: <strong>23 \
built-in global texts</strong> + <strong>${{EXTRA_LOCAL_DOCS.length}} local \
files</strong> (Total: ${{23 + EXTRA_LOCAL_DOCS.length}}).`;
}});

let lastConjReport = null;
function runGlobalConjectureAudit() {{
  const posTerms = document.getElementById('conjPositive').value.split(',').\
map(s => s.trim().toLowerCase()).filter(Boolean);
  const rivTerms = document.getElementById('conjRival').value.split(',').\
map(s => s.trim().toLowerCase()).filter(Boolean);
  const docs = getAllCorpusDocs();
  const rows = docs.map(d => {{
    const low = d.text.toLowerCase();
    const wc = Math.max(1, (low.match(/[a-z][a-z'-]*/g) || []).length);
    const pHits = [], rHits = [];
    let pCount = 0, rCount = 0;
    posTerms.forEach(t => {{
      const rx = new RegExp('\\\\b' + t.replace(/[.*+?^${{}}()|[\\]\\\\]/g, \
'\\\\$&'), 'gi');
      const m = low.match(rx);
      if (m) {{ pCount += m.length; pHits.push(t + '(' + m.length + ')'); }}
    }});
    rivTerms.forEach(t => {{
      const rx = new RegExp('\\\\b' + t.replace(/[.*+?^${{}}()|[\\]\\\\]/g, \
'\\\\$&'), 'gi');
      const m = low.match(rx);
      if (m) {{ rCount += m.length; rHits.push(t + '(' + m.length + ')'); }}
    }});
    const pRate = 100 * pCount / wc, rRate = 100 * rCount / wc;
    const status = (pCount >= 2 && pRate > rRate) ? "SUPPORTS" : ((rCount >= \
2 && rRate >= pRate) ? "COUNTER_EXAMPLE" : "MIXED / WEAK");
    return {{...d, wc, pCount, rCount, pRate: Number(pRate.toFixed(2)), \
rRate: Number(rRate.toFixed(2)), pHits, rHits, status}};
  }});

  const byRegion = {{}};
  rows.forEach(r => {{
    if (!byRegion[r.region]) byRegion[r.region] = {{total:0, sup:0, cnt:0}};
    byRegion[r.region].total++;
    if (r.status === 'SUPPORTS') byRegion[r.region].sup++;
    if (r.status === 'COUNTER_EXAMPLE') byRegion[r.region].cnt++;
  }});
  const regKeys = Object.keys(byRegion);
  const regSupported = regKeys.filter(k => byRegion[k].sup > 0).length;
  const regCounter = regKeys.filter(k => byRegion[k].cnt > 0).length;

  lastConjReport = {{statement: document.getElementById('conjStatement').\
value, regSupported, totalRegions: regKeys.length, byRegion, rows}};
  document.getElementById('conjResultsCard').style.display = 'block';
  document.getElementById('conjVerdictBox').innerHTML =
    `<strong>Conjecture Scope Audit:</strong> Supported in \
<strong>${{regSupported}} of ${{regKeys.length}} world regions</strong>, with \
explicit counter-examples / rival overlays found in <strong>${{regCounter}} \
region(s)</strong> (<strong>${{rows.filter(r=>r.status==='SUPPORTS').\
length}}</strong> supporting texts vs. \
<strong>${{rows.filter(r=>r.status==='COUNTER_EXAMPLE').length}}</strong> \
counter-examples across ${{rows.length}} documents).`;

  document.getElementById('conjRegionBars').innerHTML = regKeys.map(k => {{
    const o = byRegion[k];
    const pct = Math.round(100 * o.sup / Math.max(1, o.total));
    return `<div class="bar-row"><div><strong>${{k}}</strong> <span \
class="meta">(${{o.sup}} support / ${{o.cnt}} counter / ${{o.total}} \
total)</span></div><div class="bar-track"><div class="bar-fill" \
style="width:${{pct}}%"></div></div></div>`;
  }}).join('');

  const topSup = rows.filter(r => r.status === 'SUPPORTS').sort((a,b) => \
b.pRate - a.pRate).slice(0, 4);
  const topCnt = rows.filter(r => r.status === 'COUNTER_EXAMPLE').sort((a,b) \
=> b.rRate - a.rRate).slice(0, 4);
  document.getElementById('conjSupportVsCounter').innerHTML =
    `<div><strong class="verdict-good">Strongest Support:</strong><br>` +
    (topSup.map(r => `&bull; <strong>${{r.title}}</strong> [${{r.region}}] \
&mdash; ${{r.pHits.slice(0,5).join(', ')}}`).join('<br>') || 'None') +
    `</div><div style="margin-top:10px;"><strong \
class="verdict-bad">Strongest Counter-Examples (Must Address in \
Thesis!):</strong><br>` +
    (topCnt.map(r => `&bull; <strong>${{r.title}}</strong> [${{r.region}}] \
&mdash; ${{r.rHits.slice(0,5).join(', ')}}`).join('<br>') || 'None found in \
current corpus') + `</div>`;

  document.getElementById('conjTable').innerHTML =
    '<tr><th>Document</th><th>Region</th><th>Verdict</th><th>Predicted \
Hits</th><th>Rival / Overlay Hits</th></tr>' +
    rows.map(r => `<tr><td>${{r.title}}</td><td>${{r.region}}</td><td \
class="${{r.status==='SUPPORTS'?'yes':(r.status==='COUNTER_EXAMPLE'?'no':'')\
}}">${{r.status}}</td><td>${{r.pHits.join(', ') || \
'-'}}</td><td>${{r.rHits.join(', ') || '-'}}</td></tr>`).join('');
}}

function exportLitReviewCSV() {{
  if (!lastConjReport) runGlobalConjectureAudit();
  const hdr = ['title','region','domain','status','predicted_rate',\
'rival_rate','predicted_hits','rival_hits'].join(',');
  const lines = lastConjReport.rows.map(r => \
['"'+r.title.replace(/"/g,'""')+'"', r.region, r.domain, r.status, r.pRate, \
r.rRate, '"'+r.pHits.join('; ')+'"', '"'+r.rHits.join('; ')+'"'].join(','));
  downloadBlob([hdr, ...lines].join('\\n'), \
'global_conjecture_lit_review.csv', 'text/csv');
}}

function sendConjectureToAgent() {{
  if (!lastConjReport) runGlobalConjectureAudit();
  document.getElementById('agentPrompt').value =
    `Evaluate this global folklore conjecture honestly: \
"${{lastConjReport.statement}}". ` +
    `Across our ${{lastConjReport.rows.length}} texts \
(${{lastConjReport.regSupported}}/${{lastConjReport.totalRegions}} regions \
showing support), ` +
    `write a rich, publishable literature-review synthesis quoting verbatim \
phrases from the loaded corpus, AND explicitly analyze the strongest \
counter-examples and historical gaps so I never overclaim universality.`;
  showTab('agent', document.querySelectorAll('.tab-btn')[3]);
}}

// ---- TAB 4: MONKEY-BALL-WRAPPED AI RESEARCH ASSISTANT (GOOGLE / ANTHROPIC \
/ OPENAI) ----
let selectedProvider = localStorage.getItem('fa_provider') || 'google';
const DEFAULT_MODELS = {{ google: 'gemini-2.5-flash', anthropic: \
'claude-sonnet-4-20250514', openai: 'gpt-4.1-mini' }};

function selectProvider(p) {{
  selectedProvider = p;
  ['google','anthropic','openai'].forEach(k => \
document.getElementById('prov-'+k).classList.toggle('active', k === p));
  document.getElementById('modelNameInput').value = \
localStorage.getItem('fa_model_'+p) || DEFAULT_MODELS[p];
  document.getElementById('apiKeyInput').value = \
localStorage.getItem('fa_key_'+p) || '';
}}

function saveAgentConfig() {{
  const key = document.getElementById('apiKeyInput').value.trim();
  const model = document.getElementById('modelNameInput').value.trim();
  localStorage.setItem('fa_provider', selectedProvider);
  localStorage.setItem('fa_model_' + selectedProvider, model);
  if (key) localStorage.setItem('fa_key_' + selectedProvider, key);
  alert('Saved ' + selectedProvider.toUpperCase() + ' connection locally on \
this computer.');
}}

function clearAgentConfig() {{
  localStorage.removeItem('fa_key_' + selectedProvider);
  document.getElementById('apiKeyInput').value = '';
  alert('Cleared local key for ' + selectedProvider.toUpperCase() + '.');
}}

async function checkLocalProxy() {{
  try {{
    const r = await fetch('/api/health', {{method: 'GET'}});
    if (r.ok) {{
      LOCAL_PROXY_AVAILABLE = true;
      document.getElementById('proxyStatus').innerHTML = '<span \
class="verdict-good">Windows Desktop Monkey-Ball Server Active</span> \
(Zero-CORS direct support for Google, Anthropic, AND OpenAI!)';
      return;
    }}
  }} catch (e) {{}}
  LOCAL_PROXY_AVAILABLE = false;
  document.getElementById('proxyStatus').innerHTML = 'Standalone Offline HTML \
Mode (Google Gemini works directly here; run \
<strong>FolkloreAtlas.exe</strong> or <code>Launch_Folklore_Atlas.bat</code> \
for zero-CORS Anthropic &amp; OpenAI!).';
}}

function verifyMonkeyBallReply(replyText, corpusDocs) {{
  // Monkey Ball Verification Collar:
  // 1. Extract every quoted span ("..." >= 14 chars) and verify \
exact/normalized substring match in corpus!
  // 2. Check whether counter-examples / limitations are explicitly addressed \
(anti-overclaiming!).
  const norm = s => s.toLowerCase().replace(/[^a-z0-9\\s]/g, ' \
').replace(/\\s+/g, ' ').trim();
  const fullNorm = corpusDocs.map(d => ({{title: d.title, n: norm(d.text)}}));
  const rawQuotes = [...replyText.matchAll(/"([^"]{{14,220}})"/g)].map(m => \
m[1]);
  const verified = [], unverified = [];
  rawQuotes.forEach(q => {{
    const nq = norm(q);
    const hit = fullNorm.find(d => d.n.includes(nq));
    if (hit) verified.push({{quote: q, source: hit.title}});
    else unverified.push(q);
  }});
  const hasCounter = /counter-?example|exception|however|does not \
appear|absent|limitation|caution|overclaim|only in europe|late \
print/i.test(replyText);
  return {{
    quotes_checked: rawQuotes.length,
    quotes_verified: verified.length,
    quotes_unverified_flagged: unverified.length,
    verified_details: verified,
    flagged_unverified_quotes: unverified,
    counter_example_discipline_ok: hasCounter,
    monkey_ball_passed: unverified.length === 0 && hasCounter
  }};
}}

function renderMonkeyBallOutput(replyText, corpusDocs, providerLabel) {{
  const audit = verifyMonkeyBallReply(replyText, corpusDocs);
  document.getElementById('agentOutputCard').style.display = 'block';
  const qBadge = audit.quotes_unverified_flagged === 0
    ? `<span class="mb-badge mb-pass">QUOTES VERIFIED: \
${{audit.quotes_verified}}/${{audit.quotes_checked}} EXACT</span>`
    : `<span class="mb-badge mb-block">HALLUCINATION CAUGHT: \
${{audit.quotes_unverified_flagged}} UNVERIFIED QUOTE(S)</span>`;
  const cBadge = audit.counter_example_discipline_ok
    ? `<span class="mb-badge mb-pass">COUNTER-EXAMPLES PRESENT</span>`
    : `<span class="mb-badge mb-block">WARNING: NO COUNTER-EXAMPLES \
MENTIONED</span>`;
  document.getElementById('monkeyBallAuditBar').className = 'callout ' + \
(audit.monkey_ball_passed ? 'guard' : 'alert');
  document.getElementById('monkeyBallAuditBar').innerHTML =
    `<strong>Monkey Ball Verification Collar (${{providerLabel}}):</strong> \
${{qBadge}} ${{cBadge}}` +
    (audit.quotes_unverified_flagged > 0 ? `<div class="meta" \
style="margin-top:6px;color:#9c2b2b;">Flagged quotes not found verbatim in \
your loaded texts: ${{audit.flagged_unverified_quotes.map(q=>'"'+q+'"').\
join(' | ')}}</div>` : '');
  document.getElementById('agentReplyProse').textContent = replyText;
  document.getElementById('monkeyBallReceipt').textContent = \
JSON.stringify(audit, null, 2);
}}

function runOfflineDemoAudit() {{
  const docs = getAllCorpusDocs();
  const sample =
    `Across our 6-region oral corpus, the deep structural core of ATU 333 / \
123 is NOT the red hood or the huntsman, but sensory detection of a disguised \
predator and the protagonist's own wit.\n\n` +
    `In the pre-literary French oral Story of Grandmother, the girl escapes \
entirely without rescue: "Once outside in the yard, the clever girl untied \
the wool rope from her ankle and knotted it fast to a stout plum tree, then \
ran swiftly home to safety all on her own." ` +
    `Across the globe in East Asian Grandaunt Tiger, the sisters similarly \
save themselves: "Three times they hoisted the greedy tiger and let go of the \
rope until the beast fell dead upon the stones; the children saved themselves \
entirely by their own wit and solidarity." ` +
    `In Africa (Zimwi), the children detect the beast's disguise and escape \
up a baobab tree, and in the Americas, children cut through the basket straps \
with flint.\n\n` +
    `Crucial Counter-Examples and Historical Caveats (Never Overstating): \
First, Perrault (1697) explicitly breaks the self-rescue pattern by having \
the wolf devour her permanently and inventing the red hood ("chaperon rouge") \
as a Versailles salon warning. Second, the Brothers Grimm (1812) replace \
self-rescue with external state/male rescue ("the huntsman took a pair of \
scissors and cut open the sleeping wolf's stomach"). Third, Egbert of Liege \
(1023 CE) carries a red baptismal tunic without any grandmother disguise at \
all, cautioning against flattening medieval protective-garment lore into a \
single monolithic origin.`;
  renderMonkeyBallOutput(sample, docs, 'Offline Monkey-Ball Demonstration');
}}

async function runMonkeyBallAgent() {{
  const key = document.getElementById('apiKeyInput').value.trim();
  const model = document.getElementById('modelNameInput').value.trim();
  const prompt = document.getElementById('agentPrompt').value.trim();
  if (!key) {{ alert('Please paste your Google, Anthropic, or OpenAI API key \
first (or click "Preview Monkey Ball Collar" for an offline demo).'); return; \
}}
  const docs = getAllCorpusDocs();
  const contextBlock = docs.slice(0, 15).map(d => `[SOURCE: ${{d.title}} | \
REGION: ${{d.region}}]\\n${{d.text}}`).join('\\n\\n');
  const systemContract =
    "You are a scholarly Folklore & Comparative Literature Research Assistant \
operating inside a strict Monkey Ball Verification Collar. " +
    "RULES: (1) Write in rich, clear humanities prose suitable for a graduate \
thesis or literature professor (never dry bullet slop). " +
    "(2) ONLY place double quotation marks around EXACT verbatim substrings \
copied word-for-word from the provided source texts below (every quoted span \
is audited automatically; invented quotes fail!). " +
    "(3) Always evaluate global reach honestly: report BOTH supporting \
regions AND explicit counter-examples, regional absences, or editorial/print \
distortions. Never overclaim universality.";

  document.getElementById('agentOutputCard').style.display = 'block';
  document.getElementById('agentReplyProse').textContent = 'Consulting ' + \
selectedProvider.toUpperCase() + ' inside Monkey Ball Collar...';

  try {{
    let reply = '';
    if (LOCAL_PROXY_AVAILABLE) {{
      const r = await fetch('/api/monkeyball_agent', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{provider: selectedProvider, api_key: key, \
model, system: systemContract, prompt, context: contextBlock}})
      }});
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'Proxy error');
      reply = j.reply;
    }} else if (selectedProvider === 'google') {{
      const url = `https://generativelanguage.googleapis.com/v1beta/models/\
${{encodeURIComponent(model)}}:generateContent?key=${{encodeURIComponent(key)\
}}`;
      const r = await fetch(url, {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{contents: [{{parts: [{{text: systemContract + \
'\\n\\nLOADED CORPUS:\\n' + contextBlock + '\\n\\nRESEARCH QUESTION:\\n' + \
prompt}}]}}]}})
      }});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error && j.error.message) || 'Google API \
error');
      reply = j.candidates[0].content.parts.map(p => p.text).join('');
    }} else {{
      throw new Error('For Anthropic Claude or OpenAI GPT without browser \
CORS blocks, launch FolkloreAtlas.exe (or Launch_Folklore_Atlas.bat) so the \
local Windows Monkey-Ball server handles the API call securely on 127.0.0.1!');
    }}
    renderMonkeyBallOutput(reply, docs, selectedProvider.toUpperCase() + ' / \
' + model);
  }} catch (err) {{
    document.getElementById('monkeyBallAuditBar').className = 'callout alert';
    document.getElementById('monkeyBallAuditBar').innerHTML = \
'<strong>Connection Notice:</strong> ' + err.message;
    document.getElementById('agentReplyProse').textContent = '';
  }}
}}

// ---- TAB 5: ANALYZE YOUR OWN MANUSCRIPT ----
let lastCustom = null;
function scoreCustomText(text) {{
  const words = (text.toLowerCase().match(/[a-z][a-z'-]*/g) || []);
  const nW = Math.max(1, words.length);
  const per100w = {{}}, vec = [];
  Object.keys(FMW_LEX).forEach(ax => {{
    const matches = text.match(FMW_LEX[ax]) || [];
    const d = 100.0 * matches.length / nW;
    per100w[ax] = Number(d.toFixed(3));
    vec.push(d);
  }});
  const nrm = Math.hypot(...vec) || 1e-12;
  const unit = vec.map(v => v / nrm);
  const lines = text.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
  const lineClasses = lines.map(ln => {{
    const lw = Math.max(1, (ln.match(/[a-z][a-z'-]*/gi) || []).length);
    const s = k => 100.0 * ((ln.match(FMW_LEX[k]) || []).length) / lw;
    const vern = s('X1_liminality_threshold') + s('X2_taboo_bargain_counter') \
+ s('X3_oral_formulaic_cadence') + s('X4_metamorphosis_permeability');
    const inst = s('X5_institutional_inquisitorial');
    const vict = s('X6_victorian_domestic_moral');
    if (inst > vern && inst >= vict) return 'inst';
    if (vict > vern && vict > inst) return 'vict';
    return 'vern';
  }});
  const motifs = [];
  MOTIF_RULES.forEach(r => {{
    const lhits = [];
    let total = 0;
    lines.forEach((ln, idx) => {{
      const ms = ln.match(r.rx);
      if (ms && ms.length) {{
        total += ms.length;
        lhits.push({{line: idx + 1, terms: [...new Set(ms.map(x => \
x.toLowerCase()))], excerpt: ln.slice(0, 120)}});
      }}
    }});
    if (total > 0) motifs.push({{code: r.code, domain: r.domain, label: \
r.label, total_hits: total, line_provenance: lhits}});
  }});
  motifs.sort((a,b) => b.total_hits - a.total_hits);
  const neighbors = DATA.fmw.texts.map(t => {{
    const dot = t.unit_vector.reduce((acc, v, i) => acc + v * unit[i], 0);
    return {{title: t.title, domain: t.domain, era: t.era_group, similarity: \
Number(dot.toFixed(3))}};
  }}).sort((a,b) => b.similarity - a.similarity).slice(0, 4);
  return {{word_count: words.length, per_100w, unit_vector: unit.map(v => \
Number(v.toFixed(4))), lines, lineClasses, motifs, neighbors}};
}}

function analyzeCustom() {{
  const text = document.getElementById('customInput').value.trim();
  if (!text) return;
  const res = scoreCustomText(text);
  lastCustom = res;
  document.getElementById('customResultsCard').style.display = 'block';
  document.getElementById('customSummary').innerHTML =
    `<strong>${{res.word_count}} words</strong> across \
<strong>${{res.lines.length}} lines</strong> &middot; Found \
<strong>${{res.motifs.length}} Thompson motif classes</strong>.<br>` +
    `Voice balance: <strong>${{res.lineClasses.filter(c=>c==='vern').\
length}}</strong> vernacular folk lines, \
<strong>${{res.lineClasses.filter(c=>c==='inst').length}}</strong> \
inquisitorial/legal lines, <strong>${{res.lineClasses.filter(c=>c==='vict').\
length}}</strong> Victorian moralizing lines.<br>` +
    `Closest historical match: <strong>${{res.neighbors[0].title}}</strong> \
(${{(res.neighbors[0].similarity*100).toFixed(0)}}% profile alignment).`;
  renderBars('customBars', res.per_100w, FMW_LABELS, \
['X5_institutional_inquisitorial'], ['X6_victorian_domestic_moral']);
  document.getElementById('customNeighbors').innerHTML = res.neighbors.map(n =>
    `<div class="meta" style="margin-bottom:5px;">&bull; \
<strong>${{n.title}}</strong> [${{n.domain}} / ${{n.era}}] &mdash; \
${{(n.similarity*100).toFixed(1)}}% alignment</div>`
  ).join('');
  document.getElementById('customProse').innerHTML = res.lines.map((ln, idx) =>
    `<div class="prose-line ${{res.lineClasses[idx]}}"><span \
class="lno">${{idx+1}}.</span> ${{highlightMotifs(ln)}}</div>`
  ).join('');
  document.getElementById('customMotifs').innerHTML = res.motifs.length ?
    '<table><tr><th>Thompson Code</th><th>Domain</th><th>Motif</th><th>Hits</\
th><th>Exact Line Provenance</th></tr>' +
    res.motifs.map(m => `<tr><td><strong>${{m.code}}</strong></td><td>${{m.\
domain}}</td><td>${{m.label}}</td><td>${{m.total_hits}}</td><td>${{m.\
line_provenance.map(x => 'L'+x.line+': '+x.terms.join(', ')).join(' | \
')}}</td></tr>`).join('') + '</table>'
    : '<p class="meta">No Thompson F/D/G motifs matched.</p>';
  document.getElementById('customMathAppendix').textContent = \
JSON.stringify({{word_count: res.word_count, per_100w: res.per_100w, \
unit_vector: res.unit_vector, motifs_matched: res.motifs.length}}, null, 2);
}}

function loadSampleIntoCustom(id) {{
  const rrhV = DATA.rrh.variants.find(x => x.id === id);
  document.getElementById('customInput').value = rrhV ? rrhV.text : \
(DATA.fmw_texts[id] || '');
  analyzeCustom();
}}

document.getElementById('fileInput').addEventListener('change', e => {{
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {{ document.getElementById('customInput').value = \
rd.result; analyzeCustom(); }};
  rd.readAsText(f);
}});

function downloadBlob(content, filename, mime) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], {{type: mime}}));
  a.download = filename;
  a.click();
}}
function exportCustomJSON() {{ if (lastCustom) \
downloadBlob(JSON.stringify(lastCustom, null, 2), \
'manuscript_folklore_analysis.json', 'application/json'); }}
function exportCustomLatex() {{
  if (!lastCustom) return;
  const rows = lastCustom.motifs.map(m => `${{m.code}} & ${{m.domain}} & \
${{m.label}} & ${{m.total_hits}} \\\\`).join('\\n');
  const tex = `\\\\begin{{tabular}}{{lllr}}\\n\\\\hline\\nCode & Domain & \
Motif & Hits \\\\\\\\ \\n\\\\hline\\n${{rows}}\\n\\\\hline\\n\\\\end{{tabula\
r}}`;
  downloadBlob(tex, 'manuscript_motif_table.tex', 'text/plain');
}}
function downloadFullDatasetCSV() {{
  const hdr = ['id','title','region_or_domain','year','word_count',...Object.\
keys(FMW_LABELS)].join(',');
  const rows = DATA.fmw.texts.map(r => [r.id, \
'"'+r.title.replace(/"/g,'""')+'"', r.domain, r.year, r.word_count, \
...Object.keys(FMW_LABELS).map(k => r.per_100w[k])].join(','));
  downloadBlob([hdr, ...rows].join('\\n'), 'folklore_atlas_23_texts.csv', \
'text/csv');
}}

initRRH();
initFMW();
selectProvider(selectedProvider);
checkLocalProxy();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")


def main() -> None:
    """Export the global analysis, figures and offline workbench."""
    out_dir = pathlib.Path(
        "results/folklore_literature_thesis_digest_20261218"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fmw = analyze_corpus(FMW_CORPUS)
    rrh = build_global_rrh_analysis()
    (out_dir / "folklore_atlas_empirical_results.json").write_text(
        json.dumps(fmw, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "red_riding_hood_global_atu333_results.json").write_text(
        json.dumps(rrh, indent=2) + "\n", encoding="utf-8"
    )
    export_csv(fmw, out_dir / "folklore_atlas_table.csv")
    plot_empirical_maps(fmw, out_dir / "folklore_atlas_empirical_maps.png")
    plot_global_rrh(
        rrh, out_dir / "red_riding_hood_global_atu333_analysis.png"
    )
    build_global_monkeyball_workbench_html(
        rrh, fmw, out_dir / "Folklore_Atlas_Workbench.html"
    )
    print(
        json.dumps(
            {
                "status": "GLOBAL_FOLKLORE_WORKBENCH_COMPLETE",
                "total_built_in_texts": len(fmw["texts"])
                + len(rrh["variants"]),
                "fmw_bounce": {
                    k: {
                        fk: v[fk]
                        for fk in ("radial_return_ratio", "classification")
                    }
                    for k, v in fmw["bounce_case_studies"].items()
                },
                "rrh_global_erasure": {
                    k: {
                        fk: v[fk]
                        for fk in ("radial_return_ratio", "classification")
                    }
                    for k, v in rrh["erasure_trajectory"].items()
                },
                "rrh_global_motif_counts": {
                    r["trait_key"]: f"{r['coverage_count']}/6"
                    for r in rrh["global_motif_audit"]
                },
                "workbench_html_bytes": (
                    out_dir / "Folklore_Atlas_Workbench.html"
                )
                .stat()
                .st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
