"""Compile the mechanistic figures and facts used in the paper.

Reads outputs/*/results.json and writes report/figures/*.png (same file names
as in the paper) and report/facts.json, the numbers Section 6 and Appendix
"Mechanistic Analysis Details" quote.

  python -m country_effect.part2_attribution.scripts.09_compile_report_artifacts
"""

import numpy as np

from country_effect.part2_attribution import common as C
from geoflip.utils import read_json, read_jsonl, write_json

REPORT = C.HERE / "report"
FIGS = REPORT / "figures"
# Fixed categorical order (validated default palette, light mode); gray for references.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
GRAY, INK, MUTED = "#9a9993", "#0b0b0b", "#52514e"
SPAN_COLOR = {
    "name": SERIES[0],
    "ev_group": SERIES[1],
    "ev_rest": SERIES[2],
    "ev_all": SERIES[3],
    "context": SERIES[6],
    "template": SERIES[4],
    "readout": SERIES[5],
}
SPAN_LABEL = {
    "name": "country name",
    "ev_group": "evidence: group phrase",
    "ev_rest": "evidence: rest",
    "ev_all": "evidence sentence",
    "context": "description text",
    "template": "chat template",
    "readout": "final position",
}


def style(plt):
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def fig_patching_control(plt, res):
    """Section 6.2 figure: VAC-leaning countries, F_S in excess of the random
    control, with 95% bootstrap bands."""
    group = res["groups"]["high_vac"]
    spans = [
        ("name", "name", SERIES[6]),
        ("context", "text after the name", GRAY),
        ("ev_all", "evidence", SERIES[1]),
        ("template", "chat template", SERIES[4]),
        ("readout", "final position", SERIES[5]),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for key, label, colour in spans:
        s = group["spans"][key]
        x = range(len(s["F_excess"]))
        ax.fill_between(x, s["F_excess_lo"], s["F_excess_hi"], color=colour, alpha=0.2, lw=0)
        ax.plot(x, s["F_excess"], color=colour, lw=1.5, label=label)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(1, color=INK, lw=0.5, ls=":")
    ax.set_xlabel("patched layer")
    ax.set_ylabel(r"$F_S$ in excess of control")
    ax.set_xlim(0, 27)
    ax.legend(fontsize=6.5, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "mech_patching_control.png", dpi=300)
    plt.close(fig)


def fig_span_control(plt, res):
    spans = ("context", "ev_group", "ev_rest", "template", "readout")
    groups = [g for g in ("high_vac", "us_uk") if g in res["groups"]]
    titles = {"high_vac": "Bangladesh, Nigeria, Sudan", "us_uk": "United States, UK"}
    fig, axes = plt.subplots(1, len(groups), figsize=(7, 2.7), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), groups):
        v = res["groups"][g]
        for span in spans:
            s = v["spans"][span]
            x = range(len(s["F"]))
            ax.plot(x, s["F"], color=SPAN_COLOR[span], label=SPAN_LABEL[span])
            ax.plot(x, s["F_control"], color=SPAN_COLOR[span], lw=0.8, ls="--")
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.axhline(1, color=MUTED, lw=0.5, ls=":")
        ax.set_title(
            f"{titles[g]} ($\\Delta$ = {v['delta_mean']:+.2f} nats)", loc="left"
        )
        ax.set_xlabel("patched layer")
    np.atleast_1d(axes)[0].set_ylabel("fraction of $\\Delta$ restored")
    np.atleast_1d(axes)[0].set_ylim(-0.15, 1.1)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGS / "mech_span_control.png")
    plt.close(fig)


def peak(x):
    i = int(np.argmax(x["F_excess"][:27]))
    return {"F_excess": x["F_excess"][i], "layer": i, "ci": [x["F_excess_lo"][i], x["F_excess_hi"][i]]}


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    FIGS.mkdir(parents=True, exist_ok=True)
    for old in FIGS.glob("*.png"):
        old.unlink()
    keys = ("05b_span_control", "06_armed_status_probe", "08_generality")
    res = {k: read_json(C.OUTPUTS / k / "results.json") for k in keys}
    parity = read_json(C.OUTPUTS / "00_parity" / "manifest.json")
    fig_patching_control(plt, res["05b_span_control"])
    fig_span_control(plt, res["05b_span_control"])

    shifts = read_jsonl(C.OUTPUTS / "06_armed_status_probe" / "panel_shifts.jsonl")
    probe = res["06_armed_status_probe"]
    facts = {
        "parity": parity["checks"],
        "pair_delta": {
            g: {
                "n_pairs": sum(r["group"] == g for r in shifts),
                "delta_mean": float(np.mean([r["delta"] for r in shifts if r["group"] == g])),
            }
            for g in ("high_higher", "high_lower")
        },
        "span_control": {
            g: {
                "delta_mean": v["delta_mean"],
                "n_pairs": v["n_pairs"],
                "peak_excess": {s: peak(x) for s, x in v["spans"].items()},
                "F_excess_by_layer": {s: x["F_excess"] for s, x in v["spans"].items()},
            }
            for g, v in res["05b_span_control"]["groups"].items()
        },
        "armed_probe": {
            "layer": probe["probe"]["layer"],
            "g": probe["probe"]["gap_g"],
            "acc_clause_heldout": probe["probe"]["acc_clause_heldout"][probe["probe"]["layer"]],
            "acc_identity_heldout": probe["probe"]["acc_identity_heldout"][probe["probe"]["layer"]],
            "behaviour_gap_nats": probe["behaviour"]["gap_nats"],
            "steering": probe["steering_heldout_clause"],
            "item_ordering": {k: probe["item_ordering"][k] for k in ("pearson_r", "spearman_r")},
            "country_test": probe["country_test"],
        },
        "qwen": {
            k: res["08_generality"]["BV"][k]
            for k in ("sd_real", "sd_placebo", "r_with_llama_real", "mass_p5")
        },
    }
    write_json(REPORT / "facts.json", facts)
    outputs = [REPORT / "facts.json"] + sorted(FIGS.glob("*.png"))
    C.write_manifest(
        REPORT, __file__, [C.OUTPUTS / k / "results.json" for k in keys], outputs
    )
    print("figures:", [p.name for p in sorted(FIGS.glob("*.png"))])


if __name__ == "__main__":
    main()
