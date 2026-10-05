"""
Recreate the computed figures of the project blueprint
(docs/blueprint/Safer_Offline_RL_for_Sepsis_Dosing_Blueprint.pdf) from their formulas.
No patient data is used: every figure follows directly from the equations.

  fig2_map_penalty.png   Fig. 2  why the original reward (Eq. 1) is unsafe
  fig3_alpha_shape.png   Fig. 3  shape of the coverage-adaptive caution u(s) (Contribution B, Eq. 9)
  fig4_dose_prior.png    Fig. 4  share of the conservative push-down per dose (Contribution C, Eq. 12)

    python figures/blueprint/make_blueprint_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent


def fig2_map_penalty():
    """Eq. 1 MAP term −0.1·max(65 − MAP, 0) per 4-h step with MAP held at 45 mmHg."""
    hours = np.arange(0, 73, 4)
    steps = hours / 4
    cum = -0.1 * (65 - 45) * steps
    plt.figure(figsize=(6.5, 4))
    plt.plot(hours, cum, "o-", color="#c0392b", label="Original MAP term −0.1(65−MAP) per 4 h")
    plt.axhline(15, color="#3b8a5a", ls="--", label="Survival reward +15")
    plt.axhline(-15, color="#5f6b73", ls="--", label="Death reward −15")
    cross = 15 / (0.1 * 20) * 4
    plt.axvline(cross, color="k", lw=0.8, ls=":")
    plt.annotate(f"after {cross:.0f} h the penalty alone\noutweighs the death reward",
                 (cross, -15), xytext=(cross + 4, -28), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    plt.xlabel("Hours with MAP held at 45 mmHg")
    plt.ylabel("Cumulative MAP penalty")
    plt.title("Blueprint Fig. 2 — the MAP penalty can dominate the survival signal")
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(OUT / "fig2_map_penalty.png", dpi=200)
    plt.close()


def fig3_alpha_shape(c_min=0.25, c_max=4.0):
    """Eq. 9: u(s) = clip(sqrt(n̄ / n̂(s)), c_min, c_max)."""
    x = np.linspace(-2, 2, 400)                       # log10(n̂ / n̄)
    u = np.clip(np.sqrt(10.0 ** (-x)), c_min, c_max)
    plt.figure(figsize=(6.5, 4))
    plt.plot(x, u, color="#c0392b", lw=2,
             label=f"Adaptive CQL (ours): u(s) = clip(√(n̄/n̂(s)); {c_min}; {c_max})")
    plt.axhline(c_max, color="#5f6b73", ls="--", label="Global CQL must use the worst case everywhere")
    plt.annotate("rare, very sick\npatients: cautious", (-1.95, 3.2), fontsize=8)
    plt.annotate("common patients:\nless over-cautious", (0.9, 0.9), fontsize=8)
    plt.xticks([-2, -1, 0, 1, 2], ["1/100×", "1/10×", "average", "10×", "100×"])
    plt.xlabel("Data coverage around the patient, log10(n̂(s)/n̄)")
    plt.ylabel("Caution multiplier u(s)")
    plt.title("Blueprint Fig. 3 — coverage-adaptive caution (Contribution B)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "fig3_alpha_shape.png", dpi=200)
    plt.close()


def dose_prior(f0=2, v0=1, lam_f=0.5, lam_v=1.0):
    """Eq. 12: ρ_λ(a'|a) ∝ exp(d(a', a)),  d = λ_f|f − f'| + λ_v|v − v'|  (5 × 5, rows = v)."""
    f, v = np.meshgrid(np.arange(5), np.arange(5))
    d = lam_f * np.abs(f - f0) + lam_v * np.abs(v - v0)
    return 100 * np.exp(d) / np.exp(d).sum()


def fig4_dose_prior():
    share = dose_prior()
    plt.figure(figsize=(5.8, 4.8))
    plt.imshow(share, cmap="Reds")
    for v in range(5):
        for f in range(5):
            plt.text(f, v, f"{share[v, f]:.1f}", ha="center", va="center", fontsize=9,
                     color="white" if share[v, f] > 8 else "black")
    plt.scatter([2], [1], marker="s", s=500, facecolors="none", edgecolors="k", lw=1.5)
    plt.xticks(range(5), [f"F{i}" for i in range(5)])
    plt.yticks(range(5), [f"V{i}" for i in range(5)])
    plt.xlabel("IV fluid bin →")
    plt.ylabel("vasopressor bin →")
    plt.title("Blueprint Fig. 4 — share (%) of the conservative push-down\n"
              "clinician dose (F2, V1), λf = 0.5, λv = 1; uniform CQL = 4 % each", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT / "fig4_dose_prior.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    fig2_map_penalty()
    fig3_alpha_shape()
    fig4_dose_prior()
    print(np.round(dose_prior(), 1))
