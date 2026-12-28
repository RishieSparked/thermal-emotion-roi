"""
analysis/fatigue.py
====================
STAGE 6 — Cognitive & Physical Fatigue Scoring Engine

Converts per-frame emotion probabilities + IR thermal data into:
  • Cognitive fatigue index  (stress, arousal, fear signals)
  • Physical fatigue index   (sad, disgust, angry signals)
  • Alertness score          (happy, surprise, neutral signals)
  • Fatigue state: ALERT / MILD / MODERATE / SEVERE
  • Temporal smoothing over rolling window
  • Intervention flags for critical states
  • Full session report with 6-panel dashboard

Run standalone:
  python analysis/fatigue.py --demo
"""

import os
import sys
import numpy as np
import collections
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as mgs
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C


# ─────────────────────────────────────────────────────────────────────────────
#  Data container for one frame result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameResult:
    """All fatigue outputs for one analysed frame."""
    frame_id:          int
    timestamp:         float
    emotion_probs:     Dict[str, float]   # {emotion: probability}
    roi_temp_stats:    Dict               # thermal stats per ROI
    thermal_diff:      Dict               # inter-ROI differentials
    cognitive_score:   float              # 0–1, higher = more fatigued
    physical_score:    float              # 0–1
    alertness_score:   float              # 0–1, higher = more alert
    fatigue_state:     str                # ALERT/MILD/MODERATE/SEVERE
    top_emotion:       str
    top_emotion_conf:  float
    dominant_fatigue:  str                # "cognitive"/"physical"/"balanced"
    intervention_flag: bool               # True if immediate action needed
    thermal_bonus_cog: float = 0.0        # IR bonus applied to cognitive
    thermal_bonus_phy: float = 0.0        # IR bonus applied to physical


# ─────────────────────────────────────────────────────────────────────────────
#  Fatigue Scorer
# ─────────────────────────────────────────────────────────────────────────────

class FatigueScorer:
    """
    Per-frame fatigue scoring with rolling temporal smoothing.

    Scoring formula:
      cognitive = stress×0.40 + arousal×0.30 + fear×0.20 + angry×0.10
      physical  = sad×0.35   + disgust×0.30  + angry×0.20 + neutral×0.15
      alertness = happy×0.50 + surprise×0.30 + neutral×0.20

    IR thermal bonus (applied when thermal data available):
      nasal_drop  > 5  → cognitive + 0.12  (vasoconstriction = stress)
      forehead    > 3  → cognitive + 0.10  (sympathetic activation)
      orbital_cool> 4  → physical  + 0.12  (fatigue drooping)
      cheek_asym  > 8  → cognitive + 0.06  (emotional masking)

    Fatigue state thresholds (combined = 0.6×cog + 0.4×phy):
      ALERT    < 0.25
      MILD     0.25–0.40
      MODERATE 0.40–0.55
      SEVERE   ≥ 0.55
    """

    STATE_ORDER = ["ALERT", "MILD", "MODERATE", "SEVERE"]
    THRESHOLDS  = [0.25, 0.40, 0.55]

    def __init__(self, window: int = C.FATIGUE_WINDOW):
        self.window    = window
        self._cog_buf  = collections.deque(maxlen=window)
        self._phy_buf  = collections.deque(maxlen=window)
        self._alt_buf  = collections.deque(maxlen=window)
        self._prev_state = "ALERT"
        self._t0       = time.time()

    def score(
        self,
        frame_id:      int,
        emotion_probs: Dict[str, float],
        roi_temp:      Optional[Dict] = None,
        thermal_diff:  Optional[Dict] = None,
    ) -> FrameResult:
        """Compute full fatigue assessment for one frame."""

        # Raw weighted scores
        cog   = self._weighted(emotion_probs, C.COGNITIVE_WEIGHTS)
        phy   = self._weighted(emotion_probs, C.PHYSICAL_WEIGHTS)
        alert = self._weighted(emotion_probs, C.ALERTNESS_WEIGHTS)

        # IR thermal bonus
        cog_bonus, phy_bonus = self._thermal_bonus(thermal_diff or {})
        cog   = min(1.0, cog   + cog_bonus)
        phy   = min(1.0, phy   + phy_bonus)

        # Rolling window buffer
        self._cog_buf.append(cog)
        self._phy_buf.append(phy)
        self._alt_buf.append(alert)

        # Smoothed scores
        cog_s   = float(np.mean(self._cog_buf))
        phy_s   = float(np.mean(self._phy_buf))
        alert_s = float(np.mean(self._alt_buf))

        # State classification
        state = self._classify(cog_s, phy_s)

        # Dominant dimension
        dominant = "balanced"
        if cog_s > phy_s + 0.10:
            dominant = "cognitive"
        elif phy_s > cog_s + 0.10:
            dominant = "physical"

        # Intervention flag
        combined     = 0.6 * cog_s + 0.4 * phy_s
        intervention = (state == "SEVERE") or (combined > C.COG_THRESHOLD)

        top_emo  = max(emotion_probs, key=emotion_probs.get)
        top_conf = emotion_probs[top_emo]

        return FrameResult(
            frame_id          = frame_id,
            timestamp         = time.time() - self._t0,
            emotion_probs     = emotion_probs,
            roi_temp_stats    = roi_temp or {},
            thermal_diff      = thermal_diff or {},
            cognitive_score   = cog_s,
            physical_score    = phy_s,
            alertness_score   = alert_s,
            fatigue_state     = state,
            top_emotion       = top_emo,
            top_emotion_conf  = top_conf,
            dominant_fatigue  = dominant,
            intervention_flag = intervention,
            thermal_bonus_cog = cog_bonus,
            thermal_bonus_phy = phy_bonus,
        )

    def reset(self):
        """Reset all buffers (new patient / new session)."""
        self._cog_buf.clear()
        self._phy_buf.clear()
        self._alt_buf.clear()
        self._prev_state = "ALERT"
        self._t0 = time.time()

    @staticmethod
    def _weighted(probs: Dict[str, float], weights: Dict[str, float]) -> float:
        return float(sum(weights.get(e, 0) * probs.get(e, 0) for e in weights))

    @staticmethod
    def _thermal_bonus(diff: Dict) -> Tuple[float, float]:
        cog = 0.0
        phy = 0.0
        if diff.get("nasal_drop",    0) > 5:  cog += 0.12
        if diff.get("forehead_rise", 0) > 3:  cog += 0.10
        if diff.get("cheek_asym",    0) > 8:  cog += 0.06
        if diff.get("orbital_cool",  0) > 4:  phy += 0.12
        return min(cog, 0.25), min(phy, 0.20)

    def _classify(self, cog: float, phy: float) -> str:
        combined = 0.6 * cog + 0.4 * phy
        if combined >= self.THRESHOLDS[2]:  state = "SEVERE"
        elif combined >= self.THRESHOLDS[1]: state = "MODERATE"
        elif combined >= self.THRESHOLDS[0]: state = "MILD"
        else:                                state = "ALERT"

        # Hysteresis: prevent rapid downgrading
        curr_idx = self.STATE_ORDER.index(state)
        prev_idx = self.STATE_ORDER.index(self._prev_state)
        if curr_idx < prev_idx:
            if len(self._cog_buf) >= 3:
                recent_combined = [
                    0.6 * c + 0.4 * p
                    for c, p in zip(list(self._cog_buf)[-3:],
                                    list(self._phy_buf)[-3:])
                ]
                if not all(v < self.THRESHOLDS[0] + 0.05 for v in recent_combined):
                    state = self._prev_state

        self._prev_state = state
        return state


# ─────────────────────────────────────────────────────────────────────────────
#  Session Analyser
# ─────────────────────────────────────────────────────────────────────────────

class SessionAnalyser:
    """
    Accumulates FrameResult objects and produces:
    • Console summary report
    • 6-panel session dashboard PNG
    • Alert log
    """

    STATE_COLORS = {
        "ALERT":    "#27ae60",
        "MILD":     "#f1c40f",
        "MODERATE": "#e67e22",
        "SEVERE":   "#e74c3c",
    }

    def __init__(self, patient_id: str = "P001"):
        self.patient_id = patient_id
        self.frames: List[FrameResult] = []
        self.alerts: List[Dict]        = []

    def add(self, result: FrameResult):
        """Add one frame result to the session."""
        self.frames.append(result)
        if result.intervention_flag:
            self.alerts.append({
                "frame_id":  result.frame_id,
                "timestamp": result.timestamp,
                "state":     result.fatigue_state,
                "cog":       result.cognitive_score,
                "phy":       result.physical_score,
            })

    def summary(self) -> Dict:
        if not self.frames:
            return {}
        from collections import Counter
        cog    = [f.cognitive_score  for f in self.frames]
        phy    = [f.physical_score   for f in self.frames]
        alt    = [f.alertness_score  for f in self.frames]
        states = [f.fatigue_state    for f in self.frames]
        emos   = [f.top_emotion      for f in self.frames]
        flags  = [f.intervention_flag for f in self.frames]
        return {
            "patient_id":       self.patient_id,
            "total_frames":     len(self.frames),
            "duration_s":       self.frames[-1].timestamp if self.frames else 0,
            "cognitive_mean":   float(np.mean(cog)),
            "cognitive_peak":   float(np.max(cog)),
            "physical_mean":    float(np.mean(phy)),
            "physical_peak":    float(np.max(phy)),
            "alertness_mean":   float(np.mean(alt)),
            "dominant_emotion": Counter(emos).most_common(1)[0][0],
            "emotion_dist":     dict(Counter(emos)),
            "state_dist":       dict(Counter(states)),
            "severe_pct":       Counter(states).get("SEVERE",   0) / len(states) * 100,
            "moderate_pct":     Counter(states).get("MODERATE", 0) / len(states) * 100,
            "interventions":    sum(flags),
        }

    def print_summary(self):
        s = self.summary()
        if not s:
            print("[Session] No data."); return
        W = 58
        print("\n" + "╔" + "═" * W + "╗")
        print(f"║  IR FATIGUE MONITORING — SESSION REPORT{'':<17}║")
        print(f"║  Patient : {s['patient_id']:<46}║")
        print(f"║  Frames  : {s['total_frames']:<8} Duration: {s['duration_s']:.1f}s{'':<24}║")
        print("╠" + "═" * W + "╣")
        print(f"║  Cognitive fatigue : μ={s['cognitive_mean']:.3f}  peak={s['cognitive_peak']:.3f}{'':<19}║")
        print(f"║  Physical fatigue  : μ={s['physical_mean']:.3f}  peak={s['physical_peak']:.3f}{'':<19}║")
        print(f"║  Alertness         : μ={s['alertness_mean']:.3f}{'':<33}║")
        print(f"║  SEVERE time       : {s['severe_pct']:.1f}%{'':<37}║")
        print(f"║  MODERATE time     : {s['moderate_pct']:.1f}%{'':<37}║")
        print(f"║  Interventions     : {s['interventions']}{'':<36}║")
        print("╠" + "═" * W + "╣")
        print(f"║  Emotion distribution:{'':<35}║")
        for e, cnt in sorted(s["emotion_dist"].items(), key=lambda x: -x[1]):
            pct = cnt / s["total_frames"] * 100
            bar = "█" * int(pct / 3)
            print(f"║    {e:<12} {bar:<18} {pct:>5.1f}%{'':<14}║")
        print("╚" + "═" * W + "╝\n")

    def plot_session(
        self,
        save_path: Optional[str] = None,
        show:      bool = False,
    ):
        """6-panel session dashboard."""
        if not self.frames:
            print("[Session] No frames to plot."); return

        from collections import Counter

        fids   = [f.frame_id       for f in self.frames]
        cog    = [f.cognitive_score for f in self.frames]
        phy    = [f.physical_score  for f in self.frames]
        alert  = [f.alertness_score for f in self.frames]
        states = [f.fatigue_state   for f in self.frames]

        fig = plt.figure(figsize=(20, 13))
        fig.patch.set_facecolor("#07070f")
        gs  = mgs.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)

        # ── Panel 1: Timeline ─────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, :3])
        ax1.set_facecolor("#111125")
        ax1.plot(fids, cog,   color="#e74c3c", lw=2.0, label="Cognitive")
        ax1.plot(fids, phy,   color="#e67e22", lw=2.0, label="Physical")
        ax1.plot(fids, alert, color="#27ae60", lw=1.5, ls="--",
                 alpha=0.8, label="Alertness")
        ax1.axhline(C.COG_THRESHOLD, color="#c0392b", ls=":", lw=1.2,
                    alpha=0.7, label="Cog threshold")
        ax1.axhline(C.PHY_THRESHOLD, color="#d35400", ls=":", lw=1.2,
                    alpha=0.7, label="Phy threshold")

        for fid, st in zip(fids, states):
            ax1.axvspan(fid - 0.5, fid + 0.5, alpha=0.07,
                        color=self.STATE_COLORS.get(st, "grey"), lw=0)

        ax1.set_xlim(fids[0], fids[-1])
        ax1.set_ylim(0, 1.05)
        ax1.set_xlabel("Frame", color="white")
        ax1.set_ylabel("Score", color="white")
        ax1.set_title("Fatigue & Alertness Timeline",
                      color="white", fontsize=12, fontweight="bold")
        ax1.legend(fontsize=7.5, ncol=3, facecolor="#1a1a2e",
                   labelcolor="white", edgecolor="#333")
        ax1.tick_params(colors="white")
        ax1.grid(alpha=0.12, color="white")
        for sp in ax1.spines.values(): sp.set_color("#333")

        # ── Panel 2: State pie ────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[0, 3])
        ax2.set_facecolor("#111125")
        sc   = Counter(states)
        cols = [self.STATE_COLORS[s] for s in sc.keys()]
        ax2.pie(sc.values(), labels=sc.keys(), colors=cols,
                autopct="%1.0f%%", startangle=90,
                textprops={"color": "white", "fontsize": 8},
                wedgeprops={"edgecolor": "#07070f", "linewidth": 1.5})
        ax2.set_title("State Distribution", color="white",
                      fontsize=10, fontweight="bold")

        # ── Panel 3: Emotion heatmap ──────────────────────────────────────
        ax3 = fig.add_subplot(gs[1, :])
        ax3.set_facecolor("#111125")
        mat = np.array([[f.emotion_probs.get(e, 0) for e in C.EMOTIONS]
                        for f in self.frames]).T
        im  = ax3.imshow(mat, aspect="auto", cmap="inferno",
                         extent=[fids[0], fids[-1], -0.5, len(C.EMOTIONS) - 0.5],
                         vmin=0, vmax=1)
        ax3.set_yticks(range(len(C.EMOTIONS)))
        ax3.set_yticklabels(C.EMOTIONS, fontsize=8, color="white")
        ax3.set_xlabel("Frame", color="white")
        ax3.set_title("Emotion Probability Heatmap",
                      color="white", fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax3, fraction=0.015, pad=0.01)
        ax3.tick_params(colors="white")

        # ── Panel 4: Emotion bar ──────────────────────────────────────────
        ax4 = fig.add_subplot(gs[2, :2])
        ax4.set_facecolor("#111125")
        ec   = Counter([f.top_emotion for f in self.frames])
        emos = list(ec.keys())
        cnts = list(ec.values())
        cols4 = plt.cm.Set2(np.linspace(0, 1, len(emos)))
        bars = ax4.barh(emos, cnts, color=cols4, edgecolor="none")
        for bar, cnt in zip(bars, cnts):
            ax4.text(cnt + 0.3, bar.get_y() + bar.get_height() / 2,
                     str(cnt), va="center", fontsize=8, color="white")
        ax4.set_xlabel("Frame count", color="white")
        ax4.set_title("Top Emotion Distribution", color="white",
                      fontsize=10, fontweight="bold")
        ax4.tick_params(colors="white")
        for sp in ax4.spines.values(): sp.set_color("#333")

        # ── Panel 5: ROI radar (last frame) ──────────────────────────────
        ax5 = fig.add_subplot(gs[2, 2], polar=True)
        ax5.set_facecolor("#111125")
        last_temp = self.frames[-1].roi_temp_stats
        if last_temp:
            rnames = [r for r in C.ROI_ORDER if r in last_temp]
            means  = [last_temp[r]["mean"] for r in rnames]
            mn, mx = min(means), max(means)
            norm   = [(v - mn) / (mx - mn + 1e-6) for v in means]
            angles = np.linspace(0, 2*np.pi, len(rnames), endpoint=False).tolist()
            norm_c = norm + norm[:1]; angles_c = angles + angles[:1]
            ax5.plot(angles_c, norm_c, "o-", color="#e74c3c", lw=2)
            ax5.fill(angles_c, norm_c, alpha=0.3, color="#e74c3c")
            ax5.set_xticks(angles)
            ax5.set_xticklabels(rnames, fontsize=7, color="white")
            ax5.tick_params(colors="white")
        ax5.set_title("Thermal ROI\n(last frame)", color="white",
                      fontsize=9, fontweight="bold", pad=15)

        # ── Panel 6: Fatigue scatter ──────────────────────────────────────
        ax6 = fig.add_subplot(gs[2, 3])
        ax6.set_facecolor("#111125")
        sc_colors = [self.STATE_COLORS.get(s, "grey") for s in states]
        ax6.scatter(phy, cog, c=sc_colors, s=12, alpha=0.7, edgecolors="none")
        ax6.axhline(C.COG_THRESHOLD, color="#e74c3c", ls="--", lw=0.8)
        ax6.axvline(C.PHY_THRESHOLD, color="#e67e22", ls="--", lw=0.8)
        ax6.set_xlabel("Physical Fatigue", color="white", fontsize=8)
        ax6.set_ylabel("Cognitive Fatigue", color="white", fontsize=8)
        ax6.set_title("Fatigue Space", color="white",
                      fontsize=10, fontweight="bold")
        ax6.tick_params(colors="white")
        for sp in ax6.spines.values(): sp.set_color("#333")
        handles = [mpatches.Patch(color=v, label=k)
                   for k, v in self.STATE_COLORS.items()]
        ax6.legend(handles=handles, fontsize=6.5,
                   facecolor="#1a1a2e", labelcolor="white",
                   edgecolor="#333")

        fig.suptitle(
            f"IR Human Monitoring — Full Session Report  |  "
            f"Patient: {self.patient_id}  |  "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M')}",
            color="white", fontsize=13, fontweight="bold", y=1.01
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Session] Report saved → {save_path}")
        if show:
            plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fatigue Scoring Engine Demo"
    )
    import argparse
    parser.add_argument("--demo", action="store_true",
                        help="Run with synthetic data")
    args = parser.parse_args()

    if args.demo:
        print("[Demo] Running fatigue scoring with synthetic data ...")
        scorer  = FatigueScorer(window=10)
        session = SessionAnalyser(patient_id="DEMO_001")

        np.random.seed(42)
        for i in range(50):
            probs = {e: float(v) for e, v in
                     zip(C.EMOTIONS, np.random.dirichlet([1]*C.N_EMOTIONS))}
            # Simulate rising stress
            probs["stress"]  = min(1.0, probs["stress"]  + i * 0.01)
            probs["arousal"] = min(1.0, probs["arousal"] + i * 0.005)
            total = sum(probs.values())
            probs = {k: v/total for k, v in probs.items()}

            diff = {
                "nasal_drop":    8.0 + i * 0.2,
                "orbital_cool":  5.0,
                "forehead_rise": 4.0 + i * 0.1,
                "cheek_asym":    2.0,
            }
            temp = {r: {"mean": 130 + np.random.randn()*5,
                        "std": 5.0}
                    for r in C.ROI_ORDER}

            result = scorer.score(i, probs, temp, diff)
            session.add(result)

            if i % 10 == 0:
                print(f"  Frame {i:3d}: {result.top_emotion:<12} "
                      f"cog={result.cognitive_score:.3f} "
                      f"phy={result.physical_score:.3f} "
                      f"state={result.fatigue_state}")

        session.print_summary()
        session.plot_session(
            save_path=str(C.OUTPUT_DIR / "demo_session_report.png")
        )
        print(f"\n[Demo] Done. Check outputs/ folder.")
    else:
        parser.print_help()
