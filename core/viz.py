"""
Pitch visualizations powered by mplsoccer.

Each public function accepts a pandas DataFrame whose columns match those
documented in the MCP `visualize` tool description, and returns a
matplotlib Figure. The caller owns the Figure lifecycle (savefig + close).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch, VerticalPitch

# Consistent dark theme used across all charts
_BG = "#1a1a2e"
_LINE = "#c8d6e5"
_GOAL_COLOR = "#ffd700"
_SHOT_COLOR = "#4f9ede"
_NODE_COLOR = "#ffd700"
_EDGE_COLOR = "#4f9ede"


def _dark_pitch(vertical: bool = False) -> tuple:
    """Return (pitch, fig, ax) with a dark StatsBomb-coordinate pitch."""
    cls = VerticalPitch if vertical else Pitch
    pitch = cls(
        pitch_type="statsbomb",
        pitch_color=_BG,
        line_color=_LINE,
        linewidth=1.2,
        goal_type="box",
    )
    figsize = (8, 10) if vertical else (12, 8)
    fig, ax = pitch.draw(figsize=figsize)
    fig.patch.set_facecolor(_BG)
    return pitch, fig, ax


# ---------------------------------------------------------------------------
# Shot map
# ---------------------------------------------------------------------------

def shot_map(df: pd.DataFrame) -> plt.Figure:
    """Scatter plot of shots, gold for goals, blue for saves/misses/blocks.

    Required columns: location_x, location_y
    Optional columns: shot_outcome, shot_statsbomb_xg, team, player
    """
    _require(df, {"location_x", "location_y"})

    pitch, fig, ax = _dark_pitch(vertical=True)

    has_outcome = "shot_outcome" in df.columns
    has_xg = "shot_statsbomb_xg" in df.columns

    goals = df[df["shot_outcome"] == "Goal"] if has_outcome else pd.DataFrame()
    others = df[df["shot_outcome"] != "Goal"] if has_outcome else df

    def _scatter(subset: pd.DataFrame, color: str, zorder: int, label: str):
        if subset.empty:
            return
        sizes = (subset["shot_statsbomb_xg"].clip(0.02, 1.0) * 1200).values if has_xg else 120
        pitch.scatter(
            subset["location_x"], subset["location_y"],
            s=sizes, c=color, edgecolors="white", linewidth=0.7,
            alpha=0.85, zorder=zorder, ax=ax, label=label,
        )

    _scatter(others, _SHOT_COLOR, 4, "Shot")
    _scatter(goals, _GOAL_COLOR, 5, "Goal")

    if not goals.empty or not others.empty:
        ax.legend(
            loc="lower center", facecolor=_BG, labelcolor="white",
            framealpha=0.6, fontsize=9,
        )

    if has_xg and not df.empty:
        total_xg = df["shot_statsbomb_xg"].sum()
        n_goals = len(goals)
        ax.set_title(
            f"Goals: {n_goals}  |  xG: {total_xg:.2f}",
            color=_LINE, fontsize=10, pad=6,
        )

    team_label = _team_label(df)
    fig.suptitle(f"Shot Map — {team_label}", color="white", fontsize=14, y=0.99)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pass network
# ---------------------------------------------------------------------------

def pass_network(df: pd.DataFrame) -> plt.Figure:
    """Node-link diagram: nodes = average player positions, edges = pass count.

    Required columns: player, location_x, location_y
    Optional columns: pass_recipient, team
    """
    _require(df, {"player", "location_x", "location_y"})

    pitch, fig, ax = _dark_pitch(vertical=False)

    avg_pos = df.groupby("player")[["location_x", "location_y"]].mean()

    # Draw edges
    if "pass_recipient" in df.columns:
        pairs = (
            df.dropna(subset=["pass_recipient"])
            .groupby(["player", "pass_recipient"])
            .size()
            .reset_index(name="n")
        )
        max_n = pairs["n"].max() or 1
        for _, row in pairs.iterrows():
            p, r = row["player"], row["pass_recipient"]
            if p in avg_pos.index and r in avg_pos.index:
                lw = max(0.5, (row["n"] / max_n) * 9)
                alpha = max(0.2, row["n"] / max_n * 0.7)
                pitch.lines(
                    avg_pos.loc[p, "location_x"], avg_pos.loc[p, "location_y"],
                    avg_pos.loc[r, "location_x"], avg_pos.loc[r, "location_y"],
                    lw=lw, color=_EDGE_COLOR, alpha=alpha, zorder=3, ax=ax,
                )

    # Draw nodes
    pitch.scatter(
        avg_pos["location_x"], avg_pos["location_y"],
        s=450, c=_NODE_COLOR, edgecolors="white", linewidth=1.5, zorder=5, ax=ax,
    )
    for player, row in avg_pos.iterrows():
        short = _surname(str(player))
        ax.annotate(
            short,
            (row["location_x"], row["location_y"]),
            color="white", fontsize=7.5, ha="center", va="bottom",
            xytext=(0, 9), textcoords="offset points",
            zorder=6,
        )

    team_label = _team_label(df)
    fig.suptitle(f"Pass Network — {team_label}", color="white", fontsize=14, y=0.99)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def heatmap(df: pd.DataFrame) -> plt.Figure:
    """KDE density plot of any event locations.

    Required columns: location_x, location_y
    Optional columns: team, type (used for the title only)
    """
    _require(df, {"location_x", "location_y"})

    pitch, fig, ax = _dark_pitch(vertical=False)

    valid = df.dropna(subset=["location_x", "location_y"])
    if valid.empty:
        raise ValueError("No valid (x, y) coordinates in the data.")

    pitch.kdeplot(
        valid["location_x"], valid["location_y"],
        ax=ax, fill=True, levels=80, cmap="plasma", alpha=0.72, zorder=2,
    )

    parts: list[str] = []
    if "team" in df.columns and not df["team"].isna().all():
        parts.append(str(df["team"].dropna().iloc[0]))
    if "type" in df.columns and not df["type"].isna().all():
        parts.append(str(df["type"].dropna().iloc[0]))
    title = " — ".join(parts) if parts else "Location Heatmap"

    fig.suptitle(title, color="white", fontsize=14, y=0.99)
    ax.set_title(f"{len(valid)} events", color=_LINE, fontsize=9, pad=4)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require(df: pd.DataFrame, cols: set[str]) -> None:
    missing = cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns.tolist())}"
        )


def _team_label(df: pd.DataFrame) -> str:
    if "team" not in df.columns:
        return "Unknown"
    teams = df["team"].dropna().unique().tolist()
    return " vs ".join(str(t) for t in teams[:2]) if teams else "Unknown"


def _surname(full_name: str) -> str:
    """Return the last word of a player name (good enough for pitch labels)."""
    parts = full_name.strip().split()
    return parts[-1] if parts else full_name
