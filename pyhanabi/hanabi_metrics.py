"""
hanabi_metrics.py
─────────────────
Pace and Efficiency shaped-reward helpers for R3D2 training.

Both metrics are decoded entirely from the canonical observation vector
(`batch.obs["priv_s"]`) stored in the replay buffer, so no C++ changes are
required.

Canonical observation layout (from canonical_encoders.cc)
──────────────────────────────────────────────────────────
Section            Bits                             Encoding
───────────────────────────────────────────────────────────
Hands (others)     (P-1)*H*C*R + P                 one-hot per card + missing-card flag
Deck size          max_deck - P*H                  thermometer (bit i=1 iff deck > i)
Fireworks          C*R                             one-hot per colour (all-zero if not scored)
Info tokens        max_info                        thermometer
Life tokens        max_life                        thermometer
...                (history, knowledge, etc.)      not used here

Where  P = num_players,  H = hand_size,  C = num_colors,  R = num_ranks.

Standard 2-P game:
  max_deck = 2*C*R = 50,  hands_len = 127,  deck_bits = 40,
  fireworks at 167, info at 192, life at 200.

Metrics
───────
Pace (Hanabi Live definition)
  pace = current_score + cards_in_deck + num_players − max_score
  > 0  →  buffer: can still afford this many discards while reaching max score
  = 0  →  must play a card on every remaining turn to achieve max score
  < 0  →  max score is mathematically impossible

Efficiency (simplified)
  clues_used_or_lost = (max_info − info_tokens) + (max_life − life_tokens)
  efficiency = current_score / max(1, clues_used_or_lost)
  This counts each hint token spent AND each misplay as one "clue cost".

Shaped rewards added to batch.reward in r2d2.loss()
  pace_bonus      = clamp(pace / num_players,  −1, +1)
  efficiency_bonus = clamp(efficiency / 1.5,    0,  +1)
"""

import torch


# ─── Observation decoding ─────────────────────────────────────────────────────

def _offsets(num_player: int, num_color: int, num_rank: int,
             hand_size: int, max_info: int) -> dict:
    """Return a dict of byte-offsets for each section in the canonical obs."""
    # max_deck_size: standard Hanabi rank distribution is
    #   rank 1 → 3 copies, ranks 2–(R-1) → 2 copies, rank R → 1 copy
    # which sums to 3 + 2*(R-2) + 1 = 2*R per colour, so:
    max_deck = 2 * num_color * num_rank
    hands_len = (num_player - 1) * hand_size * num_color * num_rank + num_player
    deck_bits = max_deck - num_player * hand_size

    return {
        "hands_end":  hands_len,
        "deck_start": hands_len,
        "deck_bits":  deck_bits,
        "fw_start":   hands_len + deck_bits,
        "fw_len":     num_color * num_rank,
        "info_start": hands_len + deck_bits + num_color * num_rank,
        "life_start": hands_len + deck_bits + num_color * num_rank + max_info,
    }


def decode_board_state(
    priv_s: torch.Tensor,
    num_player: int,
    num_color: int,
    num_rank: int,
    hand_size: int,
    max_info: int,
    max_life: int,
):
    """
    Decode scalar game-state features from the canonical observation tensor.

    Parameters
    ----------
    priv_s : Tensor of shape [..., obs_dim]
        The canonical binary observation vector as stored in the replay buffer
        under the key "priv_s".
    num_player, num_color, num_rank, hand_size, max_info, max_life : int
        Must match the game configuration used during data collection.

    Returns
    -------
    deck_size, current_score, info_tokens, life_tokens : Tensor of shape [...]
        All are float tensors on the same device as priv_s.
    """
    off = _offsets(num_player, num_color, num_rank, hand_size, max_info)

    # ── Deck size (thermometer: the number of leading 1s equals deck_size) ──
    deck_size = priv_s[..., off["deck_start"] : off["deck_start"] + off["deck_bits"]].sum(-1)

    # ── Current score from fireworks (one-hot per colour) ──────────────────
    fw_enc = priv_s[..., off["fw_start"] : off["fw_start"] + off["fw_len"]]
    # reshape: [..., num_color, num_rank]
    fw_enc = fw_enc.reshape(*priv_s.shape[:-1], num_color, num_rank)
    # a colour with no card played has all-zero bits; skip argmax for those
    fw_any = (fw_enc.sum(-1) > 0).float()               # [..., num_color]
    fw_val = (fw_enc.argmax(-1) + 1).float() * fw_any   # 0 if unscored, else rank achieved
    current_score = fw_val.sum(-1)                       # [...]

    # ── Information tokens (thermometer) ───────────────────────────────────
    info_tokens = priv_s[..., off["info_start"] : off["info_start"] + max_info].sum(-1)

    # ── Life tokens (thermometer) ───────────────────────────────────────────
    life_tokens = priv_s[..., off["life_start"] : off["life_start"] + max_life].sum(-1)

    return deck_size.float(), current_score.float(), info_tokens.float(), life_tokens.float()


# ─── Metric formulas ──────────────────────────────────────────────────────────

def compute_pace(
    current_score: torch.Tensor,
    deck_size: torch.Tensor,
    num_player: int,
    max_score: int,
) -> torch.Tensor:
    """
    pace = current_score + cards_in_deck + num_players − max_score

    A positive pace means there is still a buffer of discards available before
    reaching max_score becomes impossible.  At pace = 0, every remaining turn
    must be a play.  Negative pace means the maximum achievable score has
    already dropped below the theoretical maximum (this occurs when all copies
    of some card are gone).

    Note: we use the fixed theoretical max_score = num_color * num_rank rather
    than the state-specific MaxPossibleScore() since the latter is unavailable
    from the stored observation.
    """
    return current_score + deck_size + float(num_player) - float(max_score)


def compute_efficiency(
    current_score: torch.Tensor,
    info_tokens: torch.Tensor,
    life_tokens: torch.Tensor,
    max_info: int,
    max_life: int,
) -> torch.Tensor:
    """
    Simplified efficiency = current_score / max(1, clues_used_or_lost)

    clues_used_or_lost = (max_info − info_tokens) + (max_life − life_tokens)
      • (max_info − info_tokens):  hint tokens spent so far (net of any
        returned via successful discards / completions).
      • (max_life − life_tokens):  misplays that occurred, each costing one
        "clue opportunity" per the Hanabi Live definition.

    The denominator is clamped to ≥ 1 to avoid division by zero at the start
    of the game when no clues have been used.
    """
    clues_used = (float(max_info) - info_tokens) + (float(max_life) - life_tokens)
    return current_score / clues_used.clamp(min=1.0)


# ─── Combined shaped-reward helper ───────────────────────────────────────────

def compute_metric_bonuses(
    priv_s: torch.Tensor,
    num_player: int,
    num_color: int,
    num_rank: int,
    hand_size: int,
    max_info: int,
    max_life: int,
):
    """
    Compute normalised pace and efficiency bonus tensors.

    Parameters
    ----------
    priv_s : Tensor of shape [seq_len, batch, obs_dim]
        Canonical observation tensors on the training device.
    ... game configuration integers ...

    Returns
    -------
    pace_bonus : Tensor [seq_len, batch], values in [−1, +1]
        Normalised by num_players so the absolute range is meaningful across
        different player-count settings.  Positive → healthy pace buffer;
        negative → score-ceiling has been lowered below max.

    eff_bonus : Tensor [seq_len, batch], values in [0, +1]
        Normalised by 1.5 (a typical good-game efficiency for 2-player Hanabi).
        Values above 1 are clamped.
    """
    max_score = num_color * num_rank

    deck_size, current_score, info_tokens, life_tokens = decode_board_state(
        priv_s, num_player, num_color, num_rank, hand_size, max_info, max_life
    )

    # Pace: normalise so each unit of "discard buffer" is worth 1/num_players
    pace = compute_pace(current_score, deck_size, num_player, max_score)
    pace_bonus = torch.clamp(pace / float(num_player), -1.0, 1.0)

    # Efficiency: normalise assuming peak good-play efficiency ≈ 1.5
    efficiency = compute_efficiency(current_score, info_tokens, life_tokens, max_info, max_life)
    eff_bonus = torch.clamp(efficiency / 1.5, 0.0, 1.0)

    return pace_bonus, eff_bonus


# ─── Quick self-test (run as __main__) ───────────────────────────────────────

if __name__ == "__main__":
    # Construct a minimal synthetic observation for 2-player standard Hanabi
    # and verify the decoded values match what we put in.
    num_player, num_color, num_rank, hand_size = 2, 5, 5, 5
    max_info, max_life = 8, 3

    off = _offsets(num_player, num_color, num_rank, hand_size, max_info)
    obs_dim = off["life_start"] + max_life  # at minimum; real obs is longer
    obs = torch.zeros(obs_dim)

    # Set deck_size = 15 (15 leading 1-bits in thermometer)
    target_deck = 15
    obs[off["deck_start"] : off["deck_start"] + target_deck] = 1.0

    # Set fireworks: R=2, Y=1, G=3, W=0, B=0  → score = 6
    # colour 0 (R): one-hot at rank 1 (0-indexed) → bit 1
    # colour 1 (Y): one-hot at rank 0             → bit 0
    # colour 2 (G): one-hot at rank 2             → bit 2
    fs = off["fw_start"]
    obs[fs + 0 * num_rank + 1] = 1.0  # R=2
    obs[fs + 1 * num_rank + 0] = 1.0  # Y=1
    obs[fs + 2 * num_rank + 2] = 1.0  # G=3

    # Set info_tokens = 5
    target_info = 5
    obs[off["info_start"] : off["info_start"] + target_info] = 1.0

    # Set life_tokens = 2
    target_life = 2
    obs[off["life_start"] : off["life_start"] + target_life] = 1.0

    # Decode and check
    obs_batched = obs.unsqueeze(0).unsqueeze(0)  # [1, 1, obs_dim]
    deck, score, info, life = decode_board_state(
        obs_batched, num_player, num_color, num_rank, hand_size, max_info, max_life
    )

    assert deck.item() == target_deck,  f"deck: got {deck.item()}, expected {target_deck}"
    assert score.item() == 6.0,         f"score: got {score.item()}, expected 6.0"
    assert info.item() == target_info,  f"info: got {info.item()}, expected {target_info}"
    assert life.item() == target_life,  f"life: got {life.item()}, expected {target_life}"

    # Check pace
    pace = compute_pace(score, deck, num_player, max_score=25)
    expected_pace = 6 + 15 + 2 - 25  # = -2
    assert abs(pace.item() - expected_pace) < 1e-4, f"pace: got {pace.item()}, expected {expected_pace}"

    # Check efficiency
    eff = compute_efficiency(score, info, life, max_info, max_life)
    expected_eff = 6.0 / ((8 - 5) + (3 - 2))  # = 6/4 = 1.5
    assert abs(eff.item() - expected_eff) < 1e-4, f"eff: got {eff.item()}, expected {expected_eff}"

    print("All hanabi_metrics self-tests passed.")
    print(f"  deck_size={deck.item():.0f}, score={score.item():.0f}, "
          f"info_tokens={info.item():.0f}, life_tokens={life.item():.0f}")
    print(f"  pace={pace.item():.1f}, efficiency={eff.item():.3f}")
