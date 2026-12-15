"""Shared answer parser, GRPO reward, and rollout group-metric tracker; no GPU dependencies."""
import re

INVALID = -999999

# Rolling buffer flushed by TrainerCallback at each logging step
_STEP_METRICS = []
_GROUP_SIZE = 8


def set_reward_group_size(group_size):
    global _GROUP_SIZE
    _GROUP_SIZE = max(1, int(group_size))


def pop_step_metrics():
    """Return averaged custom rollout metrics since last log step and clear buffer."""
    global _STEP_METRICS
    if not _STEP_METRICS:
        return {}
    keys = _STEP_METRICS[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in _STEP_METRICS if m[k] is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 6)
    _STEP_METRICS = []
    return out


def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', lines[-1], re.I)
    if not match:
        return INVALID
    return int(match.group(1))


def arithmetic_reward(completions, answer, difficulty="all", **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    if isinstance(difficulty, str):
        difficulty = [difficulty] * len(texts)

    rewards = []
    valid_flags = []
    exact_flags = []
    hard_decomp_flags = []
    diff_rewards = {'easy': [], 'medium': [], 'hard': []}

    for t, a, d in zip(texts, answer, difficulty):
        pred = parse_answer(t)
        is_valid = pred != INVALID
        is_exact = pred == int(a)
        is_decomposed = ('+' in t and t.count('=') >= 3)

        if is_exact:
            eq_count = t.count('=')
            len_penalty = max(0, len(t) - 180) * 0.001
            if d == "hard":
                # Strongly reward true tens/ones decomposition ('+' and >= 3 '=' steps)
                # over single-hop 2-digit x 2-digit multiplication
                if is_decomposed:
                    base = 1.0
                elif eq_count >= 2:
                    base = 0.65
                else:
                    base = 0.50
            elif d in ("easy", "medium"):
                base = 1.0 if eq_count >= 1 else 0.85
            else:
                base = 1.0
            r_val = max(0.4, base - len_penalty)
        elif is_valid:
            # Slight extra credit for attempting '+' decomposition so hard groups have non-zero variance
            r_val = 0.15 if ('+' in t and t.count('=') >= 2) else 0.1
        else:
            r_val = 0.0

        rewards.append(r_val)
        valid_flags.append(1.0 if is_valid else 0.0)
        exact_flags.append(1.0 if is_exact else 0.0)
        if d == "hard":
            hard_decomp_flags.append(1.0 if is_decomposed else 0.0)
        if d in diff_rewards:
            diff_rewards[d].append(r_val)

    # Compute fraction of prompt groups with any non-zero reward difference (GRPO learning signal)
    g = _GROUP_SIZE
    if len(rewards) >= g and len(rewards) % g == 0:
        groups = [rewards[i:i + g] for i in range(0, len(rewards), g)]
        diff_groups = sum(1 for grp in groups if (max(grp) - min(grp)) > 1e-6)
        frac_diff = diff_groups / len(groups)
    else:
        frac_diff = 1.0 if (rewards and (max(rewards) - min(rewards)) > 1e-6) else 0.0

    _STEP_METRICS.append({
        'mean_reward': sum(rewards) / max(1, len(rewards)),
        'frac_groups_reward_diff': frac_diff,
        'parse_valid_rate': sum(valid_flags) / max(1, len(valid_flags)),
        'exact_match_rate': sum(exact_flags) / max(1, len(exact_flags)),
        'hard_decomposed_rate': (sum(hard_decomp_flags) / len(hard_decomp_flags)) if hard_decomp_flags else None,
        'reward_easy': (sum(diff_rewards['easy']) / len(diff_rewards['easy'])) if diff_rewards['easy'] else None,
        'reward_medium': (sum(diff_rewards['medium']) / len(diff_rewards['medium'])) if diff_rewards['medium'] else None,
        'reward_hard': (sum(diff_rewards['hard']) / len(diff_rewards['hard'])) if diff_rewards['hard'] else None,
    })
    return rewards


def messages(expression):
    return [{
        'role': 'user',
        'content': (
            f'Calculate {expression}. Use standard order of operations. '
            'Always write brief step-by-step equations using = before the final line. '
            'For 2-digit A * B, split B into tens and ones: '
            'A * B_tens = P1, A * B_ones = P2, P1 + P2 = P, then P - C = ANS. '
            'End with a separate line FINAL: followed by the integer answer.'
        )
    }]


if __name__ == '__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
        assert parse_answer(text) == INVALID
    assert arithmetic_reward(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.1, 0.0]
    assert arithmetic_reward(
        ['66 * 70 = 4620\n66 * 8 = 528\n4620 + 528 = 5148\n5148 - 26 = 5122\nFINAL: 5122'],
        [5122],
        ['hard'],
    ) == [1.0]
    assert arithmetic_reward(
        ['66 * 78 - 26 = 5148 - 26 = 5122\nFINAL: 5122'],
        [5122],
        ['hard'],
    ) == [0.65]
    pop_step_metrics()
    print('Parser and reward tests passed.')
