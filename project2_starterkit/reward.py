"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

def distance_reward(completions, answer, **kwargs):
    rewards = []
    for completion, label in zip(completions, answer):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        value = parse_answer(text)
        error = abs(value - int(label))
        if value == INVALID:
            rewards.append(0.0)
        elif error == 0:
            rewards.append(1.0)
        else:
            rewards.append(0.1 + 0.2 / (1 + error / 10))
    return rewards


def _split_credit(text, expr):
    """Score tens/ones multiplication decomposition steps in a completion."""
    nums = re.findall(r'\d+', expr or '')
    if len(nums) != 3 or not re.fullmatch(r'\d+\s*\*\s*\d+\s*-\s*\d+', expr.strip()):
        return None
    a, b, _ = map(int, nums)
    tens, ones = divmod(b, 10)
    if ones == 0:
        # Round multiplier (e.g. 59 * 80): there is no ones term to split off, so credit the direct product.
        if tens == 0:
            return None
        attempted = bool(re.search(rf'\b{a}\s*\*\s*{b}\b', text))
        tens_1d = bool(re.search(rf'\b{a}\s*\*\s*{tens}\s*=\s*{a * tens}\b', text))
        product_ok = bool(attempted and re.search(rf'\b{a}\s*\*\s*{b}\s*=(?:[^\n=]*=)*\s*{a * b}\b', text))
        return attempted, tens_1d, product_ok, product_ok, product_ok
    attempted = bool(re.search(rf'\b{a}\s*\*\s*{tens * 10}\b', text) and re.search(rf'\b{a}\s*\*\s*{ones}\b', text))
    tens_1d = bool(re.search(rf'\b{a}\s*\*\s*{tens}\s*=\s*{a * tens}\b', text))
    p10, p1 = a * tens * 10, a * ones
    tens_10 = bool(
        re.search(rf'\b{a}\s*\*\s*{tens * 10}\s*=\s*{p10}\b', text)
        or (attempted and re.search(rf'=\s*{p10}\s*\+', text))
    )
    ones_ok = bool(
        re.search(rf'\b{a}\s*\*\s*{ones}\s*=\s*{p1}\b', text)
        or (attempted and re.search(rf'\+\s*{p1}\b', text))
    )
    sum_ok = bool(re.search(rf'\b{p10}\s*\+\s*{p1}\s*=\s*{a * b}\b', text))
    return attempted, tens_1d, tens_10, ones_ok, sum_ok


def split_product_reward(completions, answer, expression=None, **kwargs):
    """Reward exact answers and tens/ones partial-product decomposition on N * N - N."""
    exprs = expression if expression is not None else [None] * len(completions)
    rewards = []
    for completion, label, expr in zip(completions, answer, exprs):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        value = parse_answer(text)
        if value == INVALID:
            rewards.append(0.0)
            continue
        target = int(label)
        credit = _split_credit(text, expr)
        if value == target:
            bonus = 0.15 if (credit and credit[0] and credit[2] and credit[3]) else 0.0
            rewards.append(1.0 + bonus)
        elif credit is not None:
            attempted, tens_1d, tens_10, ones_ok, sum_ok = credit
            error = abs(value - target)
            score = (
                0.05
                + (0.10 if attempted else 0.0)
                + (0.15 if tens_1d else 0.0)
                + (0.10 if tens_10 else 0.0)
                + (0.10 if ones_ok else 0.0)
                + (0.10 if sum_ok else 0.0)
                + 0.10 / (1.0 + error / 50.0)
            )
            rewards.append(round(score, 6))
        else:
            error = abs(value - target)
            rewards.append(round(0.1 + 0.2 / (1.0 + error / 10.0), 6))
    return rewards


_STEP_SEGMENT = re.compile(r'[\d\s+\-*()]+')


def _segment_value(segment):
    """Value of one side of an '=' in a working line (integers, + - *, parentheses only), else None."""
    import ast
    segment = segment.strip()
    if not segment or not _STEP_SEGMENT.fullmatch(segment):
        return None
    try:
        tree = ast.parse(segment, mode='eval')
    except SyntaxError:
        return None
    ops = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y}

    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](value(node.left), value(node.right))
        raise ValueError
    try:
        return value(tree)
    except (ValueError, RecursionError):
        return None


def step_checks(text):
    """Training-time check of every '=' step in the working: (steps correct before the first error, total steps)."""
    good = total = 0
    broken = False
    for line in text.strip().splitlines():
        if re.match(r'\s*FINAL\s*:', line, re.I) or '=' not in line:
            continue
        values = [_segment_value(part) for part in line.split('=')]
        for left, right in zip(values, values[1:]):
            total += 1
            ok = left is not None and left == right
            if ok and not broken:
                good += 1
            elif not ok:
                broken = True
    return good, total


def step_reward(completions, answer, **kwargs):
    """Exact answer plus credit for each correct working step up to the first slip (training labels only)."""
    rewards = []
    for completion, label in zip(completions, answer):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        value = parse_answer(text)
        if value == INVALID:
            rewards.append(0.0)
            continue
        good, total = step_checks(text)
        clean = total > 0 and good == total
        if value == int(label):
            rewards.append(1.2 if clean else 1.0)
        else:
            rewards.append(round(0.1 + (0.4 * good / total if total else 0.0), 6))
    return rewards


def messages(expression):
    return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    exact_split = '76 * 9 = 684\n76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'
    exact_inline_split = '76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'
    exact_direct = '76 * 92 = 6992\n6992 - 36 = 6956\nFINAL: 6956'
    good_split_wrong_sub = '76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n6992 - 36 = 6950\nFINAL: 6950'
    wrong_direct = '76 * 92 = 6800\n6800 - 36 = 6764\nFINAL: 6764'
    r_es, r_is, r_ed, r_gs, r_wd, r_inv = split_product_reward(
        [exact_split, exact_inline_split, exact_direct, good_split_wrong_sub, wrong_direct, '76 * 9 = 684'],
        [6956] * 6,
        expression=['76 * 92 - 36'] * 6,
    )
    assert r_es == r_is > r_ed == 1.0 > r_gs > r_wd > r_inv == 0.0
    round_exact = '59 * 80 = 4720\n4720 - 82 = 4638\nFINAL: 4638'
    round_wrong_sub = '59 * 80 = 4720\n4720 - 82 = 4648\nFINAL: 4648'
    round_wrong_product = '59 * 80 = 4520\n4520 - 82 = 4438\nFINAL: 4438'
    round_loop = '59 * 80 = 59 * (80 / 1) = 59 * 80 / 1'
    r_re, r_rs, r_rp, r_rl = split_product_reward(
        [round_exact, round_wrong_sub, round_wrong_product, round_loop],
        [4638] * 4,
        expression=['59 * 80 - 82'] * 4,
    )
    assert r_re > 1.0 > r_rs > r_rp > r_rl == 0.0
    tens_slip = '57 * 79 = 57 * 70 + 57 * 9 = 4090 + 513 = 4603\n4603 - 22 = 4581\nFINAL: 4581'
    tens_ok = '57 * 79 = 57 * 70 + 57 * 9 = 3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481'
    borrow_slip = '57 * 79 = 57 * 70 + 57 * 9 = 3990 + 513 = 4503\n4503 - 22 = 4471\nFINAL: 4471'
    lucky = '57 * 79 = 4000\n4000 - 22 = 4481\nFINAL: 4481'
    assert step_checks(tens_slip) == (1, 4) and step_checks(tens_ok) == (4, 4)
    r_ok, r_lucky, r_borrow, r_tens = step_reward([tens_ok, lucky, borrow_slip, tens_slip], [4481] * 4)
    assert r_ok == 1.2 and r_lucky == 1.0 and 1.0 > r_borrow > r_tens > 0.1
    print('Parser and reward tests passed.')
