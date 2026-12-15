"""Single-GPU LoRA + two-pass rejection-sampled SFT + curriculum GRPO training, evaluation, and plotting."""
import argparse, csv, json, math, time
from pathlib import Path
from reward import messages, parse_answer, pop_step_metrics, set_reward_group_size

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime.')
    # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation='sdpa'
    ).to('cuda')
    return model, tok, bf16


def select_target_modules(rank):
    """Pick the richest LoRA module set (including MLP layers when rank allows) within CAP."""
    # Qwen2.5-0.5B-Instruct dimensions: L=24, H=896, kv_dim=128, inter=4864
    L, H, kv_dim, inter = 24, 896, 128, 4864
    per_rank = {
        'q_proj': L * (H + H),
        'k_proj': L * (H + kv_dim),
        'v_proj': L * (H + kv_dim),
        'o_proj': L * (H + H),
        'gate_proj': L * (H + inter),
        'up_proj': L * (H + inter),
        'down_proj': L * (inter + H),
    }
    candidates = [
        ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        ['q_proj', 'v_proj', 'gate_proj', 'up_proj', 'down_proj'],
        ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        ['q_proj', 'v_proj'],
    ]
    for mods in candidates:
        if rank * sum(per_rank[m] for m in mods) <= CAP:
            return mods
    return ['q_proj', 'v_proj']


def collect_verified_cot(model, tok, rows, samples_per_prompt=8, gen_batch=32):
    """Generate model completions and keep those matching ground-truth train labels, preferring decomposed steps."""
    import torch

    model.eval()
    model.config.use_cache = True
    verified = []
    stats = {'total_prompts': len(rows), 'accepted_prompts': 0, 'hard_total': 0, 'hard_decomposed': 0}

    for i in range(0, len(rows), gen_batch):
        batch = rows[i:i + gen_batch]
        prompts = [
            tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        prompt_len = inputs['input_ids'].shape[1]
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                num_return_sequences=samples_per_prompt,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        texts = tok.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)
        for idx, r in enumerate(batch):
            if r['difficulty'] == 'hard':
                stats['hard_total'] += 1
            target_ans = int(r['answer'])
            cands = texts[idx * samples_per_prompt:(idx + 1) * samples_per_prompt]
            valid_cands = [t.strip() for t in cands if parse_answer(t) == target_ans and '=' in t]
            if not valid_cands:
                continue
            stats['accepted_prompts'] += 1
            if r['difficulty'] == 'hard':
                # Prefer true tens/ones decomposition ('+' and >= 3 '=' steps) over single-step guesses
                decomposed = [t for t in valid_cands if '+' in t and t.count('=') >= 3]
                if decomposed:
                    stats['hard_decomposed'] += 1
                chosen_pool = decomposed if decomposed else valid_cands
                best = min(chosen_pool, key=len)
                reps = 4 if decomposed else 1
            else:
                best = min(valid_cands, key=len)
                reps = 1
            for _ in range(reps):
                verified.append((prompts[idx], best))

    model.config.use_cache = False
    return verified, stats


def run_sft_steps(model, tok, verified, steps, lr_start, lr_end, stage_name, step_offset=0, batch_size=8):
    import torch
    from torch.utils.data import DataLoader

    logs = []
    if not verified or steps <= 0:
        return logs
    examples = []
    for prompt_txt, target_txt in verified:
        p_ids = tok(prompt_txt, add_special_tokens=False).input_ids
        t_ids = tok(target_txt + tok.eos_token, add_special_tokens=False).input_ids
        examples.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))

    def collate(batch):
        max_len = max(len(x[0]) for x in batch)
        ids = [x[0] + [tok.pad_token_id] * (max_len - len(x[0])) for x in batch]
        lbl = [x[1] + [-100] * (max_len - len(x[1])) for x in batch]
        msk = [[1] * len(x[0]) + [0] * (max_len - len(x[0])) for x in batch]
        return (
            torch.tensor(ids, device='cuda'),
            torch.tensor(msk, device='cuda'),
            torch.tensor(lbl, device='cuda'),
        )

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr_start, weight_decay=0.01)
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=collate)
    it = iter(loader)

    for step in range(steps):
        try:
            input_ids, attention_mask, labels = next(it)
        except StopIteration:
            it = iter(loader)
            input_ids, attention_mask, labels = next(it)
        frac = step / max(1, steps)
        cur_lr = lr_end + (lr_start - lr_end) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr
        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        opt.zero_grad()

        global_step = step_offset + step + 1
        loss_val = float(loss.detach())
        logs.append({
            'step': global_step,
            'stage': stage_name,
            'loss': round(loss_val, 6),
            'lr': round(cur_lr, 8),
            'grad_norm': round(grad_norm, 4),
        })
        if global_step % 10 == 0 or step == 0 or step == steps - 1:
            print(f'[{stage_name}] step={global_step:3d} loss={loss_val:.5f} lr={cur_lr:.2e}')
    return logs


def sft_warmstart(model, tok, rows, steps, lr):
    """Two-pass rejection-sampled SFT warm-start with full step-by-step logging."""
    half = max(1, steps // 2)
    # Pass 1 (S1): learn decomposed format across all rows
    verified_1, stats_1 = collect_verified_cot(model, tok, rows, samples_per_prompt=8, gen_batch=32)
    print(f'SFT Pass 1 (S1) verified pairs: {len(verified_1)} | stats={stats_1}')
    logs_1 = run_sft_steps(model, tok, verified_1, steps=half, lr_start=lr, lr_end=lr * 0.5, stage_name='S1', step_offset=0)

    # Pass 2 (S2): re-sample hard rows with Pass-1 model so many more decomposed hard solutions are harvested
    hard_rows = [r for r in rows if r['difficulty'] == 'hard']
    other_rows = [r for r in rows if r['difficulty'] != 'hard']
    verified_hard, stats_2h = collect_verified_cot(model, tok, hard_rows, samples_per_prompt=16, gen_batch=32)
    verified_other, stats_2o = collect_verified_cot(model, tok, other_rows, samples_per_prompt=4, gen_batch=32)
    verified_2 = verified_hard + verified_other
    print(f'SFT Pass 2 (S2) verified pairs: {len(verified_2)} (hard weighted: {len(verified_hard)})')
    logs_2 = run_sft_steps(
        model, tok, verified_2, steps=steps - half, lr_start=lr * 0.5, lr_end=lr * 0.1, stage_name='S2', step_offset=half
    )
    return logs_1 + logs_2, {'pass1': stats_1, 'pass2_hard': stats_2h, 'pass2_other': stats_2o}


def make_grpo_dataset(rows, hard_weight=1):
    from datasets import Dataset
    weighted = [
        r for r in rows for _ in (range(hard_weight) if r['difficulty'] == 'hard' else range(1))
    ]
    return Dataset.from_list([
        {'prompt': messages(r['expression']), 'answer': int(r['answer']), 'difficulty': r['difficulty']}
        for r in weighted
    ])


def make_grpo_logger_callback(stage_name, step_offset=0):
    from transformers import TrainerCallback

    class RolloutMetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            extra = pop_step_metrics()
            logs.update(extra)
            logs['stage'] = stage_name
            logs['global_grpo_step'] = step_offset + state.global_step

    return RolloutMetricsCallback()


def train(a):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward

    set_seed(a.seed)
    model, tok, bf16 = load_base()
    target_modules = select_target_modules(a.rank)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type='CAUSAL_LM',
            r=a.rank,
            lora_alpha=4 * a.rank,
            target_modules=target_modules,
            lora_dropout=0.0,
            bias='none',
        ),
    )
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Target modules: {target_modules} | Trainable parameters: {n:,}')
    assert 0 < n <= CAP

    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))

    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    a.output.mkdir(parents=True, exist_ok=True)

    # Optional SFT warm-start (saved separately so GRPO's contribution can be evaluated independently)
    sft_history, sft_rejection_stats = [], {}
    if a.sft_steps > 0:
        sft_history, sft_rejection_stats = sft_warmstart(model, tok, rows, steps=a.sft_steps, lr=a.lr)
        model.save_pretrained(str(a.output / 'adapter_sft'))
        tok.save_pretrained(str(a.output / 'adapter_sft'))
        (a.output / 'sft_history.json').write_text(json.dumps(sft_history, indent=2))

    # Two-stage GRPO curriculum:
    # Stage 1 (25% steps): balanced easy/medium/hard to lock in carries across all operations.
    # Stage 2 (75% steps): 4x hard + 1x easy/medium replay to eliminate 2-digit x 2-digit carry errors.
    stage1_steps = max(1, a.steps // 4)
    stage2_steps = max(1, a.steps - stage1_steps)
    num_gens = 8
    set_reward_group_size(num_gens)
    pop_step_metrics()

    ds_stage1 = make_grpo_dataset(rows, hard_weight=1)
    ds_stage2 = make_grpo_dataset(rows, hard_weight=4)

    # 8 completions per prompt; 8 completions per microbatch -> 4 unique prompts per optimizer step.
    cfg1 = GRPOConfig(
        output_dir=str(a.output / 'stage1'),
        max_steps=stage1_steps,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        num_generations=num_gens,
        max_prompt_length=160,
        max_completion_length=128,
        learning_rate=a.lr * 0.5,
        lr_scheduler_type='constant',
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.01,
        loss_type='grpo',
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False,
        logging_steps=5,
        save_strategy='no',
        report_to='none',
        remove_unused_columns=False,
        seed=a.seed,
    )
    trainer1 = GRPOTrainer(
        model=model,
        args=cfg1,
        processing_class=tok,
        reward_funcs=arithmetic_reward,
        train_dataset=ds_stage1,
        callbacks=[make_grpo_logger_callback('GRPO-1', step_offset=0)],
    )
    trainer1.train()

    cfg2 = GRPOConfig(
        output_dir=str(a.output),
        max_steps=stage2_steps,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        num_generations=num_gens,
        max_prompt_length=160,
        max_completion_length=128,
        learning_rate=a.lr * 0.4,
        lr_scheduler_type='cosine',
        warmup_ratio=0.03,
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.01,
        loss_type='grpo',
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False,
        logging_steps=5,
        save_strategy='no',
        report_to='none',
        remove_unused_columns=False,
        seed=a.seed + 1,
    )
    trainer2 = GRPOTrainer(
        model=model,
        args=cfg2,
        processing_class=tok,
        reward_funcs=arithmetic_reward,
        train_dataset=ds_stage2,
        callbacks=[make_grpo_logger_callback('GRPO-2', step_offset=stage1_steps)],
    )
    trainer2.train()

    trainer2.save_model(str(a.output / 'adapter'))
    tok.save_pretrained(str(a.output / 'adapter'))

    # Normalize step numbers across Stage 1 and Stage 2 in combined history.json
    hist1 = [dict(entry) for entry in trainer1.state.log_history]
    hist2 = []
    for entry in trainer2.state.log_history:
        e = dict(entry)
        if 'step' in e:
            e['step'] = stage1_steps + e['step']
        hist2.append(e)
    history = hist1 + hist2
    (a.output / 'history.json').write_text(json.dumps(history, indent=2))

    stats = {
        'model': MODEL,
        'trainable_parameters': n,
        'parameter_cap': CAP,
        'rank': a.rank,
        'lora_alpha': 4 * a.rank,
        'target_modules': target_modules,
        'sft_steps': a.sft_steps,
        'sft_rejection_stats': sft_rejection_stats,
        'grpo_steps': a.steps,
        'grpo_stage1_steps': stage1_steps,
        'grpo_stage2_steps': stage2_steps,
        'num_generations': num_gens,
        'seconds': round(time.monotonic() - start, 2),
        'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3),
        'gpu': torch.cuda.get_device_name(),
        'steps': a.steps,
        'seed': a.seed,
    }
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # Automatically generate report figures at the end of training
    generate_plots(run_dir=a.output, out_dir=a.output)


def predict(a):
    import torch
    from peft import PeftModel

    model, tok, _ = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    model.config.use_cache = True
    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    preds = []
    traces = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [
            tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t)
            preds.append({'id': r['id'], 'answer': pred})
            traces.append({
                'id': r['id'],
                'expression': r['expression'],
                'difficulty': r.get('difficulty', 'unknown'),
                'completion': t,
                'prediction': pred,
                **({'gold': int(r['answer']), 'correct': int(r['answer']) == pred} if 'answer' in r else {}),
            })
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))

    summary = {
        'data': str(a.data),
        'adapter': str(a.adapter) if a.adapter else 'base',
        'num_examples': len(preds),
        'invalid_format_count': sum(1 for p in preds if p['answer'] == -999999),
        'avg_completion_chars': round(sum(len(t['completion']) for t in traces) / max(1, len(traces)), 1),
    }
    hard_traces = [t for t in traces if t['difficulty'] == 'hard']
    if hard_traces:
        summary['hard_decomposition_rate'] = round(
            sum(1 for t in hard_traces if '+' in t['completion'] and t['completion'].count('=') >= 3) / len(hard_traces),
            4,
        )
    if rows and 'answer' in rows[0]:
        summary['accuracy'] = {}
        for level in ('all', 'easy', 'medium', 'hard'):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs:
                correct = sum(int(r['answer']) == p['answer'] for r, p in pairs)
                acc = correct / len(pairs)
                summary['accuracy'][level] = {'correct': correct, 'total': len(pairs), 'rate': round(acc, 4)}
                print(f'{level}: {acc:.2%} (n={len(pairs)})')
    a.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Saved {len(preds)} predictions to {a.output} (summary: {a.output.with_suffix(".summary.json")})')


def _smooth(vals, window=5):
    if len(vals) < window:
        return list(vals)
    half = window // 2
    out = []
    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + window - half)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def generate_plots(run_dir, out_dir=None, compare_runs=None, eval_summaries=None):
    """Generate publication-ready 3-panel training figure + optional accuracy breakdown plot."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed; skipping plot generation.')
        return

    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_path = run_dir / 'sft_history.json'
    grpo_path = run_dir / 'history.json'
    sft_hist = json.loads(sft_path.read_text()) if sft_path.exists() else []
    grpo_hist = json.loads(grpo_path.read_text()) if grpo_path.exists() else []

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=200)
    plt.subplots_adjust(wspace=0.26, bottom=0.23, top=0.87, left=0.06, right=0.98)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, linestyle='-', linewidth=0.5, alpha=0.25)

    # Panel (a): Curriculum SFT loss (log scale)
    ax0 = axes[0]
    if sft_hist:
        stages = []
        for x in sft_hist:
            if x.get('stage') not in stages:
                stages.append(x.get('stage', 'S1'))
        for idx, st in enumerate(stages):
            sub = [x for x in sft_hist if x.get('stage', 'S1') == st]
            xs = [x['step'] for x in sub]
            ys = [max(x['loss'], 1e-5) for x in sub]
            ax0.plot(xs, ys, color='#2b5c8f', linewidth=1.4)
            mid_x = 0.5 * (min(xs) + max(xs))
            ax0.text(mid_x, 0.72, st, color='#7f8c8d', fontsize=9, ha='center', va='top')
            if idx > 0:
                ax0.axvline(min(xs) - 0.5, color='#7f8c8d', linestyle=':', linewidth=0.9)
        ax0.set_yscale('log')
        ax0.set_ylim(5e-5, 1.2)
    else:
        ax0.text(0.5, 0.5, 'No SFT warm-start logged', transform=ax0.transAxes, ha='center', va='center', color='#7f8c8d')
    ax0.set_xlabel('Supervised step', fontsize=10)
    ax0.set_ylabel('Training loss', fontsize=10)
    ax0.set_title('(a) Curriculum SFT (rejection-sampled)', fontsize=10.5, pad=8)

    # Build list of GRPO runs to plot (optional baseline comparisons + final run)
    palette = ['#6c7a89', '#d99b26', '#2e7d4f', '#b82946']
    runs_to_plot = []
    if compare_runs:
        for idx, (lbl, path_str) in enumerate(compare_runs):
            p = Path(path_str)
            h_file = p / 'history.json' if p.is_dir() else p
            if h_file.exists():
                runs_to_plot.append((lbl, json.loads(h_file.read_text()), palette[idx % (len(palette) - 1)]))
    if grpo_hist:
        stats_path = run_dir / 'stats.json'
        st = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        mlp = 'MLP ' if 'gate_proj' in st.get('target_modules', []) else ''
        sft = ' + SFT' if st.get('sft_steps', 0) else ''
        lbl = f"Final: {mlp}LoRA r={st.get('rank', '?')}{sft} + Curriculum GRPO"
        runs_to_plot.append((lbl, grpo_hist, '#b82946'))

    handles, labels = [], []
    for lbl, hist, color in runs_to_plot:
        entries = [x for x in hist if 'reward' in x or 'mean_reward' in x]
        if not entries:
            continue
        xs = [x.get('step', i * 5) for i, x in enumerate(entries)]
        rews = [x.get('mean_reward', x.get('reward', 0.0)) for x in entries]
        diffs = [
            x['frac_groups_reward_diff'] if 'frac_groups_reward_diff' in x else min(1.0, x.get('reward_std', 0.0) * 2.0)
            for x in entries
        ]
        axes[1].plot(xs, rews, color=color, linewidth=0.6, alpha=0.22)
        line_b, = axes[1].plot(xs, _smooth(rews, 5), color=color, linewidth=2.0, label=lbl)

        axes[2].plot(xs, diffs, color=color, linewidth=0.6, alpha=0.22)
        axes[2].plot(xs, _smooth(diffs, 5), color=color, linewidth=2.0)

        handles.append(line_b)
        labels.append(lbl)

    # Mark GRPO Stage 1 -> Stage 2 curriculum shift on (b) and (c)
    stage2_xs = [x['step'] for x in grpo_hist if x.get('stage') == 'GRPO-2' and 'step' in x]
    if stage2_xs:
        b_x = min(stage2_xs)
        for ax in (axes[1], axes[2]):
            ax.axvline(b_x, color='#7f8c8d', linestyle=':', linewidth=0.9)

    axes[1].set_xlabel('GRPO step', fontsize=10)
    axes[1].set_ylabel('Mean sampled reward', fontsize=10)
    axes[1].set_title('(b) GRPO training reward', fontsize=10.5, pad=8)

    axes[2].set_ylim(0.0, 1.02)
    axes[2].set_xlabel('GRPO step', fontsize=10)
    axes[2].set_ylabel('Share of groups', fontsize=10)
    axes[2].set_title('(c) Groups with any reward difference', fontsize=10.5, pad=8)

    if handles:
        fig.legend(
            handles,
            labels,
            loc='lower center',
            ncol=min(3, len(handles)),
            frameon=False,
            fontsize=9.5,
            bbox_to_anchor=(0.5, 0.02),
        )

    png_path = out_dir / 'training_curves.png'
    pdf_path = out_dir / 'training_curves.pdf'
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f'Saved training curves to {png_path} and {pdf_path}')

    # Optional Figure 2: Difficulty accuracy breakdown across ablation stages
    if eval_summaries:
        loaded = []
        for lbl, s_path in eval_summaries:
            p = Path(s_path)
            if p.exists():
                data = json.loads(p.read_text())
                if 'accuracy' in data:
                    loaded.append((lbl, data['accuracy']))
        if loaded:
            levels = ['all', 'easy', 'medium', 'hard']
            level_names = ['Overall', 'Easy', 'Medium', 'Hard']
            x_idx = list(range(len(levels)))
            width = 0.72 / len(loaded)
            bar_colors = ['#6c7a89', '#2b5c8f', '#b82946', '#2e7d4f']

            fig2, ax = plt.subplots(figsize=(8.2, 4.0), dpi=200)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(True, axis='y', linestyle='-', linewidth=0.5, alpha=0.25)

            for i, (lbl, acc_map) in enumerate(loaded):
                offsets = [x + (i - (len(loaded) - 1) / 2.0) * width for x in x_idx]
                vals = [acc_map.get(lv, {}).get('rate', 0.0) * 100.0 for lv in levels]
                bars = ax.bar(offsets, vals, width=width * 0.92, label=lbl, color=bar_colors[i % len(bar_colors)])
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.8,
                        f'{v:.1f}%',
                        ha='center',
                        va='bottom',
                        fontsize=8,
                    )

            ax.set_xticks(x_idx)
            ax.set_xticklabels(level_names, fontsize=10)
            ax.set_ylim(0, 118)
            ax.set_ylabel('Validation accuracy (%)', fontsize=10)
            ax.set_title('Validation Accuracy by Difficulty & Training Stage', fontsize=11, pad=10)
            ax.legend(frameon=False, loc='upper center', ncol=len(loaded), fontsize=9)
            plt.tight_layout()
            acc_png = out_dir / 'accuracy_breakdown.png'
            fig2.savefig(acc_png, dpi=220)
            plt.close(fig2)
            print(f'Saved accuracy breakdown plot to {acc_png}')


def plot_cli(a):
    compare = [tuple(item.split('=', 1)) for item in a.compare] if a.compare else None
    evals = [tuple(item.split('=', 1)) for item in a.evals] if a.evals else None
    generate_plots(run_dir=a.run, out_dir=a.output or a.run, compare_runs=compare, eval_summaries=evals)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)

    t = sub.add_parser('train')
    t.add_argument('--data', type=Path, default=Path('train.csv'))
    t.add_argument('--output', type=Path, default=Path('run'))
    t.add_argument('--steps', type=int, default=500)
    t.add_argument('--sft-steps', type=int, default=100)
    t.add_argument('--rank', type=int, default=2)
    t.add_argument('--lr', type=float, default=2e-4)
    t.add_argument('--seed', type=int, default=42)

    e = sub.add_parser('predict')
    e.add_argument('--data', type=Path, default=Path('validation.csv'))
    e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, default=Path('predictions.csv'))
    e.add_argument('--batch', type=int, default=16)
    e.add_argument('--limit', type=int, default=0)

    pl = sub.add_parser('plot')
    pl.add_argument('--run', type=Path, default=Path('run'))
    pl.add_argument('--output', type=Path)
    pl.add_argument('--compare', nargs='*', help='Optional label=path/to/history.json overlays')
    pl.add_argument('--evals', nargs='*', help='Optional label=path/to/eval.summary.json bars')

    a = p.parse_args()
    if a.mode == 'train':
        train(a)
    elif a.mode == 'predict':
        predict(a)
    else:
        plot_cli(a)
