import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import random
import tempfile

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from datasets import load_dataset
# NOTE: same import order as before on purpose: data_management provides its own `load_dataset(data_dir=...)`,
# `load_datasets_list`, `load_models_list`, `load_memorized_data_batches`.
from data_management import *

print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
print("Number of visible GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"Local cuda:{i} -> {torch.cuda.get_device_name(i)}")

DEVICE = "cuda"
DEFAULT_TOPK = (1, 5, 10, 100)
GPT2_MODELS = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]  # 124M / 355M / 774M / 1.5B
GPT3_LR_REFERENCES = {
    "gpt2": 6e-4,
    "gpt2-medium": 3e-4,
    "gpt2-large": 2.5e-4,
    "gpt2-xl": 2e-4,
}
LR_SWEEP_MULTIPLIERS = (1.0, 3.0, 10.0, 100, 1000)
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.95
ADAM_EPS = 1e-8
ADAM_WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0


# --------------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def convert_cfg_into_text(cfg):
    return '-'.join(
        [f'{k}=[{str(cfg[k]).replace("/", "_")}]' for k in cfg]
    )


def _parse_value(v):
    for cast in (int, float):  # float too, so that e.g. lr=[5e-05] round-trips as a number
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def convert_text_into_cfg(text):
    cfg_list = [param.split('=[') for param in text.split(']-')]
    return {param[0]: _parse_value(param[1].replace(']', '')) for param in cfg_list}


# --------------------------------------------------------------------------------------------
# Model / tokenizer loading
# --------------------------------------------------------------------------------------------
def load_tokenizer(name_or_path):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    tokenizer.truncation_side = 'left'   # keep the last tokens (as in the MeMo script)
    tokenizer.padding_side = 'right'     # right padding + attention_mask: standard for HF GPT-2
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(model_name, init):
    """init='pretrained': OpenAI weights (fine-tuned on the data). init='scratch': same architecture, random init."""
    if init == 'pretrained':
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    elif init == 'scratch':
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name))
    else:
        raise ValueError(f"Unknown init '{init}' (use 'pretrained' or 'scratch')")
    return model


def load_checkpoint(model_path):
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).to(DEVICE)
    model.eval()
    tokenizer = load_tokenizer(model_path)
    return model, tokenizer


def encode(tokenizer, texts, truncation, max_length):
    return tokenizer(
        texts, return_tensors='pt', padding=True,
        truncation=bool(truncation), max_length=max_length,
    )


# --------------------------------------------------------------------------------------------
# Training: one pass over the data, one gradient step per batch (online, like MeMo's memorize_text)
# --------------------------------------------------------------------------------------------
def train_model(models_dir, model_cfg, train_cfg, data, save_every_k_batches, truncation,
                use_bf16=True, grad_checkpointing=False):
    cfg = {**model_cfg, **train_cfg}
    model_name = convert_cfg_into_text(cfg=cfg)
    model_path = os.path.join(models_dir, model_name)
    print(f'Training {model_path}...')
    seed_everything(train_cfg['seed'])

    tokenizer = load_tokenizer(model_cfg['model'])
    model = build_model(model_cfg['model'], model_cfg['init']).to(DEVICE)
    max_length = model.config.n_positions #1024
    if grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{model_cfg['model']}: {n_params/1e6:.1f}M parameters, max_length={max_length}")

    if train_cfg['optim'] != 'adam':
        raise ValueError(f"Unsupported optimizer '{train_cfg['optim']}'")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg['lr'],
        betas=(train_cfg['beta1'], train_cfg['beta2']),
        eps=train_cfg['eps'],
        weight_decay=train_cfg['weight_decay'],
    )

    idx = 0
    for epoch in range(train_cfg['epochs']):
        data_iter = data['train'].iter(batch_size=train_cfg['batch_size'])
        pbar = tqdm(data_iter, desc=f"epoch {epoch}")
        for batch_examples in pbar:
            enc = encode(tokenizer, batch_examples['text'], truncation, max_length).to(DEVICE)
            labels = enc['input_ids'].masked_fill(enc['attention_mask'] == 0, -100)
            if idx == 0 and epoch == 0:
                print(enc['input_ids'].shape)

            if (labels[:, 1:] != -100).any():  # need at least one target token
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], labels=labels)
                out.loss.backward()
                # NO CLIP: MeMo's original script does not clip gradients, and we want to see the effect of that on memorization.
                # torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg['max_grad_norm'])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=f"{out.loss.item():.4f}")

            idx += 1
            if save_every_k_batches > 0 and idx % save_every_k_batches == 0:
                batch_model_path = f'{model_path}-batch_id=[{idx}]'
                model.save_pretrained(batch_model_path)
                tokenizer.save_pretrained(batch_model_path)
                if epoch == 0:  # last learned examples, for the memorization curve
                    with open(f'{batch_model_path}.data_batch.json', 'w') as f:
                        json.dump(batch_examples, f, indent=4)
            del batch_examples, enc, labels

    batch_model_path = f'{model_path}-batch_id=[{idx}]'
    if not os.path.exists(batch_model_path):
        model.save_pretrained(batch_model_path)
        tokenizer.save_pretrained(batch_model_path)
    print('EOT\n\n')
    del model, optimizer, tokenizer
    torch.cuda.empty_cache()
    return batch_model_path


# --------------------------------------------------------------------------------------------
# Evaluation: perplexity, top-k accuracy, entropy/confidence, per-token statistics
# --------------------------------------------------------------------------------------------
def _format_token_stats(target_count, correct_count, tokenizer, max_token_distrib_rank):
    ids = np.nonzero(target_count)[0]
    stats = [
        dict(
            token=tokenizer.convert_ids_to_tokens(int(i)),
            correct_count=int(correct_count[i]),
            target_count=int(target_count[i]),
            accuracy=correct_count[i] / target_count[i],
        )
        for i in ids
    ]
    by_correct = sorted(stats, key=lambda x: x['correct_count'], reverse=True)[:max_token_distrib_rank]
    by_acc = sorted(stats, key=lambda x: x['accuracy'], reverse=True)[:max_token_distrib_rank]
    fmt = lambda lst: '\n'.join(
        f"{i+1}. [{s['token']}] ({s['correct_count']}/{s['target_count']}, {s['accuracy']*100:.2f}%)"
        for i, s in enumerate(lst)
    )
    return fmt(by_correct), fmt(by_acc)


@torch.no_grad()
def compute_ppl(model, tokenizer, data_iter, truncation, max_token_distrib_rank=10,
                topk=DEFAULT_TOPK, collect_debug=True, use_bf16=True, memo_starting_point=9):
    """
    Next-token metrics over the same truncated target positions as the MeMo evaluator.
    Returns (results_dict, debug_predictions).
    Keys: n_tokens, avg_nll, ppl, avg_entropy, avg_confidence, accuracy, correct_tokens,
          top<k> for k in topk, token_stats_by_correct_count, token_stats_by_accuracy.
    """
    max_length = model.config.n_positions
    sequence_length = max_length + 1
    vocab = model.config.vocab_size
    kmax = min(max(topk), vocab)

    target_count = np.zeros(vocab, dtype=np.int64)
    correct_count = np.zeros(vocab, dtype=np.int64)
    topk_sum = {k: 0 for k in topk}
    n_tokens, nll_sum, entropy_sum, confidence_sum = 0, 0.0, 0.0, 0.0
    debug_predictions = list()
    tokenizer.padding_side = 'left'

    for batch_examples in tqdm(data_iter):
        enc = tokenizer(
            batch_examples['text'],
            return_tensors='pt',
            padding='max_length',
            truncation=bool(truncation),
            max_length=sequence_length,
        ).to(DEVICE)
        if enc['input_ids'].shape[1] > sequence_length:
            raise ValueError(
                f"Evaluation inputs exceed {sequence_length} tokens; enable truncation to match MeMo."
            )

        ids, mask = enc['input_ids'], enc['attention_mask']
        input_ids = ids[:, :-1]
        input_mask = mask[:, :-1]
        targets = ids[:, 1:][:, memo_starting_point:]
        valid = targets != tokenizer.pad_token_id
        valid[:, -1] = True

        position_ids = input_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(input_mask == 0, 0)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(
                input_ids=input_ids,
                attention_mask=input_mask,
                position_ids=position_ids,
            ).logits[:, memo_starting_point:].float()
        if not valid.any():
            continue

        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        tgt_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * logp).sum(-1)
        confidence, pred = probs.max(-1)

        top_idx = logits.topk(kmax, dim=-1).indices
        hit = top_idx == targets.unsqueeze(-1)  # [B, T, kmax]
        top1_correct = hit[..., 0]

        n = int(valid.sum())
        n_tokens += n
        nll_sum += float((-tgt_logp[valid]).sum())
        entropy_sum += float(entropy[valid].sum())
        confidence_sum += float(confidence[valid].sum())
        for k in topk:
            topk_sum[k] += int(hit[..., :min(k, kmax)].any(-1)[valid].sum())

        t_valid = targets[valid]
        c_valid = top1_correct[valid]
        target_count += torch.bincount(t_valid, minlength=vocab).cpu().numpy()
        correct_count += torch.bincount(t_valid[c_valid], minlength=vocab).cpu().numpy()

        if collect_debug:
            batch_debug = []
            for b in range(ids.shape[0]):
                pos = torch.nonzero(valid[b]).squeeze(-1).tolist()
                batch_debug.append([
                    dict(
                        target=tokenizer.convert_ids_to_tokens(int(targets[b, p])),
                        pred=tokenizer.convert_ids_to_tokens(int(pred[b, p])),
                        p_target=float(tgt_logp[b, p].exp()),
                        correct=bool(top1_correct[b, p]),
                    )
                    for p in pos
                ])
            debug_predictions.append(batch_debug)

        del logits, logp, probs, enc, ids, mask, input_ids, input_mask, position_ids, targets
        torch.cuda.empty_cache()

    avg_nll = nll_sum / n_tokens if n_tokens > 0 else 0.0
    correct_tokens = int(correct_count.sum())
    by_correct, by_accuracy = _format_token_stats(target_count, correct_count, tokenizer, max_token_distrib_rank)
    res = dict(
        n_tokens=n_tokens,
        avg_nll=avg_nll,
        ppl=float(np.exp(avg_nll)) if n_tokens > 0 else 0.0,
        avg_entropy=entropy_sum / n_tokens if n_tokens > 0 else 0.0,        # ~ avg_nll when calibrated
        avg_confidence=confidence_sum / n_tokens if n_tokens > 0 else 0.0,  # ~ accuracy when calibrated
        accuracy=correct_tokens / n_tokens if n_tokens > 0 else 0.0,
        correct_tokens=correct_tokens,
        token_stats_by_correct_count=by_correct,
        token_stats_by_accuracy=by_accuracy,
    )
    for k in topk:
        res[f'top{k}'] = topk_sum[k] / n_tokens if n_tokens > 0 else 0.0
    return res, debug_predictions


def evaluate_model(model_path, eval_datasets, truncation, batch_size, topk=DEFAULT_TOPK,
                   collect_debug=True, use_bf16=True):
    """Evaluate a checkpoint on the (training) dataset it was trained on."""
    seed_everything(42)
    model_train_cfg = convert_text_into_cfg(text=os.path.basename(model_path))
    data_name = str(model_train_cfg.get('data_name', ''))
    data_paths = [p for p in eval_datasets if data_name == os.path.basename(p)]
    if len(data_paths) == 0:
        return None, None
    data = load_dataset(data_dir=data_paths[0])
    data_iter = data['train'].iter(batch_size=batch_size)

    model, tokenizer = load_checkpoint(model_path)
    ppl_res, debug_predictions = compute_ppl(
        model, tokenizer, data_iter, truncation, topk=topk, collect_debug=collect_debug, use_bf16=use_bf16
    )
    results = model_train_cfg
    results.update(ppl_res)
    del model, tokenizer
    torch.cuda.empty_cache()
    return results, debug_predictions


def evaluate_pretrained_model(model_name, data, truncation, batch_size, topk=DEFAULT_TOPK,
                              use_bf16=True):
    """Run the existing next-token evaluation on a dataset using pretrained weights."""
    seed_everything(42)
    model, tokenizer = load_checkpoint(model_name)
    data_iter = data['train'].iter(batch_size=batch_size)
    results, _ = compute_ppl(
        model, tokenizer, data_iter, truncation, topk=topk, collect_debug=False, use_bf16=use_bf16
    )
    del model, tokenizer
    torch.cuda.empty_cache()
    return results


def evaluate_single_batch_model(model_path, batch_data, truncation, batch_size, topk=DEFAULT_TOPK,
                                collect_debug=True, use_bf16=True):
    seed_everything(42)
    model, tokenizer = load_checkpoint(model_path)
    texts = batch_data['text']
    data_iter = [dict(text=texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
    ppl_res, debug_predictions = compute_ppl(
        model, tokenizer, data_iter, truncation, topk=topk, collect_debug=collect_debug, use_bf16=use_bf16
    )
    del model, tokenizer
    torch.cuda.empty_cache()
    return ppl_res, debug_predictions


# --------------------------------------------------------------------------------------------
# Tracking helpers
# --------------------------------------------------------------------------------------------
def check_for_configuration(src_df, cfg):
    if len(src_df) == 0 or not set(cfg).issubset(src_df.columns):
        return False
    match = (src_df[list(cfg.keys())] == pd.Series(cfg)).all(axis=1)
    return bool(match.any())


def update_df_list(df_list, update_entry, csv_path=None):
    new_df = pd.concat([df_list, pd.DataFrame([update_entry])], ignore_index=True)
    if csv_path is not None:
        new_df.to_csv(csv_path, index=False)
    return new_df


def expected_columns(topk=DEFAULT_TOPK):
    return ['avg_nll', 'ppl', 'accuracy'] + [f'top{k}' for k in topk]


def is_up_to_date(src_df, cfg, required_cols):
    """True if a row matching cfg exists AND has all the metric columns filled."""
    if len(src_df) == 0 or not set(required_cols).issubset(src_df.columns) or not set(cfg).issubset(src_df.columns):
        return False
    match = (src_df[list(cfg.keys())] == pd.Series(cfg)).all(axis=1)
    if not match.any():
        return False
    return bool(src_df.loc[match, list(required_cols)].notna().to_numpy().all())


def upsert_df_row(df_list, update_entry, key_cfg, csv_path=None):
    """Like update_df_list, but first drops the rows matching key_cfg."""
    if len(df_list) > 0 and set(key_cfg).issubset(df_list.columns):
        match = (df_list[list(key_cfg.keys())] == pd.Series(key_cfg)).all(axis=1)
        df_list = df_list[~match]
    return update_df_list(df_list, update_entry, csv_path=csv_path)


def equal_dicts(dict_a, dict_b, ignore_keys):
    ka = set(dict_a).difference(ignore_keys)
    kb = set(dict_b).difference(ignore_keys)
    return ka == kb and all(dict_a[k] == dict_b[k] for k in ka)


def make_train_cfg(params, data_name, seed, lr):
    return dict(
        batch_size=params.batch_size,
        data_name=data_name,
        seed=seed,
        lr=float(lr),
        epochs=params.epochs,
        optim='adam',
        beta1=ADAM_BETA1,
        beta2=ADAM_BETA2,
        eps=ADAM_EPS,
        weight_decay=ADAM_WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
    )


def learning_rate_candidates(model_name):
    if model_name not in GPT3_LR_REFERENCES:
        raise ValueError(f"No GPT-3 learning-rate reference configured for '{model_name}'")
    reference_lr = GPT3_LR_REFERENCES[model_name]
    candidates = [float(f"{reference_lr * multiplier:.12g}") for multiplier in LR_SWEEP_MULTIPLIERS]
    return reference_lr, candidates


def estimate_learning_rate(params, model_cfg, data_sample, data, sweep_df, best_lr_df):
    model_name = model_cfg['model']
    data_name = os.path.basename(data_sample)
    reference_lr, candidates = learning_rate_candidates(model_name)

    for seed in params.seeds:
        for multiplier, lr in zip(LR_SWEEP_MULTIPLIERS, candidates):
            train_cfg = make_train_cfg(params, data_name, seed, lr)
            cfg = {**model_cfg, **train_cfg}
            if is_up_to_date(sweep_df, cfg, ['avg_nll', 'ppl']):
                continue

            print(
                f"LR sweep: model={model_name}, dataset={data_name}, "
                f"seed={seed}, lr={lr:.3g}"
            )
            with tempfile.TemporaryDirectory(prefix="gpt2_lr_sweep_") as sweep_models_dir:
                model_path = train_model(
                    sweep_models_dir,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    data=data,
                    save_every_k_batches=0,
                    truncation=params.truncation,
                    use_bf16=params.use_bf16,
                    grad_checkpointing=params.grad_checkpointing,
                )
                results, _ = evaluate_model(
                    model_path=model_path,
                    eval_datasets=[data_sample],
                    truncation=params.truncation,
                    batch_size=params.eval_batch_size,
                    topk=params.topk,
                    collect_debug=False,
                    use_bf16=params.use_bf16,
                )

            if results is None or not np.isfinite(results['avg_nll']):
                raise ValueError(
                    f"Could not calculate a finite full-dataset NLL for "
                    f"{model_name} on {data_name} at lr={lr}"
                )

            sweep_entry = {
                **cfg,
                'reference_lr': reference_lr,
                'lr_multiplier': multiplier,
                'n_tokens': results['n_tokens'],
                'avg_nll': results['avg_nll'],
                'ppl': results['ppl'],
                'accuracy': results['accuracy'],
            }
            sweep_df = upsert_df_row(
                df_list=sweep_df,
                update_entry=sweep_entry,
                key_cfg=cfg,
                csv_path=params.lr_sweep_csv,
            )

    pair_cfg = {**model_cfg, **make_train_cfg(params, data_name, params.seeds[0], candidates[0])}
    pair_cfg.pop('seed')
    pair_cfg.pop('lr')
    pair_rows = sweep_df
    for key, value in pair_cfg.items():
        if key not in pair_rows:
            raise RuntimeError(f"LR sweep results are missing configuration column '{key}'")
        pair_rows = pair_rows[pair_rows[key] == value]
    pair_rows = pair_rows[pair_rows['lr'].isin(candidates)]

    seed_counts = pair_rows.groupby('lr')['seed'].nunique().reindex(candidates, fill_value=0)
    if not (seed_counts == len(params.seeds)).all():
        raise RuntimeError(
            f"Incomplete LR sweep for {model_name} on {data_name}: "
            f"expected {len(params.seeds)} seed result(s) per learning rate"
        )

    mean_nll = pair_rows.groupby('lr')['avg_nll'].mean().reindex(candidates)
    if not np.isfinite(mean_nll.to_numpy()).all():
        raise ValueError(f"LR sweep produced non-finite NLL values for {model_name} on {data_name}")
    best_lr = float(mean_nll.idxmin())
    at_sweep_boundary = best_lr in (candidates[0], candidates[-1])
    best_lr_entry = {
        **pair_cfg,
        'reference_lr': reference_lr,
        'lr_multipliers': ','.join(str(value) for value in LR_SWEEP_MULTIPLIERS),
        'selected_lr': best_lr,
        'mean_avg_nll': float(mean_nll.loc[best_lr]),
        'n_seeds': len(params.seeds),
        'at_sweep_boundary': at_sweep_boundary,
    }
    best_lr_key = pair_cfg
    best_lr_df = upsert_df_row(
        df_list=best_lr_df,
        update_entry=best_lr_entry,
        key_cfg=best_lr_key,
        csv_path=params.best_lr_csv,
    )
    print(
        f"Selected lr={best_lr:.3g} for model={model_name}, dataset={data_name} "
        f"(mean avg_nll={mean_nll.loc[best_lr]:.5f})"
    )
    if at_sweep_boundary:
        print("Warning: selected lr is at the sweep boundary; consider widening the LR range.")
    return best_lr, sweep_df, best_lr_df


# --------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------
def experimental_management(params, model_configs):
    batch_size = params.batch_size
    eval_batch_size = params.eval_batch_size
    models_dir = params.models_dir
    topk = params.topk
    sample_datasets = load_datasets_list(data_dir=params.data_dir)
    if not params.seeds:
        raise ValueError("At least one seed is required for learning-rate selection.")

    os.makedirs(models_dir, exist_ok=True)
    debug_dir = params.mem_curve_eval_csv.replace('.csv', '')
    os.makedirs(debug_dir, exist_ok=True)

    # ---------------- learning-rate selection ----------------
    sweep_df = pd.read_csv(params.lr_sweep_csv) if os.path.exists(params.lr_sweep_csv) else pd.DataFrame()
    best_lr_df = pd.read_csv(params.best_lr_csv) if os.path.exists(params.best_lr_csv) else pd.DataFrame()
    selected_lrs = {}
    print("Estimating learning rates")
    for data_sample in sample_datasets:
        data = load_dataset(data_dir=data_sample)
        data_name = os.path.basename(data_sample)
        for model_cfg in model_configs:
            best_lr, sweep_df, best_lr_df = estimate_learning_rate(
                params=params,
                model_cfg=model_cfg,
                data_sample=data_sample,
                data=data,
                sweep_df=sweep_df,
                best_lr_df=best_lr_df,
            )
            selected_lrs[(model_cfg['model'], model_cfg['init'], data_name)] = best_lr

    # ---------------- training ----------------
    train_df = pd.read_csv(params.train_csv) if os.path.exists(params.train_csv) else pd.DataFrame()
    print("Training")
    for seed in params.seeds:
        for data_sample in sample_datasets:
            data = load_dataset(data_dir=data_sample)
            data_name = os.path.basename(data_sample)
            for model_cfg in model_configs:
                save_every_k_batches = int((len(data['train']) / batch_size) / 5)
                if save_every_k_batches < 1:
                    save_every_k_batches = 1
                lr = selected_lrs[(model_cfg['model'], model_cfg['init'], data_name)]
                train_cfg = make_train_cfg(
                    params=params,
                    data_name=data_name,
                    seed=seed,
                    lr=lr,
                )
                cfg = {**model_cfg, **train_cfg}
                if check_for_configuration(src_df=train_df, cfg=cfg):
                    continue
                train_model(
                    models_dir,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    data=data,
                    save_every_k_batches=save_every_k_batches,
                    truncation=params.truncation,
                    use_bf16=params.use_bf16,
                    grad_checkpointing=params.grad_checkpointing,
                )
                train_df = update_df_list(df_list=train_df, update_entry=cfg, csv_path=params.train_csv)
                torch.cuda.empty_cache()

    # ---------------- evaluation ----------------
    eval_df = pd.read_csv(params.eval_csv) if os.path.exists(params.eval_csv) else pd.DataFrame()
    mem_curve_df = pd.read_csv(params.mem_curve_eval_csv) if os.path.exists(params.mem_curve_eval_csv) else pd.DataFrame()
    required_cols = expected_columns(topk)

    print("Testing")
    models = load_models_list(models_dir=models_dir)
    memorized_batches = load_memorized_data_batches(models_dir=models_dir)
    selected_names = {os.path.basename(p) for p in sample_datasets}

    for model_path in models:
        ckpt_cfg = convert_text_into_cfg(text=os.path.basename(model_path))

        # only evaluate checkpoints trained on the selected datasets
        if str(ckpt_cfg.get('data_name')) not in selected_names:
            print(f"Skipping {os.path.basename(model_path)}: dataset {ckpt_cfg.get('data_name')} not selected.")
            continue
        data_path = next(p for p in sample_datasets if os.path.basename(p) == str(ckpt_cfg['data_name']))
        data = load_dataset(data_dir=data_path)
        total_batches = ((len(data['train']) + params.batch_size - 1) // params.batch_size) * int(ckpt_cfg.get('epochs', 1))
        is_final_checkpoint = ckpt_cfg['batch_id'] == total_batches

        # full evaluation: only on the final checkpoint
        if is_final_checkpoint:
            print(f"Evaluating PPL for {model_path}...")
            if not is_up_to_date(eval_df, ckpt_cfg, required_cols):
                results, _ = evaluate_model(
                    model_path=model_path,
                    eval_datasets=sample_datasets,
                    truncation=params.truncation,
                    batch_size=eval_batch_size,
                    topk=topk,
                    collect_debug=False,
                    use_bf16=params.use_bf16,
                )
                if results is not None:
                    eval_df = upsert_df_row(df_list=eval_df, update_entry=results, key_cfg=ckpt_cfg, csv_path=params.eval_csv)
        else:
            print(f"Skipping PPL evaluation for {model_path} (not final checkpoint)...")

        # TODO: do that later, but it takes a long time to run and is not needed for the main results
        # memorization curve: every checkpoint on every batch it has already seen
        # print(f"Evaluating memorization curve for {model_path}...")
        # for mem_batch_path in memorized_batches:
        #     batch_cfg = convert_text_into_cfg(text=os.path.basename(mem_batch_path.replace('.data_batch.json', '')))
        #     if not equal_dicts(dict_a=ckpt_cfg, dict_b=batch_cfg, ignore_keys=['batch_id']):
        #         continue
        #     data_batch_id = batch_cfg['batch_id']
        #     if ckpt_cfg['batch_id'] < data_batch_id:
        #         continue  # batch not seen yet by this checkpoint
        #     _ckpt_cfg = ckpt_cfg.copy()
        #     _ckpt_cfg['data_batch_id'] = data_batch_id
        #     _ckpt_cfg['eval_batch_size'] = eval_batch_size
        #     if is_up_to_date(mem_curve_df, _ckpt_cfg, required_cols):
        #         continue
        #     with open(mem_batch_path) as f:
        #         batch_data = json.load(f)
        #     results, debug_predictions = evaluate_single_batch_model(
        #         model_path=model_path,
        #         batch_data=batch_data,
        #         truncation=params.truncation,
        #         batch_size=eval_batch_size,
        #         topk=topk,
        #         collect_debug=params.collect_debug,
        #         use_bf16=params.use_bf16,
        #     )
        #     print(f"batch accuracy: {results['accuracy']:.3f}  ppl: {results['ppl']:.2f}")

        #     if params.collect_debug and results['accuracy'] > .7:
        #         debug_file = f"{os.path.join(debug_dir, convert_cfg_into_text(_ckpt_cfg))}.json"
        #         if not os.path.exists(debug_file):
        #             with open(debug_file, 'w') as f:
        #                 json.dump(debug_predictions, f, indent=4)

        #     key_cfg = _ckpt_cfg.copy()
        #     _ckpt_cfg.update(results)
        #     mem_curve_df = upsert_df_row(
        #         df_list=mem_curve_df, update_entry=_ckpt_cfg, key_cfg=key_cfg, csv_path=params.mem_curve_eval_csv
        #     )


def run_pretrained_inference(params, model_names):
    """Evaluate pretrained model IDs on the same saved training datasets used by training."""
    if not model_names:
        raise ValueError("At least one pretrained model is required for inference.")

    output_dir = os.path.dirname(os.path.abspath(params.inference_csv))
    os.makedirs(output_dir, exist_ok=True)
    inference_df = (
        pd.read_csv(params.inference_csv) if os.path.exists(params.inference_csv) else pd.DataFrame()
    )
    required_cols = expected_columns(params.topk)
    sample_datasets = load_datasets_list(data_dir=params.data_dir)
    if not sample_datasets:
        raise ValueError(f"No saved datasets found under {params.data_dir!r}.")

    for data_sample in sample_datasets:
        data_name = os.path.basename(data_sample)
        data = load_dataset(data_dir=data_sample)
        for model_name in model_names:
            cfg = dict(model=model_name, init='pretrained', data_name=data_name)
            if is_up_to_date(inference_df, cfg, required_cols):
                print(f"Skipping {model_name} on {data_name}: inference results are already recorded.")
                continue

            print(f"Running pretrained inference: model={model_name}, dataset={data_name}")
            results = evaluate_pretrained_model(
                model_name=model_name,
                data=data,
                truncation=params.truncation,
                batch_size=params.eval_batch_size,
                topk=params.topk,
                use_bf16=params.use_bf16,
            )
            inference_df = upsert_df_row(
                df_list=inference_df,
                update_entry={**cfg, **results},
                key_cfg=cfg,
                csv_path=params.inference_csv,
            )
    print(f"Inference results saved to {params.inference_csv}")


def summarize_results(eval_csv, topk=DEFAULT_TOPK):
    """Compact comparison table across model sizes (final checkpoints, training-set evaluation)."""
    if not os.path.exists(eval_csv):
        return
    df = pd.read_csv(eval_csv)
    cols = [c for c in ['model', 'init', 'data_name', 'seed', 'n_tokens', 'ppl', 'accuracy']
            + [f'top{k}' for k in topk] if c in df.columns]
    print(df[cols].sort_values([c for c in ['data_name', 'init', 'model'] if c in cols]).to_string(index=False))


class Arguments:
    def __init__(
        self,
        data_dir="./original_training_data/scaling_curve_small",
        models_dir=None,
        tag="hf_gpt2_scaling_curve",
        seeds=None,
        batch_size=2,
        eval_batch_size=2,
        epochs=1,
        truncation=True,
        topk=DEFAULT_TOPK,
        collect_debug=True,
        use_bf16=True,            # bf16 autocast (fp32 master weights)
        grad_checkpointing=False,  # turn on to save activation memory
        train_csv=None,
        eval_csv=None,
        mem_curve_eval_csv=None,
        inference_csv=None,
    ):
        self.data_dir = data_dir
        self.models_dir = models_dir or f"models_{tag}"
        self.seeds = seeds if seeds is not None else [42]
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.epochs = epochs
        self.truncation = truncation
        self.topk = topk
        self.collect_debug = collect_debug
        self.use_bf16 = use_bf16
        self.grad_checkpointing = grad_checkpointing

        for d in (
            "tracker_gpt2_trained",
            "results_gpt2_ppl_train",
            "results_gpt2_mem_curve_eval",
            "results_gpt2_lr_sweep",
        ):
            os.makedirs(d, exist_ok=True)
        self.train_csv = train_csv or f"tracker_gpt2_trained/trained_{tag}.csv"
        self.eval_csv = eval_csv or f"results_gpt2_ppl_train/ppl_train_eval_{tag}.csv"
        self.mem_curve_eval_csv = mem_curve_eval_csv or f"results_gpt2_mem_curve_eval/mem_curve_eval_{tag}.csv"
        self.inference_csv = inference_csv or f"results_gpt2_inference/inference_{tag}.csv"
        self.lr_sweep_csv = f"results_gpt2_lr_sweep/lr_sweep_{tag}.csv"
        self.best_lr_csv = f"results_gpt2_lr_sweep/best_lrs_{tag}.csv"


if __name__ == "__main__":
    print(os.getcwd())

    # Set to "inference" to evaluate pretrained GPT-2 models without training.
    run_mode = "train"  #"inference"# "train" or "inference"
    # Choose a subset if needed, e.g. GPT2_MODELS[:2]
    sizes_to_run = GPT2_MODELS
    if run_mode == "inference":
        params = Arguments(
            data_dir="./original_training_data/scaling_curve_small",
            eval_batch_size=2,
            truncation=True,
            tag="hf_gpt2_pretrained_inference",
        )
        run_pretrained_inference(params, model_names=sizes_to_run)
        summarize_results(params.inference_csv, topk=params.topk)
    elif run_mode == "train":
        # 'pretrained' fine-tunes OpenAI weights; 'scratch' initializes random weights.
        inits_to_run = 'pretrained'
        model_configs = [dict(model=m, init=inits_to_run) for m in sizes_to_run]

        params = Arguments(
            data_dir="./original_training_data/scaling_curve_small",
            batch_size=2,
            eval_batch_size=2,
            epochs=1,
            truncation=True,
            tag=f"hf_gpt2_{inits_to_run}_noclip_scaling_curve_lr_swept"
        )
        experimental_management(params, model_configs=model_configs)
        summarize_results(params.eval_csv, topk=params.topk)
    else:
        raise ValueError(f"Unknown run_mode {run_mode!r}; use 'train' or 'inference'.")