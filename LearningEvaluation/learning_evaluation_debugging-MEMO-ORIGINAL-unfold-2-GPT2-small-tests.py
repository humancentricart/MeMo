import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import random

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from datasets import load_dataset
# NOTE: same import order as before on purpose: data_management provides its own `load_dataset(data_dir=...)`,
# `load_datasets_list`, `load_models_list`, `load_memorized_data_batches`.
from data_management import *
from MeMoHF_original.modelling_memo import MeMoForCausalLM
from MeMoHF_original.modelling_memo_configuration import MeMoConfig

print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
print("Number of visible GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"Local cuda:{i} -> {torch.cuda.get_device_name(i)}")

DEVICE = "cuda"
DEFAULT_TOPK = (1, 5, 10, 100)
GPT2_TOKENIZER = "gpt2"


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
    for cast in (int, float):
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
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(GPT2_TOKENIZER)
    tokenizer.truncation_side = 'left'
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_memo_batch(tokenizer, texts, chunk_length):
    """Tokenize text into MeMo's fixed context/next-token training pairs."""
    sequence_length = chunk_length + 1
    encoded = tokenizer(
            texts,
            return_tensors='pt',
            padding=True,
            pad_to_multiple_of=sequence_length,
            max_length=sequence_length,
            truncation=True,
    )
    input_ids = encoded['input_ids'].reshape(-1, sequence_length)
    attention_mask = encoded['attention_mask'].reshape(-1, sequence_length)
    input_ids = input_ids[attention_mask.any(dim=1)]
    return {'input_ids': input_ids[:, :-1], 'labels': input_ids[:, 1:]}


def load_checkpoint(model_path):
    model = MeMoForCausalLM.from_pretrained(model_path).to(DEVICE)
    model.eval()
    tokenizer = load_tokenizer()
    return model, tokenizer


# --------------------------------------------------------------------------------------------
# Training: one pass over the data, memorizing fixed-size context/target batches
# --------------------------------------------------------------------------------------------
def train_model(models_dir, model_cfg, train_cfg, data, save_every_k_batches):
    cfg = {**model_cfg, **train_cfg}
    model_name = convert_cfg_into_text(cfg=cfg)
    model_path = os.path.join(models_dir, model_name)
    print(f'Training {model_path}...')
    seed_everything(train_cfg['seed'])

    tokenizer = load_tokenizer()
    model_config = MeMoConfig(
        vocab_size=len(tokenizer),
        hidden_size=model_cfg['d'],
        num_hidden_layers=model_cfg['l'],
        num_attention_heads=model_cfg['h'],
        chunk_length=model_cfg['max_length'],
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = MeMoForCausalLM(model_config).to(DEVICE)
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"MeMoHF_original: {n_params/1e6:.1f}M parameters, max_length={model_cfg['max_length']}")

    idx = 0
    for epoch in range(train_cfg['epochs']):
        data_iter = data['train'].iter(batch_size=train_cfg['batch_size'])
        pbar = tqdm(data_iter, desc=f"epoch {epoch}")
        for batch_examples in pbar:
            memo_input = encode_memo_batch(tokenizer, batch_examples['text'], model_cfg['max_length'])
            if memo_input['input_ids'].numel():
                model.memorize_text({key: value.to(DEVICE) for key, value in memo_input.items()})

            idx += 1
            if save_every_k_batches > 0 and idx % save_every_k_batches == 0:
                batch_model_path = f'{model_path}-batch_id=[{idx}]'
                model.save_pretrained(batch_model_path)
                if epoch == 0:  # last learned examples, for the memorization curve
                    with open(f'{batch_model_path}.data_batch.json', 'w') as f:
                        json.dump(batch_examples, f, indent=4)
            del batch_examples, memo_input

    batch_model_path = f'{model_path}-batch_id=[{idx}]'
    if not os.path.exists(batch_model_path):
        model.save_pretrained(batch_model_path)
    print('EOT\n\n')
    del model, tokenizer
    torch.cuda.empty_cache()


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
def compute_ppl(model, tokenizer, data_iter, max_token_distrib_rank=10,
                topk=DEFAULT_TOPK, collect_debug=True, memo_starting_point=9):
    """
    Next-token metrics aligned with MeMo's truncated, teacher-forced target positions.
    Returns (results_dict, debug_predictions).
    Keys: n_tokens, avg_nll, ppl, avg_entropy, avg_confidence, accuracy, correct_tokens,
          top<k> for k in topk, token_stats_by_correct_count, token_stats_by_accuracy.
    """
    context_length = model.config.chunk_length
    sequence_length = context_length + 1
    first_target_position = memo_starting_point + 1
    vocab = model.config.vocab_size
    kmax = min(max(topk), vocab)
    pad_token_id = tokenizer.pad_token_id

    target_count = np.zeros(vocab, dtype=np.int64)
    correct_count = np.zeros(vocab, dtype=np.int64)
    topk_sum = {k: 0 for k in topk}
    n_tokens, nll_sum, entropy_sum, confidence_sum = 0, 0.0, 0.0, 0.0
    debug_predictions = list()
    context_windows, targets = [], []
    tokenizer.padding_side = 'left'

    def score_context_windows():
        nonlocal n_tokens, nll_sum, entropy_sum, confidence_sum
        if not context_windows:
            return

        input_ids = torch.tensor(context_windows, dtype=torch.long, device=DEVICE)
        target_ids = torch.tensor(targets, dtype=torch.long, device=DEVICE)
        logits = model(input_ids=input_ids).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        tgt_logp = logp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * logp).sum(-1)
        confidence, pred = probs.max(-1)

        top_idx = logits.topk(kmax, dim=-1).indices
        hit = top_idx == target_ids.unsqueeze(-1)
        top1_correct = hit[:, 0]

        n_tokens += target_ids.numel()
        nll_sum += float((-tgt_logp).sum())
        entropy_sum += float(entropy.sum())
        confidence_sum += float(confidence.sum())
        for k in topk:
            topk_sum[k] += int(hit[:, :min(k, kmax)].any(-1).sum())

        target_count[:] += torch.bincount(target_ids.cpu(), minlength=vocab).numpy()
        correct_count[:] += torch.bincount(
            target_ids[top1_correct].cpu(), minlength=vocab
        ).numpy()

        if collect_debug:
            debug_predictions.append([
                dict(
                    target=tokenizer.convert_ids_to_tokens(int(target_ids[i])),
                    pred=tokenizer.convert_ids_to_tokens(int(pred[i])),
                    p_target=float(tgt_logp[i].exp()),
                    correct=bool(top1_correct[i]),
                )
                for i in range(target_ids.shape[0])
            ])

        context_windows.clear()
        targets.clear()

    for batch_examples in tqdm(data_iter):
        encoded = tokenizer(
            batch_examples['text'],
            add_special_tokens=True,
            padding='max_length',
            truncation=True,
            max_length=sequence_length,
        )
        for token_ids in encoded['input_ids']:
            for position in range(first_target_position, sequence_length):
                if token_ids[position] == pad_token_id and position != sequence_length - 1:
                    continue
                context = token_ids[max(0, position - context_length):position]
                if len(context) < context_length:
                    context = [pad_token_id] * (context_length - len(context)) + context
                context_windows.append(context)
                targets.append(token_ids[position])
                if len(context_windows) == 32:
                    score_context_windows()
    score_context_windows()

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


def evaluate_model(model_path, eval_datasets, batch_size, topk=DEFAULT_TOPK, collect_debug=True):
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
        model, tokenizer, data_iter, topk=topk, collect_debug=collect_debug
    )
    results = model_train_cfg
    results.update(ppl_res)
    del model, tokenizer
    torch.cuda.empty_cache()
    return results, debug_predictions


def evaluate_single_batch_model(model_path, batch_data, batch_size, topk=DEFAULT_TOPK, collect_debug=True):
    seed_everything(42)
    model, tokenizer = load_checkpoint(model_path)
    texts = batch_data['text']
    data_iter = [dict(text=texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
    ppl_res, debug_predictions = compute_ppl(
        model, tokenizer, data_iter, topk=topk, collect_debug=collect_debug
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


# --------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------
def experimental_management(params, model_configs):
    batch_size = params.batch_size
    eval_batch_size = params.eval_batch_size
    models_dir = params.models_dir
    topk = params.topk
    sample_datasets = load_datasets_list(data_dir=params.data_dir)

    os.makedirs(models_dir, exist_ok=True)
    debug_dir = params.mem_curve_eval_csv.replace('.csv', '')
    os.makedirs(debug_dir, exist_ok=True)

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
                train_cfg = dict(
                    batch_size=batch_size,
                    data_name=data_name,
                    seed=seed,
                    epochs=params.epochs,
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
                    batch_size=eval_batch_size,
                    topk=topk,
                    collect_debug=False,
                )
                if results is not None:
                    eval_df = upsert_df_row(df_list=eval_df, update_entry=results, key_cfg=ckpt_cfg, csv_path=params.eval_csv)
        else:
            print(f"Skipping PPL evaluation for {model_path} (not final checkpoint)...")

        # memorization curve: every checkpoint on every batch it has already seen
        print(f"Evaluating memorization curve for {model_path}...")
        for mem_batch_path in memorized_batches:
            batch_cfg = convert_text_into_cfg(text=os.path.basename(mem_batch_path.replace('.data_batch.json', '')))
            if not equal_dicts(dict_a=ckpt_cfg, dict_b=batch_cfg, ignore_keys=['batch_id']):
                continue
            data_batch_id = batch_cfg['batch_id']
            if ckpt_cfg['batch_id'] < data_batch_id:
                continue  # batch not seen yet by this checkpoint
            _ckpt_cfg = ckpt_cfg.copy()
            _ckpt_cfg['data_batch_id'] = data_batch_id
            _ckpt_cfg['eval_batch_size'] = eval_batch_size
            if is_up_to_date(mem_curve_df, _ckpt_cfg, required_cols):
                continue
            with open(mem_batch_path) as f:
                batch_data = json.load(f)
            results, debug_predictions = evaluate_single_batch_model(
                model_path=model_path,
                batch_data=batch_data,
                batch_size=eval_batch_size,
                topk=topk,
                collect_debug=params.collect_debug,
            )
            print(f"batch accuracy: {results['accuracy']:.3f}  ppl: {results['ppl']:.2f}")

            if params.collect_debug and results['accuracy'] > .7:
                debug_file = f"{os.path.join(debug_dir, convert_cfg_into_text(_ckpt_cfg))}.json"
                if not os.path.exists(debug_file):
                    with open(debug_file, 'w') as f:
                        json.dump(debug_predictions, f, indent=4)

            key_cfg = _ckpt_cfg.copy()
            _ckpt_cfg.update(results)
            mem_curve_df = upsert_df_row(
                df_list=mem_curve_df, update_entry=_ckpt_cfg, key_cfg=key_cfg, csv_path=params.mem_curve_eval_csv
            )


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
        topk=DEFAULT_TOPK,
        collect_debug=True,
        train_csv=None,
        eval_csv=None,
        mem_curve_eval_csv=None,
    ):
        self.data_dir = data_dir
        self.models_dir = models_dir or f"models_{tag}"
        self.seeds = seeds if seeds is not None else [42]
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.epochs = epochs
        self.topk = topk
        self.collect_debug = collect_debug

        for d in ("tracker_memo_original_trained", "results_memo_original_ppl_train",
                  "results_memo_original_mem_curve_eval"):
            os.makedirs(d, exist_ok=True)
        self.train_csv = train_csv or f"tracker_memo_original_trained/trained_{tag}.csv"
        self.eval_csv = eval_csv or f"results_memo_original_ppl_train/ppl_train_eval_{tag}.csv"
        self.mem_curve_eval_csv = mem_curve_eval_csv or f"results_memo_original_mem_curve_eval/mem_curve_eval_{tag}.csv"


if __name__ == "__main__":
    print(os.getcwd())
    ds = [1168, 3064]#, 5944, 10260]
    h = 4
    l = 5

    for d in ds:
        print(f"Running for d={d}...")
        model_config = dict(d=d, h=h, l=l, max_length=h ** l)
        params = Arguments(
            data_dir="./original_training_data/scaling_curve_test",
            batch_size=2,
            eval_batch_size=2,
            epochs=1,
            tag=f"memo_original_gpt2_{d}_scaling_curve"
        )
        experimental_management(params, model_configs=[model_config])
        summarize_results(params.eval_csv, topk=params.topk)