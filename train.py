#!/usr/bin/env python3
"""Standalone GPU re-run of the final 70/15/15 ByT5 LoRA experiment.

Adapted from notebooks/ByT5_70_15_15_Final_Colab_T4.ipynb.
The original scores come from that executed Colab notebook; this CLI has only
been syntax and data-preflight tested without GPU execution here.

Examples:
  python train.py --check-data
  python train.py --out runs --smoke-test
  python train.py --out runs  # full GPU run: long training
"""
from __future__ import annotations
import argparse, gc, json, os, time, math, shutil, random, hashlib
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument('--check-data',action='store_true',help='Verify dataset split and exit; no GPU required')
ap.add_argument('--smoke-test',action='store_true',help='Only two optimizer steps per stage; NOT reportable results')
ap.add_argument('--out',type=Path,default=ROOT/'runs',help='Where to save epoch checkpoints')
ap.add_argument('--no-continuation',action='store_true',help='Skip low-learning-rate continuation')
ap.add_argument('--skip-test',action='store_true',help='Do not evaluate final test (for provisional runs)')
ap.add_argument('--eval-base',action='store_true',help='Also evaluate zero-shot ByT5 baseline at the end')
ap.add_argument('--max-microbatch',type=int,choices=[1,2,4],default=4)
args=ap.parse_args()

import pandas as pd

def verify_data():
    frames={k:pd.read_csv(ROOT/'data'/f'{k}_aligned.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig') for k in ('train','val','test')}
    assert {k:len(df) for k,df in frames.items()}=={'train':1072,'val':230,'test':229}
    seen={k:set(df.ID) for k,df in frames.items()}
    blocks={k:set(df.Block) for k,df in frames.items()}
    for left,right in [('train','val'),('train','test'),('val','test')]:
        assert not seen[left]&seen[right],f'Overlapping IDs: {left}/{right}'
        assert not blocks[left]&blocks[right],f'Overlapping blocks: {left}/{right}'
    direct={k:pd.read_csv(ROOT/'data'/f'{k}_direct_pairs.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig') for k in frames}
    assert {k:len(df) for k,df in direct.items()}=={'train':2144,'val':460,'test':458}
    print('PASS: data counts and ID/block separation')
    return direct

direct=verify_data()
if args.check_data: raise SystemExit(0)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
if not torch.cuda.is_available():
    raise RuntimeError('CUDA GPU required for this FP32 training. Use a Colab T4 runtime.')
MODEL_NAME='google/byt5-small'
SEED=42
SMOKE_TEST=args.smoke_test
RUN_FOUNDATION=True
RUN_DIRECT_CONTINUATION=not args.no_continuation
RUN_FINAL_TEST=not args.skip_test
EVAL_PRETRAINED_ZERO_SHOT=args.eval_base
EVAL_OLD_MODELS_SHARED_ONLY=False
OLD_MODELS={}
FOUNDATION_MAX_EPOCHS=21
FOUNDATION_MIN_EPOCHS=8
FOUNDATION_PATIENCE=5
FOUNDATION_LR=4e-4
CONTINUATION_EPOCHS=4
CONTINUATION_LR=2e-5
WEIGHT_DECAY=0.01
LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.0
TARGET_MODULES=['q','k','v','o','wi_0','wi_1','wo']
EOS_WEIGHT=2.0
EFFECTIVE_BATCH=16
BATCH_TRY=args.max_microbatch
MAX_SOURCE_TOKENS=512
MAX_TARGET_TOKENS=384
MAX_NEW_TOKENS=144
GRAD_CLIP=1.0
DATA_DIR=ROOT/'data'
SPLIT_REPORT=json.loads((ROOT/'data'/'split_manifest.json').read_text(encoding='utf8'))
OUTPUT_BASE=args.out.resolve()
RUN_DIR=OUTPUT_BASE/(('SMOKE_' if SMOKE_TEST else 'RUN_')+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
FOUNDATION_DIR=RUN_DIR/'01_fresh_foundation'
CONTINUATION_DIR=RUN_DIR/'02_direct_continuation'
TEST_DIR=RUN_DIR/'03_final_test'
for p in [FOUNDATION_DIR,CONTINUATION_DIR,TEST_DIR]: p.mkdir(parents=True,exist_ok=True)
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32=False
DEVICE=torch.device('cuda')
OLD_ADAPTER_DIR=ROOT/'models'/'historical_adapters'
old_test_df=pd.read_csv(ROOT/'data'/'original_heldout_test_direct_pairs.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig')
old_val_df=pd.read_csv(ROOT/'data'/'original_validation_direct_pairs.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig')
print('Starting',RUN_DIR,'on',torch.cuda.get_device_name(0),'| SMOKE_TEST:',SMOKE_TEST)


# Catch Colab's old optional torchao *before* PEFT tries to create LoRA.
from importlib import metadata as _package_metadata
from packaging.version import Version as _Version
try:
    _tao = _package_metadata.version('torchao')
except _package_metadata.PackageNotFoundError:
    _tao = None
if _tao is not None and _Version(_tao) < _Version('0.16.0'):
    raise RuntimeError(f'Found torchao {_tao}, incompatible with current PEFT. '
                       'Run the setup cell to uninstall it, restart the Colab runtime, and rerun from top.')
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    import sacrebleu
except Exception as exc:
    print('Model dependency import error:',repr(exc))
    print('If the traceback mentions torchvision::nms, repair mismatched torch/torchvision versions or use a working text-only environment.')
    raise

tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
EOS=tokenizer.eos_token_id;PAD=tokenizer.pad_token_id
assert EOS is not None and PAD is not None and EOS != PAD

def direction_prompt(r):return f"[{r['src_lang'].upper()} TO {r['tgt_lang'].upper()}] {r['src']}"

def encode_frame(df):
    encoded=[];max_a=0;max_b=0
    for r in df.to_dict('records'):
        a=tokenizer(direction_prompt(r),add_special_tokens=True,truncation=False)
        b=tokenizer(r['tgt'],add_special_tokens=True,truncation=False)['input_ids']
        if not b or b[-1]!=EOS or b.count(EOS)!=1:raise ValueError('Missing/extra target EOS for ID '+r['ID'])
        if len(a['input_ids'])>MAX_SOURCE_TOKENS or len(b)>MAX_TARGET_TOKENS:
            raise ValueError(f'Token limit exceeded at ID {r["ID"]} (source {len(a["input_ids"])}; target {len(b)}). Review instead of truncating.')
        max_a=max(max_a,len(a['input_ids']));max_b=max(max_b,len(b))
        encoded.append({'input_ids':a['input_ids'],'attention_mask':a['attention_mask'],'labels':b})
    return encoded,(max_a,max_b)

encoded_train, train_limits=encode_frame(direct['train'])
encoded_val, val_limits=encode_frame(direct['val'])
print('Train max source/target tokens:',train_limits,'| Validation:',val_limits)

class EncodedDataset(Dataset):
    def __init__(self,items):self.items=items
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]

collator=DataCollatorForSeq2Seq(tokenizer=tokenizer,model=None,padding='longest',label_pad_token_id=-100,return_tensors='pt')
def normalize(s):return ' '.join(str(s).casefold().split())

model=None
trainable=[]
MICRO_BS=None;ACCUM=None
DEVICE=torch.device('cuda')

def clear_model():
    global model,trainable
    if model is not None:
        previous=model;model=None;trainable=[]
        del previous;gc.collect();torch.cuda.empty_cache()

def load_base():
    try:base=AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME,dtype=torch.float32)
    except TypeError:base=AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME,torch_dtype=torch.float32)
    base.config.use_cache=False
    return base

def create_fresh_lora():
    global model,trainable
    clear_model()
    base=load_base()
    cfg=LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,r=LORA_R,lora_alpha=LORA_ALPHA,
                   target_modules=TARGET_MODULES,lora_dropout=LORA_DROPOUT,bias='none')
    model=get_peft_model(base,cfg).to(DEVICE)
    model.train();model.config.use_cache=False
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable:raise RuntimeError('No trainable LoRA tensors after initialization')
    print('FRESH LoRA attached to pretrained model; NOT loading previous adapters.')
    print('Trainable parameters:',sum(p.numel() for p in trainable))

def adapter_ok(path):
    path=Path(path)
    return path.is_dir() and (path/'adapter_config.json').is_file() and any((path/n).is_file() for n in ('adapter_model.safetensors','adapter_model.bin'))

def load_saved_lora(path,train=False):
    global model,trainable
    path=Path(path)
    if not adapter_ok(path):raise FileNotFoundError(f'Adapter missing or incomplete: {path}')
    clear_model()
    base=load_base()
    model=PeftModel.from_pretrained(base,str(path),is_trainable=train).to(DEVICE)
    model.config.use_cache=False
    trainable=[p for p in model.parameters() if p.requires_grad]
    if train and not trainable:raise RuntimeError('Saved adapter not trainable')
    print('Loaded saved adapter:',path,'| trainable:',train)

def move(b):return {key:value.to(DEVICE) for key,value in b.items()}

def loss_pair(b):
    y=b['labels']
    if not torch.all((y==EOS).sum(1)==1).item():raise ValueError('Unexpected EOS count in target')
    core=model.get_base_model() if hasattr(model,'get_base_model') else model
    dec=core.prepare_decoder_input_ids_from_labels(labels=y)
    output=model(input_ids=b['input_ids'],attention_mask=b['attention_mask'],decoder_input_ids=dec,use_cache=False,return_dict=True)
    logits=output.logits.float()
    ce=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100,reduction='none').reshape_as(y)
    weights=torch.where(y==EOS,torch.full_like(ce,EOS_WEIGHT),torch.ones_like(ce)).masked_fill(y==-100,0)
    weighted=(ce*weights).sum()/weights.sum().clamp_min(1)
    raw=ce.sum()/(y!=-100).sum().clamp_min(1)
    return weighted,raw

def memory_preflight():
    global MICRO_BS,ACCUM
    heavy=sorted(encoded_train,key=lambda x:len(x['input_ids'])+len(x['labels']),reverse=True)
    for bs in [x for x in (4,2,1) if x <= BATCH_TRY]:
        try:
            model.train();model.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
            testbatch=move(collator(heavy[:bs]))
            weighted,raw=loss_pair(testbatch)
            if not torch.isfinite(weighted):raise FloatingPointError('Nonfinite FP32 preflight loss')
            weighted.backward()
            grads=[p.grad for p in trainable if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):raise FloatingPointError('Missing/nonfinite LoRA gradient')
            peak=torch.cuda.max_memory_allocated()/2**30
            print('Preflight batch',bs,'| peak allocated GiB',round(peak,3))
            if peak < 0.88*(torch.cuda.get_device_properties(0).total_memory/2**30):
                MICRO_BS=bs;ACCUM=math.ceil(EFFECTIVE_BATCH/bs)
                print('Using microbatch',MICRO_BS,'and accumulation',ACCUM)
                return
            print('Insufficient VRAM headroom at batch',bs)
        except torch.cuda.OutOfMemoryError:
            print('CUDA out of memory with batch',bs)
        finally:
            model.zero_grad(set_to_none=True)
            if 'testbatch' in locals():del testbatch
            if 'weighted' in locals():del weighted
            if 'raw' in locals():del raw
            if 'grads' in locals():del grads
            gc.collect();torch.cuda.empty_cache()
    raise RuntimeError('No safe microbatch. Close other GPU applications and try BATCH_TRY=1.')

@torch.inference_mode()
def predict_df(dataframe,max_examples=None):
    previous_training=model.training;model.eval();model.config.use_cache=True
    outputs=[]
    try:
        for r in dataframe.to_dict('records')[:max_examples]:
            encoded=move(tokenizer(direction_prompt(r),return_tensors='pt'))
            generated=model.generate(**encoded,num_beams=1,do_sample=False,max_new_tokens=MAX_NEW_TOKENS,
                                     eos_token_id=EOS,pad_token_id=PAD,use_cache=True)
            ids=generated[0].tolist()
            start=model.config.decoder_start_token_id
            if ids and start is not None and ids[0]==start:ids=ids[1:]
            eos_found=EOS in ids
            txt=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
            outputs.append({'ID':r['ID'],'direction':r['src_lang']+'->'+r['tgt_lang'],
                            'src':r['src'],'reference':r['tgt'],'prediction':txt,
                            'eos_terminated':bool(eos_found),'hit_cap':not eos_found,
                            'exact_copy':normalize(txt)==normalize(r['src'])})
    finally:
        model.config.use_cache=False
        if previous_training:model.train()
    return pd.DataFrame(outputs)

def compute_metrics(predictions):
    out={}
    for key,d in list(predictions.groupby('direction',sort=True))+ [('ALL',predictions)]:
        pp=d.prediction.tolist(); refs=d.reference.tolist()
        out[key]={'n':int(len(d)),
                  'BLEU':round(float(sacrebleu.corpus_bleu(pp,[refs]).score),4),
                  'chrFpp':round(float(sacrebleu.corpus_chrf(pp,[refs],word_order=2).score),4),
                  'TER':round(float(sacrebleu.corpus_ter(pp,[refs]).score),4),
                  'EOS_pct':round(float(d.eos_terminated.mean()*100),2),
                  'copy_pct':round(float(d.exact_copy.mean()*100),2),
                  'hitcap_pct':round(float(d.hit_cap.mean()*100),2)}
    return out

@torch.inference_mode()
def validation_loss_raw():
    previous_training=model.training;model.eval();model.config.use_cache=False
    losses=[]
    try:
        for batch in DataLoader(EncodedDataset(encoded_val),batch_size=1,shuffle=False,collate_fn=collator,num_workers=0):
            _,raw=loss_pair(move(batch))
            if not torch.isfinite(raw):raise FloatingPointError('Nonfinite validation loss')
            losses.append(float(raw))
    finally:
        if previous_training:model.train()
    return float(np.mean(losses))

def evaluate_snapshot(folder,stage,epoch,global_step,train_raw_loss=None,elapsed_sec=None):
    folder.mkdir(parents=True,exist_ok=True)
    pred=predict_df(direct['val'],max_examples=8 if SMOKE_TEST else None)
    metrics=compute_metrics(pred)
    val_loss=None if SMOKE_TEST else validation_loss_raw()
    pred.to_csv(folder/'validation_predictions.csv',index=False,encoding='utf-8-sig')
    (folder/'validation_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    record={'stage':stage,'epoch':epoch,'global_optimizer_step':global_step,
            'train_raw_loss':train_raw_loss,'val_raw_loss':val_loss,
            **metrics['ALL'],'elapsed_min':round(elapsed_sec/60,2) if elapsed_sec is not None else None,
            'is_smoke_test':SMOKE_TEST}
    (folder/'record.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record

# REPLACEMENT for Colab notebook's "Start NEW LoRA foundation" code cell.
# Adds visible progress for training, generation and validation-loss evaluation.
# Keeps the same data, loss, optimizer, checkpoints, and metric computation.
from tqdm.auto import tqdm

@torch.inference_mode()
def predict_df(dataframe, max_examples=None):
    previous_training = model.training
    model.eval()
    model.config.use_cache = True
    outputs = []
    rows = dataframe.to_dict('records')[:max_examples]
    try:
        for r in tqdm(rows, total=len(rows), desc='Generating validation translations', leave=True):
            encoded = move(tokenizer(direction_prompt(r), return_tensors='pt'))
            generated = model.generate(
                **encoded, num_beams=1, do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=EOS, pad_token_id=PAD, use_cache=True
            )
            ids = generated[0].tolist()
            start = model.config.decoder_start_token_id
            if ids and start is not None and ids[0] == start:
                ids = ids[1:]
            eos_found = EOS in ids
            txt = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            outputs.append({
                'ID': r['ID'], 'direction': r['src_lang'] + '->' + r['tgt_lang'],
                'src': r['src'], 'reference': r['tgt'], 'prediction': txt,
                'eos_terminated': bool(eos_found), 'hit_cap': not eos_found,
                'exact_copy': normalize(txt) == normalize(r['src'])
            })
    finally:
        model.config.use_cache = False
        if previous_training:
            model.train()
    return pd.DataFrame(outputs)

@torch.inference_mode()
def validation_loss_raw():
    previous_training = model.training
    model.eval()
    model.config.use_cache = False
    losses = []
    loader = DataLoader(
        EncodedDataset(encoded_val), batch_size=1, shuffle=False,
        collate_fn=collator, num_workers=0
    )
    try:
        for batch in tqdm(loader, total=len(loader), desc='Calculating validation loss', leave=True):
            _, raw = loss_pair(move(batch))
            if not torch.isfinite(raw).item():
                raise FloatingPointError('Nonfinite validation loss')
            losses.append(float(raw))
    finally:
        if previous_training:
            model.train()
    return float(np.mean(losses))


def train_epochs(stage_name, folder, epochs, learning_rate,
                 initial_steps=0, patience=None, min_epochs=0):
    """Train with progress bars, saving each completed epoch for safe resumption."""
    global model, trainable
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / 'optimizer_resume.pt'
    history_path = folder / 'history.csv'
    signature_path = folder / 'stage_signature.json'
    signature = {
        'stage': stage_name, 'source_model': MODEL_NAME, 'seed': SEED,
        'dataset_sha256': SPLIT_REPORT['sha256']['train_direct_pairs.csv'],
        'learning_rate': learning_rate, 'weight_decay': WEIGHT_DECAY,
        'lora_rank': LORA_R, 'lora_alpha': LORA_ALPHA,
        'lora_dropout': LORA_DROPOUT, 'target_modules': TARGET_MODULES,
        'eos_weight': EOS_WEIGHT, 'effective_batch': EFFECTIVE_BATCH,
        'microbatch': MICRO_BS, 'accumulation': ACCUM,
        'smoke_test': SMOKE_TEST,
    }
    if signature_path.exists():
        existing = json.loads(signature_path.read_text(encoding='utf-8'))
        if existing != signature:
            raise RuntimeError('Unsafe resume: dataset/training settings differ from saved stage.')
    else:
        signature_path.write_text(json.dumps(signature, indent=2), encoding='utf-8')

    history, global_steps, start_epoch = [], initial_steps, 1
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    if state_path.exists():
        if not history_path.is_file():
            raise RuntimeError('Resume state exists but history.csv is missing.')
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        last_epoch = int(state['last_completed_epoch'])
        saved_adapter = folder / f'epoch_{last_epoch:02d}' / 'adapter'
        if not adapter_ok(saved_adapter):
            raise FileNotFoundError(f'Missing resume adapter: {saved_adapter}')
        load_saved_lora(saved_adapter, train=True)
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=WEIGHT_DECAY)
        optimizer.load_state_dict(state['optimizer'])
        history = pd.read_csv(history_path).where(lambda x: pd.notna(x), None).to_dict('records')
        if len(history) != last_epoch:
            raise RuntimeError('Resume history length does not match saved epoch.')
        global_steps = int(state['global_optimizer_step'])
        start_epoch = last_epoch + 1
        print(f'Resuming {stage_name} from epoch {start_epoch}', flush=True)
    elif history_path.exists():
        raise RuntimeError('History exists without optimizer state; inspect the run before resuming.')

    def ranking(r):
        return (float(r['chrFpp']), float(r['BLEU']), -float(r['copy_pct']))

    best = max((ranking(r) for r in history), default=None)
    best_epoch = max(history, key=ranking)['epoch'] if history else None
    no_gain = sum(1 for r in history if best_epoch is not None and int(r['epoch']) > int(best_epoch))
    started = time.time()
    if patience is not None and history and len(history) >= min_epochs and no_gain >= patience:
        print('Previously early-stopped; no additional epochs will run.')
        start_epoch = epochs + 1

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        model.config.use_cache = False
        gen = torch.Generator().manual_seed(SEED + 1000 * (stage_name == 'continuation') + epoch)
        loader = DataLoader(
            EncodedDataset(encoded_train), batch_size=MICRO_BS,
            shuffle=True, generator=gen, collate_fn=collator, num_workers=0
        )
        total_optimizer_steps = math.ceil(len(loader) / ACCUM)
        print(f'\n{stage_name.upper()} EPOCH {epoch}/{epochs} | '
              f'{len(loader)} microbatches | {total_optimizer_steps} optimizer steps', flush=True)
        optimizer.zero_grad(set_to_none=True)
        train_losses, steps_in_epoch = [], 0
        progress = tqdm(enumerate(loader), total=len(loader),
                        desc=f'{stage_name} epoch {epoch}: training', leave=True)
        for ix, batch in progress:
            batch = move(batch)
            loss, raw = loss_pair(batch)
            if not (torch.isfinite(loss).item() and torch.isfinite(raw).item()):
                raise FloatingPointError(f'Nonfinite loss in {stage_name}, epoch {epoch}, batch {ix}')
            group_start = (ix // ACCUM) * ACCUM
            group_size = min(ACCUM, len(loader) - group_start)
            (loss / group_size).backward()
            train_losses.append(float(raw.detach()))
            if (ix + 1) % ACCUM != 0 and ix + 1 != len(loader):
                continue
            norm = torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP, error_if_nonfinite=True)
            if not torch.isfinite(norm).item():
                raise FloatingPointError('Nonfinite gradient norm')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps_in_epoch += 1
            global_steps += 1
            if steps_in_epoch == 1 or steps_in_epoch % 10 == 0 or ix + 1 == len(loader):
                progress.set_postfix(steps=f'{steps_in_epoch}/{total_optimizer_steps}',
                                     loss=f'{float(np.mean(train_losses[-min(20,len(train_losses)) :])):.3f}',
                                     grad=f'{float(norm):.2f}')
            if SMOKE_TEST and steps_in_epoch >= 2:
                break
        progress.close()
        print(f'{stage_name} epoch {epoch}: training finished; '
              'starting validation generation (may take time)...', flush=True)
        epoch_folder = folder / f'epoch_{epoch:02d}'
        rec = evaluate_snapshot(
            epoch_folder, stage_name, epoch, global_steps,
            train_raw_loss=round(float(np.mean(train_losses)), 6),
            elapsed_sec=time.time() - started
        )
        print(f'{stage_name} epoch {epoch}: validation complete; saving adapter...', flush=True)
        adapter_folder = epoch_folder / 'adapter'
        model.save_pretrained(str(adapter_folder))
        tokenizer.save_pretrained(str(adapter_folder))
        rec.update({
            'optimizer_steps_this_epoch': steps_in_epoch,
            'learning_rate': learning_rate,
            'train_examples': len(direct['train']),
            'adapter_path': str(adapter_folder),
        })
        history.append(rec)
        pd.DataFrame(history).to_csv(history_path, index=False, encoding='utf-8-sig')
        print('EPOCH RESULT:', rec, flush=True)
        if not SMOKE_TEST:
            metric = ranking(rec)
            if best is None or metric > best:
                best, best_epoch, no_gain = metric, epoch, 0
                target = folder / 'best_adapter'
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(adapter_folder, target)
                (folder / 'best_record.json').write_text(
                    json.dumps(rec, indent=2), encoding='utf-8'
                )
            else:
                no_gain += 1

        # Save optimizer state at the end of every completed epoch.
        resume_data = {
            'last_completed_epoch': epoch,
            'global_optimizer_step': global_steps,
            'optimizer': optimizer.state_dict(),
        }
        tmp_path = folder / 'optimizer_resume.tmp.pt'
        print('Saving optimizer resume state...', flush=True)
        torch.save(resume_data, tmp_path)
        os.replace(tmp_path, state_path)
        print('Checkpoint saved:', epoch_folder, flush=True)
        if SMOKE_TEST:
            print('SMOKE TEST ONLY: scores are not final research results.')
            break
        if patience is not None and epoch >= min_epochs and no_gain >= patience:
            print(f'Early stopping at epoch {epoch}. Best epoch: {best_epoch}')
            break
        gc.collect()
        torch.cuda.empty_cache()

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    best_adapter = folder / ('epoch_01/adapter' if SMOKE_TEST else 'best_adapter')
    if not adapter_ok(best_adapter):
        raise FileNotFoundError(f'Expected best adapter is missing: {best_adapter}')
    return history, global_steps, best_adapter


# Same starting logic as the original notebook.
foundation_history = []
global_step = 0
if RUN_FOUNDATION:
    create_fresh_lora()
    memory_preflight()
    fresh_initial = RUN_DIR / '00_new_zero_initialized_validation'
    if not (fresh_initial / 'record.json').exists():
        print('Starting initial validation of fresh model...', flush=True)
        initial_val = evaluate_snapshot(fresh_initial, 'fresh_base_plus_zero_initialized_lora', 0, 0)
        print('Initial new split validation:', initial_val, flush=True)
    else:
        print('Initial validation already recorded:', fresh_initial)
    foundation_history, global_step, foundation_adapter = train_epochs(
        'foundation', FOUNDATION_DIR, FOUNDATION_MAX_EPOCHS, FOUNDATION_LR, 0,
        patience=FOUNDATION_PATIENCE, min_epochs=FOUNDATION_MIN_EPOCHS
    )
else:
    foundation_adapter = Path(EXISTING_FOUNDATION_ADAPTER).expanduser()
    if not adapter_ok(foundation_adapter):
        raise FileNotFoundError('Set EXISTING_FOUNDATION_ADAPTER to saved new-split adapter')
    if 'new_split_70_15_15' not in str(foundation_adapter):
        raise ValueError('Old-split adapter is not permitted: leakage risk')
    previous_history = FOUNDATION_DIR / 'history.csv'
    if previous_history.exists():
        foundation_history = pd.read_csv(previous_history).where(
            lambda x: pd.notna(x), None
        ).to_dict('records')
        global_step = int(foundation_history[-1]['global_optimizer_step']) if foundation_history else 0
    print('Reusing new-split foundation:', foundation_adapter)
print('FOUNDATION ADAPTER:', foundation_adapter)


continuation_history=[]
if RUN_DIRECT_CONTINUATION:
    load_saved_lora(foundation_adapter,train=True)
    memory_preflight()
    (CONTINUATION_DIR/'source_adapter.txt').write_text(str(foundation_adapter),encoding='utf-8')
    continuation_history,global_step,continuation_adapter=train_epochs(
        'continuation',CONTINUATION_DIR,CONTINUATION_EPOCHS,CONTINUATION_LR,global_step)
    selected_adapter=continuation_adapter
else:
    selected_adapter=foundation_adapter

# Choose the best new-split checkpoint ACROSS BOTH training stages using validation only.
# Additional direct fine-tuning can regress; never assume the final stage wins.
if not SMOKE_TEST and (FOUNDATION_DIR/'best_record.json').is_file() and (CONTINUATION_DIR/'best_record.json').is_file():
    f_rec=json.loads((FOUNDATION_DIR/'best_record.json').read_text(encoding='utf-8'))
    c_rec=json.loads((CONTINUATION_DIR/'best_record.json').read_text(encoding='utf-8'))
    def choose_key(r):return (r['chrFpp'],r['BLEU'],-r['copy_pct'])
    if choose_key(f_rec)>=choose_key(c_rec):
        selected_adapter=FOUNDATION_DIR/'best_adapter'
        print('Validation selected FOUNDATION (continuation was not better).')
    else:
        selected_adapter=CONTINUATION_DIR/'best_adapter'
        print('Validation selected CONTINUATION.')

records=foundation_history+continuation_history
if records:
    pd.DataFrame(records).to_csv(RUN_DIR/'validation_comparison.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(records)[['stage','epoch','global_optimizer_step','BLEU','chrFpp','TER','val_raw_loss','copy_pct','EOS_pct']].to_string(index=False))
print('VALIDATION-SELECTED new model:',selected_adapter)
print('IMPORTANT: Old validation scores and new validation scores come from DIFFERENT splits. Do not compare them as if measured on the same examples.')

final_rows=[]
if SMOKE_TEST or not RUN_FINAL_TEST:
    print('Final test skipped. SMOKE_TEST is',SMOKE_TEST,'RUN_FINAL_TEST is',RUN_FINAL_TEST)
else:
    if not adapter_ok(selected_adapter):raise FileNotFoundError('The selected NEW-SPLIT adapter is missing: '+str(selected_adapter))
    locked_selection={'new_model_adapter':str(selected_adapter),
                      'selected_using':'new split validation chrF++, BLEU tiebreak only',
                      'test_rows_new_full':len(direct['test']),
                      'shared_original_test_rows':len(old_test_df),
                      'note':'Do not tune from held-out test results.'}
    (TEST_DIR/'selection_locked_before_test.json').write_text(json.dumps(locked_selection,indent=2),encoding='utf-8')

    def eval_test_model(model_label,checkpoint,df,cohort):
        target=TEST_DIR/cohort/model_label
        target.mkdir(parents=True,exist_ok=True)
        if checkpoint is None:
            clear_model()
            global model,trainable
            model=load_base().to(DEVICE)
            trainable=[]
            model.eval()
            print('Evaluating UN-TUNED base model:',model_label,'on',cohort)
        else:
            load_saved_lora(checkpoint,train=False)
            model.eval()
            print('Evaluating:',model_label,'on',cohort)
        t0=time.perf_counter()
        pred=predict_df(df)
        metrics=compute_metrics(pred)
        pred.to_csv(target/'test_predictions.csv',index=False,encoding='utf-8-sig')
        (target/'test_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        elapsed=time.perf_counter()-t0
        for direction,vals in metrics.items():
            final_rows.append({'cohort':cohort,'model':model_label,'direction':direction,
                               **vals,'inference_elapsed_sec':round(elapsed,2),'adapter':str(checkpoint) if checkpoint else 'un-tuned google/byt5-small'})
        print(model_label,cohort,'ALL:',metrics['ALL'])
        clear_model()

    eval_test_model('new_70_15_15_selected',selected_adapter,direct['test'],'full_new_test')
    eval_test_model('new_70_15_15_selected',selected_adapter,old_test_df,'shared_original_test')
    if EVAL_PRETRAINED_ZERO_SHOT:
        eval_test_model('untuned_byt5_base',None,direct['test'],'full_new_test')
        eval_test_model('untuned_byt5_base',None,old_test_df,'shared_original_test')
    if EVAL_OLD_MODELS_SHARED_ONLY:
        for label,checkpoint in OLD_MODELS.items():
            if adapter_ok(checkpoint):
                # Historical models are NEVER evaluated on the new test examples beyond the original shared test rows.
                eval_test_model(label,checkpoint,old_test_df,'shared_original_test')
            else:
                print('SKIPPED unavailable historical adapter:',label,checkpoint)
    result=pd.DataFrame(final_rows)
    result.to_csv(TEST_DIR/'final_test_summary.csv',index=False,encoding='utf-8-sig')
    print('\nFINAL SHARED TEST COMPARISON (same 174 original test pairs):')
    print(result[(result.cohort=='shared_original_test')&(result.direction=='ALL')][['model','n','BLEU','chrFpp','TER','copy_pct','EOS_pct']].to_string(index=False))
    print('\nNEW SPLIT FULL TEST (458 pairs):')
    print(result[(result.cohort=='full_new_test')&(result.direction=='ALL')][['model','n','BLEU','chrFpp','TER','copy_pct','EOS_pct']].to_string(index=False))