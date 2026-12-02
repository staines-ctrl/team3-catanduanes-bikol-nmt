"""Measure ACTUAL model inference latency. Run only when adapter is available.

Measures model.generate including tokenization, excludes first-time model loading.
Do not interpret input word counts as token counts in byte-level ByT5.
"""
from __future__ import annotations
import argparse,csv,statistics,platform,time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core import Translator


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=int,default=5);p.add_argument('--output',default='results/latency.csv');p.add_argument('--adapter');args=p.parse_args()
    if args.runs<3:p.error('Use at least three measured runs')
    t=Translator(adapter_path=args.adapter);t.load()
    # These are fixed meaningful input texts, length buckets reported by model tokenizer.
    examples={
      'short':'Sain ako makabal bagas?',
      'medium':'Sain ako makabal bagas? Ano an presyo sa merkado nindo ngunyan?',
      'long':'Sain ako makabal bagas? Ano an presyo sa merkado nindo ngunyan? Kaipuhan mi na maghali nin temprano ta maabot an pamilya asin may selebrasyon sa hapon.'}
    records=[]
    for key,text in examples.items():
        inputs=t.tokenizer('[VIRAC TO PANDAN] '+text,return_tensors='pt')
        tokens=int(inputs['input_ids'].shape[1])
        t.translate(text,'bcl_South','bcl_North') # warmup excluded
        timings=[]
        for i in range(args.runs):
            start=time.perf_counter();t.translate(text,'bcl_South','bcl_North')
            import torch
            if torch.cuda.is_available():torch.cuda.synchronize()
            timings.append((time.perf_counter()-start)*1000)
        records.append({'bucket':key,'input_byt5_tokens':tokens,'num_runs':len(timings),
                        'mean_ms':round(statistics.mean(timings),2),'median_ms':round(statistics.median(timings),2),
                        'min_ms':round(min(timings),2),'max_ms':round(max(timings),2),
                        'under_300ms':statistics.mean(timings)<=300,'hardware':str(t.device),
                        'model_loading_included':False})
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    print('Measured, not estimated:');[print(r) for r in records]

if __name__=='__main__':main()
