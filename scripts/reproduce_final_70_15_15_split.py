#!/usr/bin/env python3
"""Reproduce the FINAL 70/15/15 block-isolated direct translation split.

Extracted and adapted from the actual executed Colab T4 notebook's split cell.
Preserves the previous held-out test/validation blocks to provide a shared
comparison set; does not simply shuffle all 1,531 sentences.
"""
import argparse,hashlib,json,random
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=ROOT/'data/source/reviewed_standardized_original.csv')
    ap.add_argument('--flagged',type=Path,default=ROOT/'data/flagged_15_removed_rows.csv')
    ap.add_argument('--old-test',type=Path,default=ROOT/'data/original_heldout_test_direct_pairs.csv')
    ap.add_argument('--old-val',type=Path,default=ROOT/'data/original_validation_direct_pairs.csv')
    ap.add_argument('--out',type=Path,default=ROOT/'data/reproduced_split')
    args=ap.parse_args()
    source_df=pd.read_csv(args.source,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    flagged_df=pd.read_csv(args.flagged,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    old_test_df=pd.read_csv(args.old_test,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    old_val_df=pd.read_csv(args.old_val,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    banned=set(flagged_df.ID)
    if len(source_df)!=1690 or len(banned)!=15: raise ValueError('Source/flagged counts changed')
    if set(source_df.loc[source_df.ID.isin(banned),'Split'])!={'train'}: raise ValueError('Flagged ID not exclusively in historical training')
    complete=source_df[['English','Virac 1','Pandan 1']].apply(lambda c:c.str.strip().ne('')).all(axis=1)
    aligned=source_df.loc[complete & ~source_df.ID.isin(banned)].copy()
    if len(aligned)!=1531 or aligned.ID.nunique()!=1531: raise ValueError('Unexpected complete-alignment total')
    sizes=aligned.groupby('Block').size().to_dict()
    tb=set(aligned.loc[aligned.Split.eq('train'),'Block'])
    vb=set(aligned.loc[aligned.Split.eq('val'),'Block'])
    sb=set(aligned.loc[aligned.Split.eq('test'),'Block'])
    if tb&vb or tb&sb or vb&sb: raise ValueError('Original Block leakage')
    n=len(aligned); nt=round(n*0.7); nv=round(n*.15); ns=n-nt-nv
    blocks=sorted(tb); random.Random(42).shuffle(blocks)
    def pick(pool,goal):
        paths={0:()}
        for b in pool:
            size=sizes[b]
            for total,chosen in sorted(list(paths.items()),reverse=True):
                new=total+size
                if new<=goal and new not in paths: paths[new]=chosen+(b,)
            if goal in paths: break
        if goal not in paths: raise RuntimeError(f'Block split cannot reach {goal}')
        return set(paths[goal])
    add_test=pick(blocks,ns-sum(sizes[b] for b in sb))
    add_val=pick([b for b in blocks if b not in add_test],nv-sum(sizes[b] for b in vb))
    test_blocks=sb|add_test
    val_blocks=vb|add_val
    train_blocks=tb-add_test-add_val
    assert not(train_blocks&val_blocks or train_blocks&test_blocks or val_blocks&test_blocks)
    aligned['Split_70_15_15']=aligned.Block.map(lambda b:'test' if b in test_blocks else ('val' if b in val_blocks else 'train'))
    parts={s:aligned.loc[aligned.Split_70_15_15.eq(s)].copy().reset_index(drop=True) for s in ('train','val','test')}
    assert {k:len(v) for k,v in parts.items()}=={'train':1072,'val':230,'test':229}
    ids={k:set(v.ID) for k,v in parts.items()}
    assert not(ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
    assert set(old_test_df.ID).issubset(ids['test']) and len(old_test_df)==174 and old_test_df.ID.nunique()==86
    assert set(old_val_df.ID).issubset(ids['val']) and len(old_val_df)==172 and old_val_df.ID.nunique()==86
    for col in ['English','Virac 1','Pandan 1']:
        sets={k:set(v[col].str.strip().str.casefold()) for k,v in parts.items()}
        assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']),f'{col} sentence overlap'
    def make_direct(frame):
        items=[]
        for r in frame.to_dict('records'):
            v,p=r['Virac 1'].strip(),r['Pandan 1'].strip()
            items += [{'ID':r['ID'],'src_lang':'virac','tgt_lang':'pandan','src':v,'tgt':p},
                      {'ID':r['ID'],'src_lang':'pandan','tgt_lang':'virac','src':p,'tgt':v}]
        return pd.DataFrame(items)
    direct={k:make_direct(v) for k,v in parts.items()}
    assert {k:len(v) for k,v in direct.items()}=={'train':2144,'val':460,'test':458}
    args.out.mkdir(parents=True,exist_ok=True)
    for k in parts:
        parts[k].to_csv(args.out/f'{k}_aligned.csv',index=False,encoding='utf-8-sig')
        direct[k].to_csv(args.out/f'{k}_direct_pairs.csv',index=False,encoding='utf-8-sig')
    aligned.to_csv(args.out/'aligned_70_15_15.csv',index=False,encoding='utf-8-sig')
    manifest={'seed':42,'source_rows':1690,'complete_before_exclusions':1546,'excluded_IDs':sorted(banned),
              'aligned_rows':1531,'group_column':'Block','split_counts':{k:len(v) for k,v in parts.items()},
              'direct_counts':{k:len(v) for k,v in direct.items()},
              'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.glob('*.csv')}}
    (args.out/'split_replay_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PASS: 70/15/15 split:',manifest['split_counts'])
    for k in ['train_aligned.csv','val_aligned.csv','test_aligned.csv','train_direct_pairs.csv','val_direct_pairs.csv','test_direct_pairs.csv','aligned_70_15_15.csv']:
        got=pd.read_csv(args.out/k,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        frozen=pd.read_csv(ROOT/'data'/k,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        if not got.equals(frozen): raise AssertionError(f'Reproduced {k} differs from checked-in training export')
    print('PASS: reproduced outputs match all 7 checked-in split CSVs')
if __name__=='__main__': main()
