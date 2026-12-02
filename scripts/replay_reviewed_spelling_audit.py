#!/usr/bin/env python3
"""Replay the documented 12 sentence-level reviewer corrections.

Reconstructed from the team's recorded `catanduanes_reviewed_replacement_audit.csv`.
This script is a reproducible replay, NOT a recovered original preprocessing program.
Only edits evidenced in the audit file are performed; earlier manual collection,
alignment and normalization are not re-created from undocumented inputs.
"""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--before',type=Path,default=ROOT/'data/source/catanduanes_standardized_split_before_review.csv')
    pa.add_argument('--audit',type=Path,default=ROOT/'data/source/catanduanes_reviewed_replacement_audit.csv')
    pa.add_argument('--out',type=Path,default=ROOT/'data/source/reviewed_standardized_replayed.csv')
    args=pa.parse_args()
    df=pd.read_csv(args.before,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    audit=pd.read_csv(args.audit,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    assert len(df)==1690 and df.ID.is_unique, 'Unexpected input; refusing edits'
    seen=set()
    for a in audit.itertuples(index=False):
        key=(a.ID, a.Column)
        if key in seen: raise ValueError(f'Duplicate audited correction {key}')
        seen.add(key)
        if a.Column not in df.columns: raise KeyError(a.Column)
        match=df.ID.eq(a.ID)
        if match.sum()!=1: raise ValueError(f'ID missing/nonunique: {a.ID}')
        before=df.loc[match,a.Column].iloc[0]
        if before!=a.Original:
            raise ValueError(f'Original mismatch for {a.ID} {a.Column}: audit replay cannot continue')
        df.loc[match,a.Column]=a.Revised
    args.out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out,index=False,encoding='utf-8-sig')
    canonical=ROOT/'data/source/reviewed_standardized_original.csv'
    if canonical.exists():
        expected=pd.read_csv(canonical,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        if not df.equals(expected): raise AssertionError('Audit replay does not match reviewed source!')
        print('PASS: audited corrections exactly reproduce reviewed standardized dataset')
    print('Rows:',len(df),'| corrections:',len(audit),'| output:',args.out)
if __name__=='__main__': main()
