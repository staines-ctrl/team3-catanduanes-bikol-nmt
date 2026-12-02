#!/usr/bin/env python3
"""
make_split.py - reproducible train / val / test split for the Catanduanes dataset.

WHY BLOCKS, NOT RANDOM SENTENCES
  Each set (S01..S10) is a running dialogue: tomatoes -> onions -> garlic -> bananas...
  A random sentence split puts "The tomatoes are sixty pesos per kilo" in training and
  "I'll buy half a kilo of tomatoes" in the test set, which inflates scores. So we cut each
  set into blocks of BLOCK consecutive sentences and assign whole blocks to one split.

HOW
  * 10 topics x 20 blocks.  Per topic: 2 test blocks, 2 val blocks, 16 train blocks (80/10/10).
  * Many random draws are tried (seeded). The draw whose test AND val sets best match the
    whole pool on: share of sentences with both dialects, share of Pandan rows written by
    non-dominant translators, and mean English length, is kept.
  * The choice uses ONLY metadata. It never looks at model output, so it is not test tuning.

USAGE
  python make_split.py --status Catanduanes_Dialect_Translations_-_Status.csv \
                       --responses Catanduanes_Dialect_Translations_-_Responses.csv \
                       --out split

OUTPUTS (in --out)
  catanduanes_split.csv   side-by-side file with a Split column (train/val/test).
                          Put it in MyDrive/LLMs_of_Virac/data/ and it works with the notebook
                          and with tools/import_csv.py. Contains NO translator information.
  split_metadata.csv      per-sentence block, split and translator codes (for analysis only).
  split_report.txt        the numbers printed below.
"""
import argparse
import os
import random
import re
import sys

import pandas as pd

BLOCK = 5            # consecutive sentences per block
TEST_PER_TOPIC = 2   # blocks
VAL_PER_TOPIC = 2    # blocks
SEED = 42
N_DRAWS = 20000


def norm_key(t):
    return re.sub(r"[^a-z0-9ñ]+", " ", str(t).lower()).strip()


def load(status_path, responses_path):
    st = pd.read_csv(status_path, dtype=str, keep_default_na=False)
    rs = pd.read_csv(responses_path, dtype=str, keep_default_na=False)
    st["English"] = st["English"].str.strip()
    rs["Translation"] = rs["Translation"].str.strip()
    rs = rs[rs["Translation"] != ""]
    return st, rs


def build_table(st, rs):
    dominant = rs[rs.Dialect == "Pandan"]["Translator code"].value_counts().index[0]
    rows = []
    for _, r in st.iterrows():
        sid = r["ID"]
        v = rs[(rs.ID == sid) & (rs.Dialect == "Virac")]
        p = rs[(rs.ID == sid) & (rs.Dialect == "Pandan")]
        num = int(sid.split("-")[1])
        rows.append(dict(
            ID=sid, Set=r["Set"], Topic=r["Topic"], English=r["English"],
            block=f"{r['Set']}-B{(num - 1) // BLOCK + 1:02d}",
            virac=list(v["Translation"]), pandan=list(p["Translation"]),
            virac_translators=";".join(v["Translator code"]),
            pandan_translator=p["Translator code"].iloc[0] if len(p) else "",
        ))
    df = pd.DataFrame(rows)
    df["has_virac"] = df.virac.map(len) > 0
    df["has_pandan"] = df.pandan.map(len) > 0
    df["has_both"] = df.has_virac & df.has_pandan
    df["pandan_is_dominant"] = df.apply(
        lambda r: (r.pandan_translator == dominant) if r.has_pandan else None, axis=1)
    df["pan_nd"] = df.has_pandan & (df.pandan_is_dominant == False)  # noqa: E712
    df["words"] = df.English.str.split().map(len)
    return df, dominant


def choose_blocks(df, seed=SEED, n_draws=N_DRAWS):
    """Pick test/val blocks per topic; return {block: split}."""
    usable = df[df.has_virac | df.has_pandan]
    agg = usable.groupby("block").agg(
        n=("ID", "size"), both=("has_both", "sum"), pan=("has_pandan", "sum"),
        nd=("pan_nd", "sum"), words=("words", "sum"))
    blocks_by_topic = df.groupby("Topic").block.unique().to_dict()
    blocks_by_topic = {t: sorted(b) for t, b in blocks_by_topic.items()}
    tot = agg.sum()
    target = dict(both=tot.both / tot.n, nd=tot.nd / tot.pan, words=tot.words / tot.n)

    def loss(blocks):
        a = agg.reindex(blocks).fillna(0).sum()
        if a.n == 0 or a.pan == 0:
            return 1e9
        return (((a.both / a.n - target["both"]) / 0.05) ** 2
                + ((a.nd / a.pan - target["nd"]) / 0.05) ** 2
                + ((a.words / a.n - target["words"]) / 0.5) ** 2)

    rng = random.Random(seed)
    k = TEST_PER_TOPIC + VAL_PER_TOPIC
    best = (1e18, None)
    for _ in range(n_draws):
        test, val = [], []
        for t in sorted(blocks_by_topic):
            pick = rng.sample(blocks_by_topic[t], k)
            test += pick[:TEST_PER_TOPIC]
            val += pick[TEST_PER_TOPIC:]
        score = loss(test) + loss(val)
        if score < best[0]:
            best = (score, (test, val))
    test, val = best[1]
    split_of = {b: "train" for bl in blocks_by_topic.values() for b in bl}
    split_of.update({b: "test" for b in test})
    split_of.update({b: "val" for b in val})
    return split_of, target, best[0]


def report(df, dominant, target, n_status):
    out = []
    p = out.append
    p(f"Pool: {n_status} sentences in status file; {len(df)} have at least one translation (used); "
      f"{int(df.has_both.sum())} have both dialects.")
    p(f"Dominant Pandan translator: {dominant} "
      f"({int((df.pandan_translator == dominant).sum())}/{int(df.has_pandan.sum())} Pandan sentences)")
    p(f"Block size {BLOCK}; per topic {TEST_PER_TOPIC} test / {VAL_PER_TOPIC} val blocks; seed {SEED}; draws {N_DRAWS}\n")
    p(f"{'split':6} {'sent':>5} {'both':>5} {'Virac':>6} {'Pandan':>7} {'Pandan by non-dominant':>23} {'mean words':>11}")
    for s in ("train", "val", "test"):
        d = df[df.Split == s]
        nd = int(d.pan_nd.sum()); pn = int(d.has_pandan.sum())
        p(f"{s:6} {len(d):5d} {int(d.has_both.sum()):5d} {int(d.has_virac.sum()):6d} {pn:7d} "
          f"{nd:5d} ({nd / max(pn, 1):5.1%})       {d.words.mean():11.2f}")
    p(f"{'pool':6} target: both {target['both']:.1%}, non-dominant Pandan {target['nd']:.1%}, "
      f"mean words {target['words']:.2f}")
    p("\nSentences per topic and split:")
    p(pd.crosstab(df.Topic, df.Split).to_string())
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", default="Catanduanes_Dialect_Translations_-_Status.csv")
    ap.add_argument("--responses", default="Catanduanes_Dialect_Translations_-_Responses.csv")
    ap.add_argument("--out", default="split")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    st, rs = load(a.status, a.responses)
    df, dominant = build_table(st, rs)
    df = df[df.has_virac | df.has_pandan].copy()          # drop sentences nobody translated
    full_df, _ = build_table(st, rs)                      # blocks need the full ID range
    split_of, target, _ = choose_blocks(full_df)
    df["Split"] = df.block.map(split_of)

    # ---- sanity checks -------------------------------------------------------------------
    assert df.Split.notna().all()
    assert (df.groupby("block").Split.nunique() == 1).all(), "a block was split across sets"
    df["key"] = df.English.map(norm_key)
    clash = df.groupby("key").Split.nunique()
    assert (clash == 1).all(), f"same sentence (ignoring punctuation) in different splits: {list(clash[clash > 1].index)}"
    assert df.ID.is_unique

    # ---- files ---------------------------------------------------------------------------
    side = pd.DataFrame({
        "ID": df.ID, "Set": df.Set, "Topic": df.Topic, "Block": df.block, "English": df.English,
        "Virac 1": df.virac.map(lambda x: x[0] if len(x) > 0 else ""),
        "Virac 2": df.virac.map(lambda x: x[1] if len(x) > 1 else ""),
        "Pandan 1": df.pandan.map(lambda x: x[0] if len(x) > 0 else ""),
        "Split": df.Split})
    side.to_csv(os.path.join(a.out, "catanduanes_split.csv"), index=False, encoding="utf-8-sig")
    df[["ID", "block", "Split", "has_virac", "has_pandan", "has_both", "pandan_translator",
        "pandan_is_dominant", "virac_translators"]].to_csv(
        os.path.join(a.out, "split_metadata.csv"), index=False, encoding="utf-8-sig")
    text = report(df, dominant, target, len(st))
    open(os.path.join(a.out, "split_report.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
