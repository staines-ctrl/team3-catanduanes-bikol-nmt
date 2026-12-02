"""Checks for the final deployed two-direction Virac/Pandan model and split."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model_core import prompt_for


def test_translation_tags():
    assert prompt_for('Sain ako?', 'bcl_South', 'bcl_North') == '[VIRAC TO PANDAN] Sain ako?'
    assert prompt_for('Hiin ka?', 'bcl_North', 'bcl_South') == '[PANDAN TO VIRAC] Hiin ka?'


def test_english_not_claimed_supported():
    import pytest
    with pytest.raises(ValueError):
        prompt_for('Hello', 'eng_Latn', 'bcl_South')


def test_final_data_exists_and_has_no_id_leakage():
    import pandas as pd
    ids = {}
    for split, expected in [('train', 1072), ('val', 230), ('test', 229)]:
        p = ROOT / 'data' / f'{split}_aligned.csv'
        assert p.is_file(), p
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert len(df) == expected
        assert df.ID.is_unique
        ids[split] = set(df.ID)
    assert not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
