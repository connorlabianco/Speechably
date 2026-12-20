"""Regenerate a small deterministic parity fixture, without any private speech."""
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'backend'))
from services.fusion import fuse_utterances, FusionConfig

config = FusionConfig.from_dict(json.loads((root/'backend/fusion_config.json').read_text()))
rows = []
for i, (voice, word, duration, intensity) in enumerate([
        (.13, .85, 4, .9), (.68, .75, 4, .85), (.94, .22, .5, .8),
        (.94, .32, 4, .1), (.29, .23, 4, .7), (.95, .2, 4, .9)]):
    rows.append(dict(start=5*i, end=5*i+duration, text="This line contains exactly six different words", n_words=7,
                     voice_raw=dict(valence=voice, arousal=.6, dominance=.54),
                     words=dict(valence=word, arousal=.48, dominance=.53, confidence=.85,
                                lexical_intensity=intensity)))
result = fuse_utterances(rows, config)
fixture = dict(rows=rows, expected=[{k: r[k] for k in ('status','p_incongruent','voice')} for r in result])
(root/'frontend/edge/fixture.json').write_text(json.dumps(fixture, indent=2)+'\n')
