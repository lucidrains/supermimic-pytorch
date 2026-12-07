import re
from pathlib import Path

import torch

README = Path(__file__).resolve().parents[1] / 'README.md'

def test_readme_usage_runs():
    blocks = re.findall(r'```python\n(.*?)```', README.read_text(), flags = re.DOTALL)
    usage = [block for block in blocks if 'supermimic_pytorch' in block]
    assert len(usage) == 1, 'expected exactly one python usage block in README'

    namespace = {}
    exec(compile(usage[0], str(README), 'exec'), namespace)

    assert torch.isfinite(namespace['wm_loss'])
    assert torch.isfinite(namespace['actor_loss'])
