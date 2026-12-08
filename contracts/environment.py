"""Load local algorithm settings from BASKET_* assignments."""

import os
import shlex
from pathlib import Path


def load_environment(path: Path):
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, raw = line.removeprefix('export ').partition('=')
        key = key.strip()
        if not separator or not key.startswith('BASKET_') or not key.replace('_', '').isalnum():
            raise ValueError('Configuration only accepts BASKET_* assignments')
        tokens = shlex.split(raw, comments=True)
        if len(tokens) > 1:
            raise ValueError(f'Quote values with spaces: {key}')
        os.environ[key] = tokens[0] if tokens else ''
