"""Reuse fitted stopping, explicitly binding its frozen finite-encoding model."""
from pathlib import Path
import sys

from . import intervention_value, sequential_intervention_fit
from .expanded_intervention_model import load
from .common import read, save, sha


def main():
    # The existing trainer resolves this loader inside main. Its policy/value
    # targets and optimization remain unchanged in this isolated process.
    intervention_value.load = load
    sequential_intervention_fit.main()
    out = Path(sys.argv[sys.argv.index('--output')+1])
    manifest = read(out/'model.json')
    sources = ['src/local_goal/expanded_wait_fit.py', 'src/local_goal/expanded_intervention_model.py']
    manifest['finite_effect_adapter_sha256'] = {p: sha(p) for p in sources}
    save(out/'model.json', manifest)


if __name__ == '__main__':
    main()
