'''These programs require an authorized, private working copy.'''
import os
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
def private_root():
    path = os.environ.get('INSOMNIA_STUDY')
    if not path or not Path(path).expanduser().is_absolute():
        raise SystemExit('Set INSOMNIA_STUDY to an absolute path to a separate private working copy. See ANALYSIS.md.')
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir() or root == Path(root.anchor) or root.is_relative_to(SCRIPTS.parent) or (root / 'DATA_INDEX.csv').exists():
        raise SystemExit('Do not use a filesystem root or a release directory as a private working copy.')
    return root
