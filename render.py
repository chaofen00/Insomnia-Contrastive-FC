"""Render one or all public panels, never attempting to reconstruct individual dots."""
import argparse
import csv
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent / 'Data')
    parser.add_argument('--out', type=Path, default=HERE / 'rendered')
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--panel', help='Panel code such as F4c or S2b')
    parser.add_argument('--skip-surface', action='store_true', help='No Nilearn or mesh required')
    args = parser.parse_args()
    if not 72 <= args.dpi <= 600:
        parser.error('Use 72 to 600 dpi')
    with (HERE / 'FIGURE_INDEX.csv').open(encoding='utf-8') as f:
        items = list(csv.DictReader(f))
    if args.panel and not any(t['panel']==args.panel for t in items):
        parser.error('Unknown panel. See FIGURE_INDEX.csv.')
    if not (args.data / 'DATA_INDEX.csv').is_file():
        parser.error('Supply --data pointing to the extracted Data folder.')
    if args.out.resolve() == args.data.resolve() or args.out.resolve().is_relative_to(args.data.resolve()):
        parser.error('Choose an output folder outside Data.')
    os.environ.update(INSOMNIA_OUTPUT=str(args.out.resolve()), INSOMNIA_DATA=str(args.data.resolve()),
                      INSOMNIA_DPI=str(args.dpi), MPLBACKEND='Agg')
    from matplotlib import pyplot as plt
    import matplotlib as mpl
    done = set()
    for item in items:
        panel = item['panel']
        if args.panel and panel != args.panel:
            continue
        if item['access']=='Restricted' or (panel=='F3b' and args.skip_surface):
            print('Skipping', panel, item['access'])
            continue
        print('Rendering', panel, flush=True)
        with mpl.rc_context():
            runpy.run_path(str(HERE / item['script_in_code']), run_name='__main__')
            plt.close('all')
        done.add(panel)
    if not args.panel:
        for fig in sorted({t['panel'][:-1] for t in items}):
            required = {t['panel'] for t in items if t['panel'][:-1]==fig}
            if required <= done:
                with mpl.rc_context():
                    runpy.run_path(str(HERE/'figures'/fig/'assemble.py'),run_name='__main__')
                    plt.close('all')
    print('Rendered', len(done), 'panels. Details:', HERE / 'FIGURE_INDEX.csv')
    return 0 if done else 2

if __name__ == '__main__':
    sys.exit(main())
