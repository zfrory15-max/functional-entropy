"""Print the reconstruction order by default. Run only in an authorized local workspace."""
from pathlib import Path
import argparse
import subprocess
import sys

root = Path(__file__).resolve().parent
cache = Path('inputs/charls')
prior = Path('analysis/charls_entropy_validation/scripts')
derived = Path('analysis/charls_entropy_extension/scripts')
study = Path('analysis/charls_function_entropy')
multi = study/'multicohort'
ext = Path('inputs/external')

def schedule(py, panel_py):
    yield [py, prior/'split.py']
    yield [panel_py, prior/'prepare.py', '--xlsx', 'inputs/charls.xlsx']
    yield [py, prior/'model.py']
    yield [py, derived/'networks.py']
    for name in ['national_core', 'subgroups_importance', 'supplement_audit',
                 'supplement_sensitivity', 'pilot', 'clinical', 'community_prediction',
                 'main_tables', 'verify_study']:
        yield [py, study/'scripts'/f'{name}.py']
    yield [py, multi/'work/usuk/extract_usuk.py', '--source', ext]
    yield [py, multi/'work/share/extract_share.py', ext/'share.csv']
    yield [py, multi/'work/asiamx/extract_asiamx.py', '--raw', ext]
    yield [py, multi/'scripts/wave_inventory.py']
    for label in ['mobility6', 'assistance4', 'merge']:
        yield [py, multi/'scripts/compare.py', label]
    yield [py, multi/'scripts/group_entropy.py']
    yield [py, multi/'scripts/verify_transfer.py']

def check_inputs():
    required = [Path('inputs/charls.xlsx')] + [ext / f'{name}.csv' for name in ['hrs', 'elsa', 'share', 'mhas', 'klosa', 'lasi']]
    missing = [str(f) for f in required if not (root/f).is_file()]
    for pat in ['*_psu.dta', '*H_CHARLS_D_Data.dta',
                *(f'health_{year}.dta' for year in (2011, 2013, 2015, 2018))]:
        if len(list((root/cache).glob(pat))) != 1:
            missing.append(str(cache / pat))
    for pat in ['*All_data*rar', '*resurvey*zip']:
        if len(list((root/'inputs/pilot').rglob(pat))) != 1:
            missing.append('inputs/pilot/' + pat)
    if missing:
        raise SystemExit('Missing or ambiguous input paths. Check the README.\n' + '\n'.join(missing))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel-python', help='Path to Python in the separate panel-preparation environment.')
    ap.add_argument('--execute', action='store_true', help='Run the full workflow, writing private intermediates locally.')
    a = ap.parse_args()
    if a.execute:
        if not __debug__:
            ap.error('Run without Python optimization so validation checks stay enabled.')
        if not a.panel_python or not Path(a.panel_python).is_file():
            ap.error('Pass --panel-python with the path to the panel interpreter.')
        check_inputs()
    panel = Path(a.panel_python).resolve() if a.panel_python else 'PANEL_PYTHON'
    for exe, *args in schedule(sys.executable, panel):
        command = [str(exe), '-B', '-X', 'utf8', *map(str, args)]
        print(subprocess.list2cmdline(command), flush=True)
        if a.execute:
            subprocess.run(command, cwd=root, check=True)

if __name__ == '__main__':
    main()
