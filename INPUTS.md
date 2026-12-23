# Input requirements and execution

All paths are relative to the repository root. Obtain authorization through the relevant study before accessing records. Study data and derived files must remain in an approved local environment. There is no automatic data download.

## Access and preparation

Start with [CHARLS](https://charls.charlsdata.com/) for the national survey and pilot releases. For international surveys, consult [Gateway to Global Aging Data](https://g2aging.org/harmonized-data/overview) and the individual study repositories, including [HRS](https://hrsdata.isr.umich.edu/), [ELSA](https://www.elsa-project.ac.uk/), [SHARE](https://share-eric.eu/) and [MHAS](https://www.mhasweb.org/). Follow each provider's rules on access, processing and redistribution.

The cleaned workbook and six harmonized CSV exports were prepared upstream. Their original conversion programs and complete export-version history are unavailable. A standard public release may require additional preparation. Check field definitions, missing-value conventions, lagged identifiers, interview dates, and coding of assistance before using different releases.

### National study

| Local path or pattern | Required content |
| --- | --- |
| `inputs/charls.xlsx` | Cleaned long-format workbook, one record per person and wave, covering the national survey years from 2011 through 2020 |
| `inputs/charls/*_psu.dta` | Sampling units, including communityID, province, and urban_nbs |
| `inputs/charls/*H_CHARLS_D_Data.dta` | Harmonized CHARLS version D with longitudinal identifiers and activity items |
| `inputs/charls/health_2011.dta`, `health_2013.dta`, `health_2015.dta`, `health_2018.dta` | Original national health and functioning modules, all in the same directory |
| `inputs/pilot/**/*All_data*rar` | Original 2008 pilot archive |
| `inputs/pilot/**/*resurvey*zip` | Follow-up pilot archive for 2012 |

Use one file per pattern. The pilot reader searches recursively and requires a RAR-capable libarchive executable available as `tar`. See [pilot.py](analysis/charls_function_entropy/scripts/pilot.py) for expected archive members.

The first worksheet must use shared strings. [prepare.py](analysis/charls_entropy_validation/scripts/prepare.py) defines the selected columns and disease indicators. The workbook requires ID, wave, communityID, iwy, iwm, gender, age, edu, rural, province, cesd10, adlab_c, chronic, and the fields in `DISEASES`. The fold reconstruction uses baseline CES-D completeness. Only physical activity indicators enter the functional transition network. The optional later-wave input in the clinical module is unused by the default workflow.

### International studies

Place the following long-format exports in `inputs/external/`. Use the expected lowercase filenames. The linked readers define the required column names and coding rules.

| Exports | Reader |
| --- | --- |
| `hrs.csv`, `elsa.csv` | [US and England](analysis/charls_function_entropy/multicohort/work/usuk/extract_usuk.py) |
| `share.csv` | [SHARE](analysis/charls_function_entropy/multicohort/work/share/extract_share.py) |
| `mhas.csv`, `klosa.csv`, `lasi.csv` | [Mexico, Korea, and India](analysis/charls_function_entropy/multicohort/work/asiamx/extract_asiamx.py) |

## Environments

Use two isolated Python 3.12 environments. The first panel-preparation step has separate NumPy, pandas, and lxml requirements. Other stages run in the main environment. The requirement files record versions used for this analysis.

```bash
python -m venv .venv-main
python -m venv .venv-panel
```

On macOS or Linux, from the project root, run the following commands after preparing the licensed inputs.

```bash
.venv-main/bin/python -m pip install -r requirements.txt
.venv-panel/bin/python -m pip install -r requirements-panel.txt
.venv-main/bin/python -B run_local.py --execute --panel-python .venv-panel/bin/python
```

On Windows, use the corresponding interpreters in PowerShell.

```powershell
.\.venv-main\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel.txt
.\.venv-main\Scripts\python.exe -B run_local.py --execute --panel-python .\.venv-panel\Scripts\python.exe
```

## Local outputs and safeguards

- Without `--execute`, the runner only prints the 22 commands. With it, the runner first checks for missing or ambiguous paths and stops on a failed stage. Keep Python assertions enabled.
- Use a fresh, private checkout for each run. The scripts write files into subdirectories of `analysis/`, including intermediate files within `multicohort/work/`. Repeating a run can replace earlier outputs.
- Review the generated cohort flows and wave inventory locally. The checks compare reconstructed estimates, model outputs, and sample accounting within the run. They cannot certify that a new input release is equivalent to an earlier export.
- The version-control exclusions are a safeguard. Inspect all staged files before any future commit. Keep all inputs, generated files, fitted parameters, and logs out of version control.

