# Exploration

Use this folder for Python scripts and notebooks that check data quality, summarize the dataset, or test analysis ideas. Give each file a name that describes the question it addresses, such as `check_missing_values.py`.

Clear notebook outputs and review cells and metadata before committing. Keep source data and generated outputs in authorized storage.

## Roboflow v10 photo audit

Use Python 3.12, Pillow 13.0.0, and ipykernel 7.4.0. Create a separate virtual environment on each operating system. The commands below install the notebook dependencies and run the same synthetic integration test without reading your real dataset.

Windows PowerShell

```powershell
python -m venv acanthosis.venv
.\acanthosis.venv\Scripts\python.exe -m pip install Pillow==13.0.0 ipykernel==7.4.0
.\acanthosis.venv\Scripts\python.exe exploration/test_audit_integration.py
```

Linux

```bash
python3.12 -m venv acanthosis.venv
./acanthosis.venv/bin/python -m pip install Pillow==13.0.0 ipykernel==7.4.0
./acanthosis.venv/bin/python exploration/test_audit_integration.py
```

### Run the notebooks

Open the project folder in VS Code and select the environment's Python kernel. Save the current notebook source before running it so the report identifies the saved code it hashes. Create or update `dataset.local.json` at the project root. Both notebooks use this file through the same Python loader, and Git ignores it.

```json
{
  "dataset_root": "D:/Research/Acanthosis-v10",
  "dataset_version": "roboflow-v10",
  "output_root": "D:/Research/Acanthosis-audit"
}
```

Use forward slashes in Windows JSON paths and replace the example paths with your own. On Linux use paths such as `/home/me/research/Acanthosis-v10`. Relative paths resolve against the configuration file. Keep the dataset outside the repository. Each of `train`, `valid`, and `test` should contain its original `_annotations.coco.json`. The optional `source_zip` setting includes the original archive in the hash manifest and enables the CRC check in notebook 01. If `output_root` is omitted, the default is an `acanthosis-audit-runs` sibling of the extracted dataset. The output folder must be separate from both the input tree and the repository.

1. [COCO integrity](01_coco_integrity.ipynb) checks split counts, image decoding and dimensions, annotation references, class counts, and bounding boxes.
2. [Duplicate and split audit](02_duplicate_and_split_audit.ipynb) checks exact duplicates, shared filename stems, and perceptual matches. It also provides the manual review steps for provenance, image quality, and split independence.

### Read the local evidence

Each run writes a separate `run.json` under the output folder. It records UTC timestamps, platform and dependency versions, Git commit when available, SHA-256 hashes of the saved notebook and shared module, parameters, input manifests, and findings. Input manifests include SHA-256 for every regular file in the extracted tree before and after the run, plus the ZIP if configured. A hash difference or an unreadable snapshot fails the run. Hash equality verifies what was observed before and after the run. Use the reports as local evidence for AUD-AN-003 and keep its manual decision format. The reports may contain relative filenames and annotation identifiers.

A missing or unreadable COCO file stops notebook 01. Missing images, failed decodes, invalid COCO records, broken references, and box findings are counted separately. Exact matches and perceptual candidates remain distinct in notebook 02. A completed run indicates that the checks ran and the source hashes matched. Dataset approval remains a separate review decision.

Module and test files currently live alongside the notebooks under the repository's existing Python allowlist. The final location remains subject to Git and documentation review.
