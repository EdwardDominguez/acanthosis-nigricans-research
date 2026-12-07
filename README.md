# Acanthosis Nigricans Research

This repository tracks exploratory data analysis code and the information needed to reproduce experiments.

- [Exploration](exploration/README.md) holds reviewed Python scripts and notebooks.
- [Experiment records](experiments/README.md) holds short Markdown records for runs worth comparing or reproducing.

## Record an experiment

Create `experiments/YYYY-MM-DD-description.md` and record the objective, code commit, script or notebook path, and run command. Include the internal dataset and split versions, dependency versions, parameters, and random seed where applicable. Record aggregate metrics and an internal model reference if the run produces a model. Use version identifiers that contain no personal information or credentials.

## Review before committing

Write repository documentation, filenames, source comments, and user-facing text in English. Preserve identifiers and values required by existing file formats, published artifacts, and reproducibility records.

Keep medical images, personal information, secrets, datasets, and model files in authorized storage outside Git. Commit only reviewed internal references. Clear notebook outputs and inspect cells and metadata before staging. Review local paths, examples, and comments in source files.

Stage reviewed files by name and check them with `git diff --cached --stat` and `git diff --cached`. Git ignore rules filter paths and file extensions, so review the contents of each staged file.
