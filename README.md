# Explainable MI Classification

Run commands from this repository using Python 3.11.

## Setup

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set the split CSV, dataset paths, device and training settings in `config.json`.

## Training

Check inputs, then start a new run:

```sh
python run_pipeline.py --config config.json --preflight
python -u run_pipeline.py --config config.json --output runs/experiment
```

Resume training or check progress:

```sh
python -u run_pipeline.py --resume runs/experiment
python run_pipeline.py --resume runs/experiment --status
```

Alternatively, run the stages separately:

```sh
python -u run_pipeline.py --stage detector --output runs/staged
python -u run_nas.py --resume runs/staged --kinds gnn
python -u run_classifiers.py --resume runs/staged
python run_classifiers.py --resume runs/staged --summarize-only
```

Use the same run directory for dependent stages. Add `--folds 1` to train one fold.

Standalone model scripts also retain train-only models selected by validation F1;
they do not refit on validation subjects or select using test scores.

## Prediction and explanations

Use a completed run directory:

```sh
python run_inference.py --run runs/experiment --fold 1 --models nasgnn --verify
python run_xai.py --run runs/experiment --folds 1 --verify-only
python -u run_xai.py --run runs/experiment --folds 1 --all-test --output output/xai
```

## Detector evaluation

```sh
python evaluate_detector.py --run runs/experiment --folds 1 --device cpu
python detector_test_metrics.py --run runs/experiment --folds 1
python preview_detector_results.py --run runs/experiment --folds 1
```

Run any launcher with `--help` to see its options.
