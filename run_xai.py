#!/usr/bin/env python3
"""Verify saved NAS-GNN predictions and generate the paper's two-stage XAI."""
import argparse
from pathlib import Path

import torch

from xai import explain_subject, load_context


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', '--resume', required=True, type=Path, dest='run')
    parser.add_argument('--folds', '--fold', nargs='+', type=int, choices=range(1, 6), default=[1])
    parser.add_argument('--model', choices=('nasgnn',), default='nasgnn')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--subject', '--subject_id', nargs='+', dest='subjects', help='Held-out test subject IDs')
    selection.add_argument('--all-test', action='store_true', help='Explain all test subjects in each selected fold')
    parser.add_argument('--verify-only', '--verify_only', action='store_true', help='Check all test predictions without writing or explaining')
    parser.add_argument('--output', type=Path, help='XAI root; outputs are grouped by fold/subject')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    if len(set(args.folds)) != len(args.folds):
        parser.error('Specify each fold once')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if not args.verify_only and not args.subjects and not args.all_test:
        parser.error('Specify --subject or --all-test, or use --verify-only')
    if args.subjects and len(set(args.subjects)) != len(args.subjects):
        parser.error('Specify each subject once')
    # Check membership in every requested fold before writing any explanations.
    import pandas as pd
    from common import split_fold_frames
    subjects = pd.read_csv(args.run / 'splits.csv', dtype={'SubjectID': str})
    for fold in args.folds:
        test_ids = split_fold_frames(subjects, fold)['test'].SubjectID.tolist()
        if args.subjects and not set(args.subjects) <= set(test_ids):
            parser.error(f'Every requested subject must be held out in fold {fold}')
    previous = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    results = []
    try:
        for fold in args.folds:
            context = load_context(args.run, fold, args.model)
            print(f"Fold {fold}: verified {context.verification['test_subjects']} saved test predictions "
                  f"(max probability error {context.verification['max_probability_error']:.3g})", flush=True)
            if args.verify_only:
                results.append(context.verification)
                continue
            selected = context.frames['test'].SubjectID.tolist() if args.all_test else args.subjects
            for subject in selected:
                result = explain_subject(context, subject, args.output, args.epochs, args.lr, args.seed)
                results.append(result)
                print(f"Fold {fold} {subject}: {result['result_type']}; MI probability {result['probability']:.6f}", flush=True)
    finally:
        torch.set_num_threads(previous)
    return results


if __name__ == '__main__':
    main()
