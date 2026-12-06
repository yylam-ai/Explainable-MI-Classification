#!/usr/bin/env python3
"""Detailed test-only detector error/PCK/variability metrics from frozen caches."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

# Allow this script to run directly from its organized subdirectory.
PIPELINE = Path(__file__).resolve().parent.parent
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from paths import load_catalog
import numpy as np
import pandas as pd
import torch

from common import ROOT, VIEWS, file_digest, fold_identity, write_json
from inputs import annotation_points
from progress import is_complete

THRESHOLDS = (.1, .2, .5)


def frame_metrics(reference, prediction):
    reference, prediction = np.asarray(reference, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if reference.shape != (48, 2) or prediction.shape != (48, 2):
        raise ValueError("Expected exactly 48 corresponding 2D points")
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite keypoint coordinates")
    residual = prediction - reference
    errors = np.linalg.norm(residual, axis=1)
    width, height = np.ptp(reference, axis=0)
    scale = float(np.sqrt(width * height))
    row = dict(mean_error_px=float(errors.mean()), point_error_sd_px=float(errors.std(ddof=1)),
        median_point_error_px=float(np.median(errors)), max_point_error_px=float(errors.max()),
        mkptsErr_legacy_percent=float(errors.mean() * 100 / 224), bbox_width_px=float(width),
        bbox_height_px=float(height), bbox_sqrt_area_px=scale, valid_bbox=bool(width > 0 and height > 0),
        pck_5px_fraction=float((errors < 5).mean()), pck_10px_fraction=float((errors < 10).mean()))
    for threshold in THRESHOLDS:
        row[f'pck_bbox_{int(threshold*100):03d}_fraction'] = \
            float((errors < threshold * scale).mean()) if row['valid_bbox'] else None
    return row, errors, residual


def summarize_group(group):
    errors = group.mean_error_px
    appearances = (len(group[['fold','subject']].drop_duplicates()) if 'fold' in group else group.subject.nunique())
    result = dict(frames=len(group), subject_appearances=int(appearances), distinct_subjects=int(group.subject.nunique()),
        mkptsErr_px=float(errors.mean()), mkptsErr_legacy_percent=float(group.mkptsErr_legacy_percent.mean()),
        frame_error_sd_px=float(errors.std(ddof=1)) if len(group) > 1 else None,
        frame_error_median_px=float(errors.median()), frame_error_q05_px=float(errors.quantile(.05)),
        frame_error_q95_px=float(errors.quantile(.95)), frame_error_min_px=float(errors.min()),
        frame_error_max_px=float(errors.max()), valid_bbox_frames=int(group.valid_bbox.sum()),
        invalid_bbox_frames=int((~group.valid_bbox).sum()),
        pck_5px_fraction=float(group.pck_5px_fraction.mean()),
        pck_10px_fraction=float(group.pck_10px_fraction.mean()))
    for threshold in THRESHOLDS:
        column = f'pck_bbox_{int(threshold*100):03d}_fraction'
        values = group[column].dropna()
        result[column] = float(values.mean()) if len(values) else None
    result['legacy_PCKh_05_fraction'] = result['pck_bbox_050_fraction']
    return result


def render(frame_table, curves, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for column, view in enumerate(VIEWS):
        subset = frame_table[frame_table.view == view]
        folds = sorted(subset.fold.unique())
        values = [subset.loc[subset.fold == fold, 'mean_error_px'].to_numpy() for fold in folds]
        axes[0, column].boxplot(values, tick_labels=[str(fold) for fold in folds], whis=(5,95),
                               showfliers=False, showmeans=True)
        axes[0, column].set(title=f'{view}: annotated test-frame error', xlabel='Saved fold',
                            ylabel='Mean of 48 point errors per frame (pixels)')
        axes[0, column].text(.02,.98,'Box: median/IQR; whiskers: 5th–95th percentile; triangle: mean',
                             transform=axes[0,column].transAxes,fontsize=8,va='top')
        for fold in folds:
            curve = curves[(curves.view == view) & (curves.fold == fold)]
            axes[1,column].plot(curve.threshold,curve.pck_fraction*100,alpha=.5,lw=1,label=f'Fold {fold}')
        mean = curves[curves.view == view].groupby('threshold').pck_fraction.mean()
        axes[1,column].plot(mean.index,mean.to_numpy()*100,color='black',lw=2,label='Fold arithmetic mean')
        axes[1,column].set(title=f'{view}: LV bounding-box normalized PCK',xlabel='Threshold × sqrt(reference bbox area)',
                           ylabel='Correct keypoints (%)',ylim=(0,101),xlim=(0,.5))
        axes[1,column].legend(fontsize=8,loc='lower right')
        for axis in axes[:,column]: axis.grid(alpha=.2)
    figure.suptitle('Frozen fold detectors: held-out annotated test frames\n'
                     'The repository calls bbox-normalized PCK@0.5 “PCKh”; no head normalization is used.',fontsize=12)
    figure.tight_layout(rect=(0,0,1,.94))
    figure.savefig(output/'detector_test_metrics.png',dpi=180)
    figure.savefig(output/'detector_test_metrics.pdf')
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=list(range(1,6)))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args(argv)
    if len(set(args.folds)) != len(args.folds): parser.error('Specify each fold once')
    run = args.run.resolve()
    subjects = pd.read_csv(run/'splits.csv')
    catalog = load_catalog(run)
    output = args.output or Path(__file__).resolve().parent/'results'/run.name/(
        'metrics_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True,exist_ok=False)
    frames, points, intervals, folds, curves, verified = [], [], [], [], [], []
    thresholds = np.linspace(0,.5,101)
    all_test_ids = set()
    for fold in args.folds:
        folder = run/f'fold_{fold}'
        identity = fold_identity(subjects,fold,run/'splits.csv')
        feature_dir = folder/'features'
        if not is_complete(feature_dir,fold=fold): raise ValueError(f'Incomplete cache: {feature_dir}')
        manifest = json.loads((feature_dir/'fold_manifest.json').read_text())
        if any(manifest.get(key) != value for key,value in identity.items()):
            raise ValueError(f'Feature split identity mismatch: {feature_dir}')
        with (feature_dir/'predicted_keypoints.pkl').open('rb') as stream: cache = pickle.load(stream)
        for view in VIEWS:
            detector_dir = folder/'detectors'/view
            if not is_complete(detector_dir,fold=fold,view=view): raise ValueError(f'Incomplete detector: {detector_dir}')
            weight = detector_dir/'best_model.pt'
            digest = file_digest(weight)
            if manifest['detector_weights'][view]['sha256'] != digest: raise ValueError('Cached detector weights differ')
            checkpoint = torch.load(weight,map_location='cpu',weights_only=True)
            if checkpoint['fold_manifest'] != identity or checkpoint['view'] != view:
                raise ValueError(f'Detector fold/split/view mismatch: {weight}')
            settings = checkpoint['input_settings']
            expected = set(subjects.loc[subjects[f'split_fold_{fold-1}']=='test','SubjectID'])
            if set(identity['subjects']['test']) != expected: raise ValueError('Test membership mismatch')
            all_test_ids.update(expected)
            local, normalized, error_matrices = [], [], []
            for subject in sorted(expected):
                item = catalog[view][subject]
                if file_digest(item['annotation']) != item['annotation_sha256']:
                    raise ValueError(f'Test annotation changed: {item["annotation"]}')
                annotations = annotation_points(item['annotation'],settings['annotation_stride'],settings['annotation_coordinates'])
                previous = None
                for frame,reference in annotations.items():
                    prediction = cache[view][subject][frame]
                    metrics, errors, residual = frame_metrics(reference,prediction)
                    row = dict(fold=fold,view=view,subject=subject,frame=frame,best_epoch=checkpoint['epoch'],**metrics)
                    local.append(row)
                    frames.append(row)
                    error_matrices.append(errors)
                    if metrics['valid_bbox']: normalized.extend(errors/metrics['bbox_sqrt_area_px'])
                    for index,error in enumerate(errors):
                        points.append(dict(fold=fold,view=view,subject=subject,frame=frame,
                                           keypoint=index,error_px=float(error)))
                    if previous is not None:
                        prior_frame,prior_residual = previous
                        gap = frame-prior_frame
                        speed = np.linalg.norm(residual-prior_residual,axis=1)/gap
                        intervals.append(dict(fold=fold,view=view,subject=subject,
                            previous_frame=prior_frame,frame=frame,frame_gap=gap,
                            mean_residual_change_px_per_frame=float(speed.mean())))
                    previous = frame,residual
            group = pd.DataFrame(local)
            result = summarize_group(group)
            recorded = json.loads((detector_dir/'results.json').read_text())['test']
            delta = abs(result['mkptsErr_px']-recorded['keypoint_error_pixels_224'])
            if len(group)!=recorded['frames'] or delta > .001:
                raise ValueError(f'Cache/test evaluation mismatch: fold {fold} {view}')
            point_errors = np.vstack(error_matrices)
            for index in range(48):
                # Per-point summaries are computed later from all exported observations.
                if not np.isfinite(point_errors[:,index]).all(): raise ValueError('Invalid point error')
            fold_intervals = [row['mean_residual_change_px_per_frame'] for row in intervals
                              if row['fold']==fold and row['view']==view]
            result.update(fold=fold,view=view,best_epoch=checkpoint['epoch'],
                mean_residual_change_px_per_frame=float(np.mean(fold_intervals)),
                stored_test_mean_error_px=recorded['keypoint_error_pixels_224'],stored_metric_delta_px=delta)
            folds.append(result)
            normalized = np.asarray(normalized)
            for threshold in thresholds:
                curves.append(dict(fold=fold,view=view,threshold=float(threshold),
                    pck_fraction=float((normalized<threshold).mean()) if len(normalized) else None))
            verified.append(dict(fold=fold,view=view,checkpoint_sha256=digest,
                checkpoint=str(weight),cache_sha256=file_digest(feature_dir/'predicted_keypoints.pkl'),
                test_frames=len(group),test_subjects=len(expected),stored_metric_delta_px=delta))
            print(f"Fold {fold} {view}: mKptsErr={result['mkptsErr_px']:.4f} px, "
                  f"frame SD={result['frame_error_sd_px']:.4f} px, "
                  f"bbox PCK@0.5={result['pck_bbox_050_fraction']*100:.4f}%",flush=True)
    frame_table, point_table, fold_table = pd.DataFrame(frames),pd.DataFrame(points),pd.DataFrame(folds)
    frame_table.to_csv(output/'frame_metrics.csv',index=False)
    point_table.to_csv(output/'keypoint_errors.csv',index=False)
    fold_table.to_csv(output/'fold_metrics.csv',index=False)
    interval_table = pd.DataFrame(intervals)
    interval_table.to_csv(output/'temporal_residual_metrics.csv',index=False)
    subject_rows = [dict(fold=int(fold),view=view,subject=subject,**summarize_group(group))
                    for (fold,view,subject),group in frame_table.groupby(['fold','view','subject'],sort=False)]
    pd.DataFrame(subject_rows).to_csv(output/'subject_metrics.csv',index=False)
    point_table.groupby(['fold','view','keypoint']).error_px.agg(['count','mean','std','median','max']).to_csv(
        output/'keypoint_summary.csv')
    summary, pooled = [], []
    columns = ['mkptsErr_px','mkptsErr_legacy_percent','frame_error_sd_px','legacy_PCKh_05_fraction',
               'pck_bbox_010_fraction','pck_bbox_020_fraction','pck_5px_fraction','pck_10px_fraction',
               'mean_residual_change_px_per_frame']
    for view in VIEWS:
        group = fold_table[fold_table.view==view]
        for metric in columns:
            summary.append(dict(view=view,metric=metric,folds=len(group),
                mean=float(group[metric].mean()),std_across_folds=float(group[metric].std(ddof=1)) if len(group)>1 else None))
        pooled.append(dict(view=view,**summarize_group(frame_table[frame_table.view==view])))
    summary = pd.DataFrame(summary)
    summary.to_csv(output/'five_fold_summary.csv',index=False)
    pd.DataFrame(pooled).to_csv(output/'pooled_frame_summary.csv',index=False)
    curve_table = pd.DataFrame(curves)
    curve_table.to_csv(output/'pck_curves.csv',index=False)
    render(frame_table,curve_table,output)
    write_json(output/'evaluation_manifest.json',dict(run=str(run),folds=args.folds,split='test_only',
        image_size=224,keypoints_per_frame=48,frame_appearances=len(frame_table),
        point_appearances=len(point_table),distinct_test_subjects=len(all_test_ids),
        metric_definitions=dict(mkptsErr_px='mean corresponding-keypoint Euclidean distance, equally weighted frames',
            mkptsErr_legacy_percent='100 * mkptsErr_px / 224; normalized coordinate error, not percentage incorrect',
            frame_error_sd_px='sample SD (ddof=1) of framewise mean errors within fold/view, across test subjects',
            legacy_PCKh_05_fraction='fraction of points with d < 0.5*sqrt(GT bounding-box width*height), matching local evaluator',
            standard_PCKh='not available: no head-segment reference is defined for these LV contours',
            temporal_residual_change='mean norm((pred_i-gt_i)-(pred_j-gt_j))/(frame_i-frame_j); px per processed frame, not px per second'),
        pck_threshold_comparison='strict <, matching repository evaluator; invalid GT bounding boxes excluded from PCK',
        invalid_bbox_frames=int((~frame_table.valid_bbox).sum()),
        aggregation='arithmetic fold means in five_fold_summary; pooled_frame_summary is separately frame-weighted',
        overlapping_test_subjects=True,inference='frozen checkpoint predictions cached during feature generation; no new training or device use',
        metric_source=str(Path(__file__).relative_to(ROOT)),
        script_sha256=file_digest(__file__),verified_detectors=verified))
    lines = ['Held-out detector test metrics (224 x 224 pixels, 48 keypoints/frame)',
        'mKptsErr: mean corresponding-point error; frame SD: sample SD of framewise mean errors.',
        'Local “PCKh@0.5” uses sqrt(GT LV bbox area); it is bbox-normalized PCK, not standard head-normalized PCKh.',
        '',fold_table[['fold','view','frames','mkptsErr_px','frame_error_sd_px','legacy_PCKh_05_fraction',
                      'pck_bbox_010_fraction','pck_bbox_020_fraction']].to_string(index=False,float_format=lambda n:f'{n:.6f}'),
        '', 'Arithmetic means and sample SD across folds:',summary.to_string(index=False,float_format=lambda n:f'{n:.6f}'),
        '',f'Annotated frame appearances: {len(frame_table)}; keypoint appearances: {len(point_table)}.',
        'Frame-level SD is descriptive variability of localization error, not an independent-frame confidence interval.',
        'Test membership overlaps across saved folds; no temporal independence or disjoint-five-fold claim is made.']
    (output/'report.txt').write_text('\n'.join(lines)+'\n')
    print(f'Results: {output}',flush=True)
    return output


if __name__=='__main__': main()
