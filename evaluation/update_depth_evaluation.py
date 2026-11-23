"""Maintain Faro-reference coffee-room depth results in long and wide CSVs."""

import argparse
import csv
import json
import math
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COFFEE = Path(os.environ.get('EVAL_OUTPUT_ROOT', ROOT / 'outputs/evaluation/coffee_room_long')).expanduser().absolute()
EVIDENCE_SUFFIX = ('outputs', 'evaluation', 'coffee_room_long')
DATASET = 'MuSHRoom_coffee_room_iphone_long_capture'
KEY = ('dataset', 'experiment', 'track', 'split', 'mask', 'metric', 'unit')
FIELDS = list(KEY) + ['method', 'value', 'evidence', 'notes']
REFERENCE = 'Faro rendered mesh reference; test depth held out.'
OWN_MVS_FUSIONS = {'mono_first', 'stereo_first', 'mono_first_metric', 'stereo_first_metric'}
LEGACY_BASELINES = {'relative_mono', 'metric_mono', 'own_mvs'}
SUPERSEDED = {'da3_context_pose_alignment_reference_grid', 'r1_hybrid_render_reference_grid'}


def load(path):
    return json.loads(path.read_text())


def record(experiment, track, mask, method, metric, unit, value, source, notes=''):
    return {'dataset': DATASET, 'experiment': experiment, 'track': track, 'split': 'test_depth_heldout',
            'mask': mask, 'metric': metric, 'unit': unit, 'method': method,
            'value': 'unavailable' if value is None else str(value), 'evidence': str(source),
            'notes': REFERENCE + (' ' + notes if notes else '')}


def depth_values(frame_metrics):
    """Image-weighted aggregates, preserving per-frame pixel quantile meaning."""
    mapping = {
        'mean_abs_rel': ('mean_pixel_absrel', 'fraction'),
        'median_abs_rel': ('median_pixel_absrel', 'fraction'),
        'rmse_m': ('rmse', 'metres'),
        'delta_1_25': ('delta_lt_1_25', 'fraction'),
        'delta_1_25_squared': ('delta_lt_1_25_squared', 'fraction'),
        'delta_1_25_cubed': ('delta_lt_1_25_cubed', 'fraction'),
    }
    for key, (name, unit) in mapping.items():
        values = [f[key] for f in frame_metrics if f and f.get(key) is not None]
        if values:
            yield 'mean_frame_' + name, unit, statistics.mean(values)
            yield 'median_frame_' + name, unit, statistics.median(values)
    for key, unit in [('abs_error_m_quantiles', 'metres'), ('abs_rel_quantiles', 'fraction')]:
        for quantile in ('p50', 'p90', 'p95'):
            values = [f[key][quantile] for f in frame_metrics if f and f.get(key, {}).get(quantile) is not None]
            if values:
                yield 'median_frame_' + key + '_' + quantile, unit, statistics.median(values)


def from_frames(path, experiment, track, masks, notes):
    data = load(path)
    frames = data['frames']
    methods = list(next(iter(frames.values()))['arms'])
    for method in methods:
        if (experiment == 'corrected_mvsa_fusion_reference_grid'
                and method not in OWN_MVS_FUSIONS):
            continue
        for mask, getter in masks:
            metrics = [getter(f['arms'][method]) for f in frames.values()]
            supported = [v for v in metrics if v and v.get('count', 0) > 0]
            for metric, unit, value in depth_values(supported):
                yield record(experiment, track, mask, method, metric, unit, value, path, notes)
            yield record(experiment, track, mask, method, 'contributing_frames', 'count', len(supported), path, notes)
            yield record(experiment, track, mask, method, 'pooled_valid_reference_pixels', 'count',
                         sum(v['count'] for v in supported), path, notes)
        coverage = [f['arms'][method].get('coverage') for f in frames.values()]
        coverage = [v for v in coverage if v is not None]
        if coverage:
            for name, function in [('mean', statistics.mean), ('median', statistics.median)]:
                yield record(experiment, track, 'own_reference_coverage', method,
                             name + '_frame_coverage', 'fraction', function(coverage), path, notes)


def indexed_rows():
    path = COFFEE / 'mvsa_da3_fusion/scores.json'
    masks = [(f'six_arm_common_{m}', lambda a, m=m: a['regions'][m])
             for m in ('all', 'textureless', 'depth_boundary')]
    yield from from_frames(path, 'six_arm_corrected_fusion_grid', 'exhaustive', masks,
                           'Raw DA3 is pose-aligned; frozen 269-frame train-Faro/own-MVS scale.')
    data = load(path)
    for method in data['summary']:
        for source_key, metric in [('normal_median_deg', 'median_frame_median_normal_angle'),
                                   ('normal_mean_deg', 'median_frame_mean_normal_angle')]:
            values = [f['arms'][method][source_key] for f in data['frames'].values()]
            yield record('six_arm_corrected_fusion_grid', 'exhaustive', 'six_arm_common_normal_stencil',
                         method, metric, 'degrees', statistics.median(values), path,
                         'Shared normal stencil, not the full depth mask.')
        yield record('six_arm_corrected_fusion_grid', 'exhaustive', 'six_arm_common_normal_stencil',
                     method, 'pooled_valid_normal_pixels', 'count',
                     sum(f['normal_common_pixels'] for f in data['frames'].values()), path)

    for pair, comparison in data['paired'].items():
        method, comparator = pair.split(' vs ')
        for key, metric, unit in [('wins', 'paired_absrel_wins_lower_is_better', 'count'),
                                  ('losses', 'paired_absrel_losses_lower_is_better', 'count'),
                                  ('ties', 'paired_absrel_ties', 'count'),
                                  ('median_difference', 'paired_median_frame_mean_absrel_method_minus_comparator', 'fraction')]:
            yield record('six_arm_corrected_fusion_grid', 'exhaustive',
                         'six_arm_common_all__comparator_' + comparator, method, metric, unit,
                         comparison[key], path,
                         f'27 paired frames; {method} minus {comparator}; negative favors the method.')

    for name in ('apple_depth_pro2', 'apple_depth_pro2_video'):
        path = COFFEE / name / 'scores.json'
        yield from from_frames(path, name, 'exhaustive', [('saved_matched_common_grid', lambda a: a)],
                               'Apple absolute metres or separately train-calibrated; DA3/MVSA use frozen train-Faro scale; distinct camera priors.')

    for track in ('supplied', 'exhaustive'):
        path = COFFEE / f'mvsa_fusion_corrected/{track}/scores.json'
        region_names = ('all', 'textureless_gradient_lt_20', 'rgb_edge_gradient_ge_100', 'rgb_interior_gradient_lt_100',
                        'near_lt_2m', 'far_ge_2m')
        masks = [('nine_arm_common_' + name, lambda a, name=name: a.get(name)) for name in region_names]
        yield from from_frames(path, 'corrected_mvsa_fusion_reference_grid', track, masks,
                               'Unprefixed mono_first and stereo_first use own-MVS, not MVSA.')
        frames = load(path)['frames']
        for method in next(iter(frames.values()))['arms']:
            if method not in OWN_MVS_FUSIONS:
                continue
            normals = [f['arms'][method]['normal'] for f in frames.values()]
            for source_key, metric in [('mean_deg', 'median_frame_mean_normal_angle'),
                                       ('median_deg', 'median_frame_median_normal_angle'),
                                       ('p90_deg', 'median_frame_p90_normal_angle')]:
                values = [n[source_key] for n in normals if n and n.get(source_key) is not None]
                yield record('corrected_mvsa_fusion_reference_grid', track, 'native_normal_valid_stencil',
                             method, metric, 'degrees', statistics.median(values) if values else None, path,
                             'Native normal grids and valid stencils differ across methods.')
            yield record('corrected_mvsa_fusion_reference_grid', track, 'native_normal_valid_stencil',
                         method, 'pooled_valid_normal_pixels', 'count', sum(n['count'] for n in normals if n), path)

    path = COFFEE / 'REPORT.md'
    text = path.read_text()
    for track, count, section in [('supplied', 34, text.split('## Supplied track')[1].split('## Exhaustive track')[0]),
                                  ('exhaustive', 27, text.split('## Exhaustive track')[1].split('## Provenance')[0])]:
        table = section.split('| Arm | full-valid AbsRel |')[1].split('### Reference/region sensitivity')[0]
        for line in table.splitlines():
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if len(cells) != 7 or not cells[0].replace('_', '').isalnum():
                continue
            method = cells[0]
            if method not in LEGACY_BASELINES:
                continue
            for mask, values in [('full_valid', [(cells[1], 'median_frame_mean_pixel_absrel', 'fraction'),
                                                  (cells[2], 'median_frame_rmse', 'metres'),
                                                  (cells[3], 'median_frame_delta_lt_1_25', 'fraction')]),
                                 ('common_all', [(cells[5], 'median_frame_mean_pixel_absrel', 'fraction')]),
                                 ('dense_common_own_mvs_gap', [(cells[6], 'median_frame_mean_pixel_absrel', 'fraction')])]:
                for value, metric, unit in values:
                    yield record('reviewed_v2_matched_report', track, mask, method, metric, unit,
                                 None if value == '—' else value, path,
                                 'Rounded report table; own-MVS fusion, not MVSA; full-valid masks differ.')
                yield record('reviewed_v2_matched_report', track, mask, method, 'matched_frames', 'count',
                             count, path, 'Matched frame set; not necessarily nonempty in every stratum.')
            yield record('reviewed_v2_matched_report', track, 'own_reference_coverage', method,
                         'median_frame_coverage', 'fraction', cells[4], path, 'Rounded report value.')


def in_scope(row):
    experiment, method = row['experiment'], row['method']
    if (experiment in SUPERSEDED or method in {'da3_aligned', 'r1_splat', 'r1_trained_splat_rendered_depth'}
            or (method == 'da3_raw' and experiment != 'six_arm_corrected_fusion_grid')):
        return False
    if experiment == 'corrected_mvsa_fusion_reference_grid':
        return method in OWN_MVS_FUSIONS
    if experiment == 'reviewed_v2_matched_report':
        return method in LEGACY_BASELINES
    return True


def evidence_path(value):
    """Resolve legacy checkout paths against an explicitly relocated output root."""
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError(f'evidence must be an absolute coffee-room path: {path}')
    if not path.is_relative_to(COFFEE):
        parts = path.parts
        matches = [i for i in range(len(parts)) if parts[i:i + len(EVIDENCE_SUFFIX)] == EVIDENCE_SUFFIX]
        if not os.environ.get('EVAL_OUTPUT_ROOT') or len(matches) != 1:
            raise ValueError(f'evidence is outside the coffee-room root: {path}')
        path = COFFEE.joinpath(*parts[matches[0] + len(EVIDENCE_SUFFIX):])
    resolved = path.resolve()
    if not resolved.is_relative_to(COFFEE.resolve()) or not resolved.is_file():
        raise ValueError(f'evidence must be an existing coffee-room file: {path}')
    return resolved


def same_row(left, right):
    """Compare evidence locations after remapping, without rewriting stored rows."""
    return (all(left.get(key) == right.get(key) for key in FIELDS if key != 'evidence')
            and evidence_path(left['evidence']) == evidence_path(right['evidence']))


def validate(rows, allow_legacy=False):
    seen = set()
    for r in rows:
        key = tuple(r.get(k, '') for k in KEY) + (r.get('method', ''),)
        if any(not v or v == 'unavailable' for v in key) or key in seen:
            raise ValueError(f'missing or duplicate key: {key}')
        seen.add(key)
        if r['dataset'] != DATASET or r['split'] != 'test_depth_heldout':
            raise ValueError('only coffee-room Faro test-depth-held-out rows allowed')
        if not allow_legacy and not in_scope(r):
            raise ValueError(f'superseded or duplicated protocol: {key}')
        if any(term in r['metric'].lower() for term in ('sfm', 'cross_view', 'scatter')):
            raise ValueError('SfM proxy and non-reference metrics are out of scope')
        evidence_path(r['evidence'])
        if REFERENCE not in r['notes']:
            raise ValueError('Faro-reference provenance required')
        if r['value'] != 'unavailable' and not math.isfinite(float(r['value'])):
            raise ValueError(f'invalid value: {r["value"]}')


def method_label(row):
    """Readable column labels; preserve the exact source key in the long CSV."""
    method = row['method']
    labels = {
        'apple_raw': 'Apple Depth Pro 2 — metric monocular depth | independent still',
        'apple_bilateral': 'Apple Depth Pro 2 — metric monocular depth | still + bilateral',
        'apple_still_absolute': 'Apple Depth Pro 2 — metric monocular depth | independent still (video comparison)',
        'apple_video_absolute': 'Apple Depth Pro 2 — metric monocular depth | temporal video, uncalibrated',
        'apple_video_train_calibrated': 'Apple Depth Pro 2 — metric monocular depth | temporal video, train-reference calibrated',
        'relative_mono': 'Depth Anything V2 Small | SfM-fitted relative monocular depth',
        'metric_mono': 'Depth Anything V2 Metric Indoor Base | absolute metric monocular depth',
        'mono_first': 'Our MVS + DA2 relative mono | mono-first fusion',
        'stereo_first': 'Our MVS + DA2 relative mono | stereo-first fusion',
        'mono_first_metric': 'Our MVS + DA2 mono | mono-first, metric-near assisted',
        'stereo_first_metric': 'Our MVS + DA2 mono | stereo-first, metric-near assisted',
        'own_mvs': 'Our MVS | raw stereo',
        'mvsa_raw': 'Niantic MVSAnywhere | pre-fusion raw (six-arm)',
        'mvsa_mono_first': 'Niantic MVSAnywhere + DA2 relative mono | mono-first fusion',
        'mvsa_stereo_first': 'Niantic MVSAnywhere + DA2 relative mono | stereo-first fusion',
        'mvsa_mono_first_metric': 'Niantic MVSAnywhere + DA2 mono | mono-first, metric-near assisted',
        'mvsa_stereo_first_metric': 'Niantic MVSAnywhere + DA2 mono | stereo-first, metric-near assisted',
        'da3_mono_first': 'DA3 pose-aligned + DA2 relative mono | mono-first fusion',
        'da3_stereo_first': 'DA3 pose-aligned + DA2 relative mono | stereo-first fusion',
        'da3_aligned': 'DA3 | official pose-aligned, 24-frame train calibration',
        'da3_pose_aligned': 'DA3 | pose-aligned, shared train scale (still comparison)',
        'da3_pose_aligned_shared_scale': 'DA3 | pose-aligned, shared train scale (video comparison)',
        'mvsanywhere': 'Niantic MVSAnywhere | pre-fusion (still comparison)',
        'mvsanywhere_shared_scale': 'Niantic MVSAnywhere | pre-fusion (video comparison)',
        'raw_mvsanywhere': 'Niantic MVSAnywhere | pre-fusion (legacy comparison)',
        'legacy_wp2': 'Legacy WP2 surrogate | own-MVS and mono',
        'legacy_wp2_metric': 'Legacy WP2 surrogate | metric-near assisted',
        'r1_trained_splat_rendered_depth': 'R1 hybrid | trained splat rendered depth, not depth prior',
    }
    if method == 'da3_raw':
        if row['experiment'] == 'six_arm_corrected_fusion_grid':
            return 'DA3 | pose-aligned raw prior (six-arm)'
        return 'DA3 | unaligned raw contexts, superseded comparison'
    return labels.get(method, method)


def wide_table(rows, readable=True):
    label = method_label if readable else lambda row: row['method']
    methods = sorted({label(r) for r in rows})
    fields = list(KEY) + methods + ['evidence_by_method', 'notes_by_method']
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in KEY)
        group = groups.setdefault(key, {'values': {}, 'sources': {}, 'notes': {}})
        name = label(r)
        if name in group['values']:
            raise ValueError(f'duplicate method label in protocol: {key}, {name}')
        group['values'][name] = r['value']
        group['sources'][name] = r['evidence']
        group['notes'][name] = r['notes']
    result = []
    for key, group in sorted(groups.items()):
        row = dict(zip(KEY, key, strict=True))
        row.update({m: group['values'].get(m, 'unavailable') for m in methods})
        row['evidence_by_method'] = json.dumps(group['sources'], sort_keys=True, separators=(',', ':'))
        row['notes_by_method'] = json.dumps(group['notes'], sort_keys=True, separators=(',', ':'))
        result.append(row)
    return fields, result


def read_csv(path, fields):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f'invalid header: {path}')
        return list(reader)


def normalize_notes(rows):
    for row in rows:
        if 'notes' in row:
            row['notes'] = row['notes'].rstrip()
    return rows


def write_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'DEPTH_EVALUATION.csv')
    parser.add_argument('--add', type=Path, help='long-format CSV with new keys and Faro evidence')
    args = parser.parse_args()
    long_path = args.output.with_name(args.output.stem + '_LONG.csv')
    existing = normalize_notes(read_csv(long_path, FIELDS)) if long_path.exists() else []
    validate(existing, allow_legacy=True)
    if args.output.exists():
        if not long_path.exists():
            raise ValueError('wide table exists without long source; refusing to overwrite')
        fields, expected = wide_table(existing)
        try:
            actual = read_csv(args.output, fields)
            for row in actual:
                notes = json.loads(row['notes_by_method'])
                row['notes_by_method'] = json.dumps(
                    {method: note.rstrip() for method, note in notes.items()},
                    sort_keys=True, separators=(',', ':'))
            unchanged = actual == expected
        except ValueError:
            # One-time migration from the previous source-key column headings.
            old_fields, old_expected = wide_table(existing, readable=False)
            actual = read_csv(args.output, old_fields)
            for row in actual:
                notes = json.loads(row['notes_by_method'])
                row['notes_by_method'] = json.dumps(
                    {method: note.rstrip() for method, note in notes.items()},
                    sort_keys=True, separators=(',', ':'))
            unchanged = actual == old_expected
        if not unchanged:
            raise ValueError('wide table was edited independently; refusing to overwrite')
    # Drop only the specifically identified superseded or duplicated older rows.
    old_count = len(existing)
    existing = [r for r in existing if in_scope(r)]
    indexed = list(indexed_rows())
    validate(indexed)
    new_by_key = {tuple(r[k] for k in KEY) + (r['method'],): r for r in indexed}
    for r in existing:
        current = new_by_key.get(tuple(r[k] for k in KEY) + (r['method'],))
        if current and not same_row(r, current):
            raise ValueError('indexed source changed; review required')
    if args.add:
        additions = read_csv(args.add, FIELDS)
        validate(additions)
        prior = {tuple(r[k] for k in KEY) + (r['method'],) for r in existing + indexed}
        if any(tuple(r[k] for k in KEY) + (r['method'],) in prior for r in additions):
            raise ValueError('duplicate addition; refusing to overwrite')
        indexed += additions
    old_keys = {tuple(r[k] for k in KEY) + (r['method'],) for r in existing}
    merged = existing + [r for r in indexed if tuple(r[k] for k in KEY) + (r['method'],) not in old_keys]
    validate(merged)
    merged.sort(key=lambda r: tuple(r[k] for k in KEY) + (r['method'],))
    fields, wide = wide_table(merged)
    write_csv(long_path, FIELDS, merged)
    write_csv(args.output, fields, wide)
    print(f'{len(merged)} long rows; {len(wide)} wide rows; '
          f'{len(merged) - len(existing)} added; {old_count - len(existing)} superseded rows removed')


if __name__ == '__main__':
    main()
