"""Source, scope and append checks for the Faro comparison table."""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import update_depth_evaluation as table

ALL_SOURCES = (
    'mvsa_da3_fusion/scores.json',
    'apple_depth_pro2/scores.json',
    'apple_depth_pro2_video/scores.json',
    'mvsa_fusion_corrected/supplied/scores.json',
    'mvsa_fusion_corrected/exhaustive/scores.json',
    'REPORT.md',
)


def require_sources(*sources, tables=()):
    paths = [table.COFFEE / source for source in sources]
    paths += [table.ROOT / name for name in tables]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip('real evaluation files required: ' + ', '.join(missing))


@pytest.mark.real_artifacts
class EvaluationTableTests(unittest.TestCase):
    def test_values_and_wide_mapping(self):
        require_sources('apple_depth_pro2_video/scores.json', tables=('DEPTH_EVALUATION_LONG.csv',))
        rows = table.read_csv(table.ROOT / 'DEPTH_EVALUATION_LONG.csv', table.FIELDS)
        fields, wide = table.wide_table(rows)
        self.assertIn('Apple Depth Pro 2 — metric monocular depth | temporal video, train-reference calibrated', fields)
        by_key = {tuple(r[k] for k in table.KEY): r for r in wide}
        for row in rows:
            wide_row = by_key[tuple(row[k] for k in table.KEY)]
            label = table.method_label(row)
            self.assertEqual(wide_row[label], row['value'])
            self.assertEqual(json.loads(wide_row['evidence_by_method'])[label], row['evidence'])

        video = table.load(table.COFFEE / 'apple_depth_pro2_video/scores.json')
        self.assertEqual(len(video['frames']), 27)
        self.assertEqual(len(video['calibration']['train_frame_ids']), 269)
        self.assertFalse(set(video['frames']) & set(video['calibration']['train_frame_ids']))
        selected = next(r for r in rows if r['experiment'] == 'apple_depth_pro2_video'
                        and r['method'] == 'apple_video_train_calibrated'
                        and r['metric'] == 'mean_frame_mean_pixel_absrel')
        expected = statistics.mean(f['arms'][selected['method']]['mean_abs_rel'] for f in video['frames'].values())
        self.assertAlmostEqual(float(selected['value']), expected)
        self.assertAlmostEqual(expected, 0.10699025086229895)

    def test_scope_and_preservation(self):
        require_sources(*ALL_SOURCES)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'table.csv'
            script = Path(table.__file__)
            command = [sys.executable, str(script), '--output', str(output)]
            subprocess.run(command, check=True, capture_output=True)
            initial = output.read_bytes()
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(initial, output.read_bytes())
            source = table.read_csv(output.with_name('table_LONG.csv'), table.FIELDS)[0]
            addition = Path(directory) / 'addition.csv'
            table.write_csv(addition, table.FIELDS, [source])
            result = subprocess.run(command + ['--add', str(addition)], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            source['method'] = 'new_referenced_method'
            source['experiment'] = 'new_reference_run'
            source['dataset'] = 'other_scene'
            table.write_csv(addition, table.FIELDS, [source])
            result = subprocess.run(command + ['--add', str(addition)], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            source['dataset'] = table.DATASET
            source['metric'] = 'sfm_proxy_error'
            table.write_csv(addition, table.FIELDS, [source])
            result = subprocess.run(command + ['--add', str(addition)], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(initial, output.read_bytes())

    def test_latest_scope_and_all_paired_values(self):
        require_sources(*ALL_SOURCES, tables=('DEPTH_EVALUATION.csv', 'DEPTH_EVALUATION_LONG.csv'))
        rows = list(table.indexed_rows())
        table.validate(rows)
        published = table.read_csv(table.ROOT / 'DEPTH_EVALUATION_LONG.csv', table.FIELDS)
        table.validate(published)
        published_by_key = {tuple(r[k] for k in table.KEY) + (r['method'],): r for r in published}
        for row in rows:
            self.assertTrue(table.same_row(published_by_key[tuple(row[k] for k in table.KEY) + (row['method'],)], row))
        fields, expected_wide = table.wide_table(published)
        self.assertEqual(table.read_csv(table.ROOT / 'DEPTH_EVALUATION.csv', fields), expected_wide)
        self.assertFalse(any('unaligned' in field.lower() or 'superseded' in field.lower() for field in fields))
        self.assertFalse(any(r['experiment'] in table.SUPERSEDED for r in rows))
        for row in rows:
            if row['experiment'] == 'reviewed_v2_matched_report':
                self.assertIn(row['method'], table.LEGACY_BASELINES)
            if row['experiment'] == 'corrected_mvsa_fusion_reference_grid':
                self.assertIn(row['method'], table.OWN_MVS_FUSIONS)

    def test_paired_values(self):
        require_sources('mvsa_da3_fusion/scores.json', tables=('DEPTH_EVALUATION_LONG.csv',))
        rows = table.read_csv(table.ROOT / 'DEPTH_EVALUATION_LONG.csv', table.FIELDS)
        data = table.load(table.COFFEE / 'mvsa_da3_fusion/scores.json')
        paired = [r for r in rows if '__comparator_' in r['mask']]
        self.assertEqual(len(data['paired']), 15)
        self.assertEqual(len(paired), 60)
        for pair, values in data['paired'].items():
            method, comparator = pair.split(' vs ')
            selected = {r['metric']: r for r in paired if r['method'] == method
                        and r['mask'] == 'six_arm_common_all__comparator_' + comparator}
            differences = [frame['arms'][method]['regions']['all']['mean_abs_rel']
                           - frame['arms'][comparator]['regions']['all']['mean_abs_rel']
                           for frame in data['frames'].values()]
            self.assertEqual(sum(d < 0 for d in differences), values['wins'])
            self.assertEqual(sum(d > 0 for d in differences), values['losses'])
            self.assertEqual(sum(d == 0 for d in differences), values['ties'])
            self.assertAlmostEqual(statistics.median(differences), values['median_difference'])
            self.assertEqual(int(selected['paired_absrel_wins_lower_is_better']['value']), values['wins'])
            self.assertEqual(int(selected['paired_absrel_losses_lower_is_better']['value']), values['losses'])
            self.assertEqual(int(selected['paired_absrel_ties']['value']), values['ties'])
            self.assertEqual(float(selected['paired_median_frame_mean_absrel_method_minus_comparator']['value']),
                             values['median_difference'])

    def test_relocated_table_preserves_existing_rows(self):
        require_sources(*ALL_SOURCES, tables=('DEPTH_EVALUATION.csv', 'DEPTH_EVALUATION_LONG.csv'))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'table.csv'
            long_path = output.with_name('table_LONG.csv')
            original_root = str(table.ROOT / 'outputs/evaluation/coffee_room_long')
            old_root = '/relocated-old-checkout/outputs/evaluation/coffee_room_long'
            for source, target in ((table.ROOT / 'DEPTH_EVALUATION.csv', output),
                                   (table.ROOT / 'DEPTH_EVALUATION_LONG.csv', long_path)):
                target.write_bytes(source.read_bytes().replace(original_root.encode(), old_root.encode()))
            before = (output.read_bytes(), long_path.read_bytes())
            env = {**os.environ, 'EVAL_OUTPUT_ROOT': str(table.COFFEE)}
            subprocess.run([sys.executable, table.__file__, '--output', str(output)], env=env,
                           check=True, capture_output=True)
            self.assertEqual(before, (output.read_bytes(), long_path.read_bytes()))


def test_evidence_remapping_is_explicit_and_confined(tmp_path, monkeypatch):
    root = tmp_path / 'new-root'
    root.mkdir()
    evidence = root / 'scores.json'
    evidence.write_text('{}')
    monkeypatch.setattr(table, 'COFFEE', root)
    old = '/old/checkout/outputs/evaluation/coffee_room_long/scores.json'
    row = table.record('test', 'exhaustive', 'all', 'method', 'rmse', 'metres', 1, old)

    monkeypatch.delenv('EVAL_OUTPUT_ROOT', raising=False)
    with pytest.raises(ValueError, match='outside'):
        table.validate([row])
    monkeypatch.setenv('EVAL_OUTPUT_ROOT', str(root))
    table.validate([row])
    assert table.same_row(row, {**row, 'evidence': str(evidence)})
    assert not table.same_row(row, {**row, 'value': '2'})
    for invalid in ('/outside/scores.json', old + '/../other',
                    '/old/checkout/outputs/evaluation/coffee_room_long/missing.json'):
        with pytest.raises(ValueError):
            table.validate([{**row, 'evidence': invalid}])
    outside = tmp_path / 'outside.json'
    outside.write_text('{}')
    (root / 'link.json').symlink_to(outside)
    with pytest.raises(ValueError):
        table.validate([{**row, 'evidence': str(root / 'link.json')}])


if __name__ == '__main__':
    unittest.main()
