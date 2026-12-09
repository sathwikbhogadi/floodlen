"""Contract checks for torch-free re-scoring of saved prediction exports."""
import json

import numpy as np
import pytest

from floodlens.rescore import load_patch, score_directory


def write_export(directory, patches):
    """patches: list of (sample_key, event, probability, truth, valid, declared)."""
    rows = []
    for number, (key, event, probability, truth, valid, declared) in enumerate(patches):
        name = f'patch-{number:04d}.npz'
        np.savez_compressed(directory / name, flood_probability=np.asarray(probability, dtype=np.float32),
                            true_flood=np.asarray(truth, dtype=np.float32),
                            valid=np.asarray(valid, dtype=bool))
        row = {'sample_key': key, 'event': event, 'file': name}
        if declared:
            row.update({'tp': declared[0], 'fp': declared[1], 'fn': declared[2], 'iou': None})
        rows.append(row)
    (directory / 'index.json').write_text(json.dumps({
        'checkpoint': 'runs/example/best.pt', 'epoch': 4, 'split': 'val',
        'partial_export': True, 'limit': len(rows), 'patches': rows}), encoding='utf-8')


def test_perfect_prediction_scores_one(tmp_path):
    probability = np.linspace(0, 1, 16).reshape(4, 4)
    truth = probability > 0.5
    valid = np.ones((4, 4), dtype=bool)
    write_export(tmp_path, [('a', '1', probability, truth, valid, None)])
    report = score_directory(tmp_path, 0.5)
    assert report['aggregate']['iou'] == pytest.approx(1.0)
    assert report['aggregate']['f1'] == pytest.approx(1.0)
    assert report['partial_export'] is True


def test_confusion_counts_and_per_event_grouping(tmp_path):
    probability = np.array([[0.9, 0.9, 0.1, 0.1]], dtype=np.float32)
    truth = np.array([[1, 0, 1, 0]], dtype=np.float32)
    valid = np.ones((1, 4), dtype=bool)
    write_export(tmp_path, [('a', '497', probability, truth, valid, None),
                            ('b', '518', probability, truth, valid, None)])
    report = score_directory(tmp_path, 0.5)
    for event in ('497', '518'):
        assert report['events'][event]['tp'] == 1
        assert report['events'][event]['fp'] == 1
        assert report['events'][event]['fn'] == 1
        assert report['events'][event]['iou'] == pytest.approx(1 / 3)
    assert report['aggregate']['tp'] == 2 and report['aggregate']['valid_pixels'] == 8


def test_invalid_pixels_are_ignored(tmp_path):
    probability = np.array([[0.9, np.nan], [0.1, 0.9]], dtype=np.float32)
    truth = np.array([[1, 1], [1, 0]], dtype=np.float32)
    valid = np.array([[True, False], [True, True]], dtype=bool)
    write_export(tmp_path, [('a', '1', probability, truth, valid, None)])
    report = score_directory(tmp_path, 0.5)
    # The invalid pixel had truth 1 and would otherwise count as a miss.
    assert report['aggregate']['tp'] == 1
    assert report['aggregate']['fn'] == 1
    assert report['aggregate']['valid_pixels'] == 3


def test_threshold_changes_the_score(tmp_path):
    probability = np.full((2, 2), 0.4, dtype=np.float32)
    truth = np.ones((2, 2), dtype=np.float32)
    valid = np.ones((2, 2), dtype=bool)
    write_export(tmp_path, [('a', '1', probability, truth, valid, None)])
    assert score_directory(tmp_path, 0.5)['aggregate']['tp'] == 0
    assert score_directory(tmp_path, 0.3)['aggregate']['iou'] == pytest.approx(1.0)
    sweep = score_directory(tmp_path, 0.5, [0.3, 0.6])['sweep']
    assert [row['threshold'] for row in sweep] == [0.3, 0.6]
    assert sweep[0]['iou'] == pytest.approx(1.0)
    # Above every probability the model predicts nothing, so IoU is 0 rather than undefined.
    assert sweep[1]['iou'] == pytest.approx(0.0)


def test_empty_union_reports_undefined_rather_than_perfect(tmp_path):
    probability = np.zeros((2, 2), dtype=np.float32)
    truth = np.zeros((2, 2), dtype=np.float32)
    valid = np.ones((2, 2), dtype=bool)
    write_export(tmp_path, [('a', '1', probability, truth, valid, None)])
    report = score_directory(tmp_path)
    assert report['aggregate']['iou'] is None
    assert report['aggregate']['f1'] is None


def test_export_without_probabilities_is_rejected_with_guidance(tmp_path):
    np.savez_compressed(tmp_path / 'patch-0000.npz', valid=np.ones((2, 2), dtype=bool))
    (tmp_path / 'index.json').write_text(json.dumps({'patches': [{'sample_key': 'a', 'event': '1',
                                                                 'file': 'patch-0000.npz'}]}))
    with pytest.raises(ValueError, match='floodlens.predict'):
        score_directory(tmp_path)


def test_declared_counts_are_compared(tmp_path):
    probability = np.array([[0.9, 0.1]], dtype=np.float32)
    truth = np.array([[1, 0]], dtype=np.float32)
    valid = np.ones((1, 2), dtype=bool)
    write_export(tmp_path, [('a', '1', probability, truth, valid, (1, 0, 0))])
    assert score_directory(tmp_path, 0.5)['index_check'] == {'compared': 1, 'mismatched': 0}
    write_export(tmp_path, [('a', '1', probability, truth, valid, (0, 0, 1))])
    assert score_directory(tmp_path, 0.5)['index_check'] == {'compared': 1, 'mismatched': 1}


def test_loader_rejects_impossible_probabilities(tmp_path):
    path = tmp_path / 'patch.npz'
    np.savez_compressed(path, flood_probability=np.array([[1.5]], dtype=np.float32),
                        true_flood=np.array([[1]], dtype=np.float32), valid=np.ones((1, 1), dtype=bool))
    with pytest.raises(ValueError, match=r'outside \[0, 1\]'):
        load_patch(path)
