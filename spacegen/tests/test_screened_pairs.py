import json

import pytest

from spacegen.sfm.screened_pairs import chain_pairs
from spacegen.sfm.sequence_mapping import load_retrieval_pairs


def make_input(path, kind="chains", independent=True, support=35):
    chain = dict(
        pair_ids=[0, 1, 2],
        fit_ids=[0, 2],
        blocks=["first", "second"],
        positions=[[0, 10], [5, 5], [10, 0]],
        center_fraction_angle_deg=[[0.05, 1]] * 3,
    )
    attempt = dict(
        blocks=chain["blocks"],
        independent=independent,
        bilateral=True,
        a_in_b=dict(match_rows=list(range(20))),
        b_in_a=dict(match_rows=list(range(10, support))),
    )
    pairs, rows = [], []
    for i, (x, y) in enumerate(chain["positions"]):
        identity = dict(a=0, b=1, image_a=f"{x}.jpg", image_b=f"{y}.jpg")
        pairs.append(
            dict(
                **identity,
                sample_index_a=x,
                sample_index_b=y,
                accepted=True,
                matches=[[j, j + 1] for j in range(40)],
            )
        )
        rows.append(dict(**identity, index=i, attempts=[attempt], matches=40))

    (path / "summary.json").write_text(json.dumps({"1-2": {kind: [chain]}}))
    (path / "pairs.json").write_text(json.dumps(pairs))
    (path / "landmarks.json").write_text(json.dumps({"pairs": rows}))


def test_short_windows_are_opt_in_and_exclude_unsupported_matches(tmp_path):
    make_input(tmp_path, kind="short_windows")
    assert not list(chain_pairs(tmp_path))
    records = list(chain_pairs(tmp_path, include_short=True))
    assert len(records) == 3
    assert records[0]["matches"] == [[j, j + 1] for j in range(35)]
    assert records[0]["provenance"]["both"] == 10
    output = tmp_path / "screened.json"
    output.write_text(json.dumps(records))
    assert load_retrieval_pairs(output) == records


def test_independence_required(tmp_path):
    make_input(tmp_path, independent=False)
    with pytest.raises(ValueError, match="independent"):
        list(chain_pairs(tmp_path))


def test_strict_support_floor(tmp_path):
    make_input(tmp_path, support=30)
    assert not list(chain_pairs(tmp_path))
    make_input(tmp_path, support=31)
    assert len(list(chain_pairs(tmp_path))) == 3
