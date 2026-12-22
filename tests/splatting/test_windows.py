from src.splatting.windows import partition


def test_owner_is_unique_and_central():
    blocks = partition(1367)
    assert len(blocks) == 16
    assert [i for b in blocks for i in b["owned"]] == list(range(1367))
    for block in blocks:
        assert block["stop"] - block["start"] == 110
        for i in block["owned"]:
            assert block["start"] <= i < block["stop"]
            distance = abs(i - block["start"] - 54.5)
            assert all(distance <= abs(i - b["start"] - 54.5) for b in blocks)


def test_short_path_keeps_edges():
    assert partition(3) == [{"start": 0, "stop": 3, "owned": [0, 1, 2]}]
