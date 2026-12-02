from sorting import sort_desc


def test_sort_desc():
    assert sort_desc([3, 1, 2]) == [3, 2, 1]
