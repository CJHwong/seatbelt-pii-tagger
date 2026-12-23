import pytest

torch = pytest.importorskip("torch")

from average import average


def test_float_tensors_get_the_weighted_mean():
    mean = average([{"a": torch.tensor([0.0, 4.0])}, {"a": torch.tensor([4.0, 0.0])}], [3, 1])
    assert mean["a"].tolist() == [1.0, 3.0]


def test_integer_tensors_come_from_the_first_run():
    assert average([{"ids": torch.tensor([1])}, {"ids": torch.tensor([9])}], [1, 1])["ids"].tolist() == [1]


def test_the_type_of_a_tensor_stays():
    states = [{"a": torch.ones(2, dtype=torch.float16)}] * 2
    assert average(states, [1, 1])["a"].dtype == torch.float16


def test_different_networks_are_refused():
    with pytest.raises(ValueError, match="same tensors"):
        average([{"a": torch.ones(1)}, {"b": torch.ones(1)}], [1, 1])
