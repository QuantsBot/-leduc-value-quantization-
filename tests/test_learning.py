import numpy as np
import torch
from leducq.network import ValueNetwork, Predictor
from leducq.quantization import quantize, quantize_weight, allocations, storage, load_packed
from leducq.dataset import split_groups, Teachers
from leducq.cfr import Tree


def test_predictor_matches_torch_and_quantization_preserves_reference(tmp_path):
    torch.manual_seed(42)
    model = ValueNetwork().eval()
    x = np.random.default_rng(42).random((7, 25)).astype(np.float32)
    with torch.no_grad():
        assert np.allclose(Predictor(model)(x), model(torch.from_numpy(x)).numpy(), atol=1e-6)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    assert len(allocations()) == 64
    for bits in ((32, 32, 32), (16, 8, 4), (4, 4, 4)):
        q = quantize(model, bits)
        for key, value in model.state_dict().items():
            assert torch.equal(value, original[key])
        for i in (0, 2, 4):
            assert torch.equal(q[i].bias, model[i].bias)
        report = storage(model, bits, tmp_path / "packed.npz")
        restored = load_packed(tmp_path / "packed.npz")
        for key, value in q.state_dict().items():
            assert torch.allclose(value, restored.state_dict()[key], atol=1e-7)
        assert report["npz_file_bytes"] > report["packed_payload_bytes"]
    assert storage(model, (4, 4, 4))["packed_payload_bytes"] < storage(model, (32, 32, 32))["packed_payload_bytes"]
    z, _, _ = quantize_weight(torch.zeros(3), 4)
    assert torch.equal(z, torch.zeros(3))
    assert all(torch.equal(model.state_dict()[k], quantize(model, (32, 32, 32)).state_dict()[k]) for k in original)


def test_group_split_disjoint():
    groups = np.array([f"group-{i//3}" for i in range(300)])
    split = split_groups(groups)
    assert all(len(set(split[groups == g])) == 1 for g in set(groups))
    assert np.bincount(split).tolist() == [240, 30, 30]


def test_linear_fixed_teacher_matches_direct_terminal_evaluation():
    t = Tree("leduc"); teachers = Teachers(t, t.uniform())
    ranges = np.random.default_rng(42).random((2, 3))
    for i in (0, len(teachers.states)-1):
        assert np.allclose(teachers.value(i, ranges), teachers.continuations[i].value(ranges), atol=1e-12)
