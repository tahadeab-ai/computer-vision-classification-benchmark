import ast
import io
import sys
import tarfile
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "src" / "cv_benchmark" / "data" / "dataset.py"
CHECKPOINTER_PATH = REPO_ROOT / "src" / "cv_benchmark" / "training" / "checkpointer.py"


def _load_dataset_module_with_mocks():
    """Import dataset.py with mocked heavy ML dependencies."""
    fake_torch = types.ModuleType("torch")
    fake_torch.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
    fake_torchvision = types.ModuleType("torchvision")
    fake_tv_datasets = types.ModuleType("torchvision.datasets")
    fake_tv_datasets.CIFAR100 = MagicMock()
    fake_torchvision.datasets = fake_tv_datasets
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = MagicMock()
    fake_numpy = types.ModuleType("numpy")

    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "torchvision": fake_torchvision,
            "torchvision.datasets": fake_tv_datasets,
            "PIL": fake_pil,
            "numpy": fake_numpy,
        },
    ):
        import importlib.util

        spec = importlib.util.spec_from_file_location("dataset_under_test", DATASET_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, fake_tv_datasets.CIFAR100


def _make_tar_gz(tmp_path: Path, entries: list[tuple[str, bytes, int]]) -> Path:
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name=name)
            info.type = kind
            if kind == tarfile.REGTYPE:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            elif kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = "target"
                tar.addfile(info)
            else:
                tar.addfile(info)
    return archive


def test_no_unverified_huggingface_mirror():
    source = DATASET_PATH.read_text(encoding="utf-8")
    assert "huggingface.co" not in source
    assert "CIFAR100_FAST_MIRROR" not in source


def test_ensure_cifar100_downloaded_uses_official_torchvision(tmp_path: Path):
    module, mock_cifar100 = _load_dataset_module_with_mocks()
    module.ensure_cifar100_downloaded(str(tmp_path))
    mock_cifar100.assert_called_once_with(root=str(tmp_path), train=True, download=True)


def test_safe_extract_tar_allows_valid_files(tmp_path: Path):
    module, _ = _load_dataset_module_with_mocks()
    archive = _make_tar_gz(tmp_path, [("cifar-100-python/train", b"ok", tarfile.REGTYPE)])
    dest = tmp_path / "out"
    dest.mkdir()
    module.safe_extract_tar(str(archive), str(dest))
    assert (dest / "cifar-100-python" / "train").read_bytes() == b"ok"


@pytest.mark.parametrize(
    "bad_name,kind",
    [
        ("../evil.txt", tarfile.REGTYPE),
        ("/etc/passwd", tarfile.REGTYPE),
        ("sub/../../escape.txt", tarfile.REGTYPE),
        ("evil_symlink", tarfile.SYMTYPE),
        ("evil_hardlink", tarfile.LNKTYPE),
    ],
)
def test_safe_extract_tar_rejects_unsafe_members(tmp_path: Path, bad_name: str, kind: int):
    module, _ = _load_dataset_module_with_mocks()
    archive = _make_tar_gz(tmp_path, [(bad_name, b"bad", kind)])
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError):
        module.safe_extract_tar(str(archive), str(dest))


def test_checkpointer_uses_weights_only_true():
    tree = ast.parse(CHECKPOINTER_PATH.read_text(encoding="utf-8"))
    torch_load_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "load"
            ):
                torch_load_calls.append(node)

    assert len(torch_load_calls) == 1
    kw_names = {kw.arg: kw.value for kw in torch_load_calls[0].keywords}
    assert "weights_only" in kw_names
    assert isinstance(kw_names["weights_only"], ast.Constant)
    assert kw_names["weights_only"].value is True
