import pytest
import torch


def pytest_addoption(parser):
    parser.addoption("--run-gpu", action="store_true", default=False)


def pytest_configure(config):
    torch.set_num_threads(1)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "cuda" in item.name or item.get_closest_marker("gpu"):
            item.add_marker(pytest.mark.gpu)
            if not config.getoption("--run-gpu") or not torch.cuda.is_available():
                item.add_marker(pytest.mark.skip(reason="GPU checks require CUDA and --run-gpu"))
