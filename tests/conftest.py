import pytest

from lpbf_process_window import get_material


@pytest.fixture(params=["316L", "Ti-6Al-4V"])
def material(request):
    return get_material(request.param)


@pytest.fixture
def steel():
    return get_material("316L")
