from src.common import error_counts, normalize_russian


def test_normalization():
    assert normalize_russian("Ёлка — ЭТО тест!") == "елка это тест"


def test_error_counts():
    assert error_counts("это тест", "это текст") == (1, 2, 1, 7)
