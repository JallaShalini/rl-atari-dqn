def test_api_import():
    from src.api.main import app
    assert app is not None
