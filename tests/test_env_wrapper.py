def test_env_wrapper_import():
    from src.environment.atari_env_wrapper import AtariEnvWrapper
    assert AtariEnvWrapper is not None
