def test_replay_buffer_basic():
    from src.replay_buffer.replay_buffer import ReplayBuffer
    buffer = ReplayBuffer(capacity=10)
    assert buffer.capacity == 10
