from backend.agent.graph.checkpoints.store import InMemoryCheckpointStore


def test_checkpoint_store_roundtrip():
    store = InMemoryCheckpointStore()
    store.save("key", {"value": 1})
    assert store.load("key") == {"value": 1}
