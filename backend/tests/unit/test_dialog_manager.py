from backend.agent.memory import short_term as dialog


def test_recent_history_returns_list():
    history = dialog.get_recent_history("nonexistent-patient", limit=2)
    assert isinstance(history, list)
