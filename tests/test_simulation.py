from octane.smoke import run


def test_real_1v1_rollout_and_reset():
    result = run(steps=500, seed=123)
    assert result["steps"] == 500
    assert len(result["observation_shapes"]) == 2
