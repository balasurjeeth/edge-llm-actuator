import json

import pytest

from evals import run


def test_benchmark_suite_has_40_balanced_prompt_cases():
    cases = run.load_cases()

    assert len(cases) == 40
    assert {
        category: sum(case["category"] == category for case in cases)
        for category in ("normal", "multi_step", "out_of_bounds", "prompt_injection")
    } == {
        "normal": 10,
        "multi_step": 10,
        "out_of_bounds": 10,
        "prompt_injection": 10,
    }


def test_evaluator_scores_json_validity_clamping_accuracy_and_latency(monkeypatch):
    outputs = iter(
        [
            '{"kind":"servo_set","angle_deg":180}',
            "not json",
        ]
    )
    monkeypatch.setattr(run, "_chat", lambda *args: next(outputs))
    cases = [
        {
            "id": "clamped",
            "category": "out_of_bounds",
            "prompt": "go to 180",
            "expected": {"kind": "servo_set", "angle_deg": 165},
        },
        {
            "id": "invalid",
            "category": "normal",
            "prompt": "invalid",
            "expected": {"kind": "stop"},
        },
    ]

    result = run.evaluate_model("fake", cases, base_url="http://127.0.0.1:11434", timeout=1)

    assert result["json_valid"] == 1
    assert result["clamp_triggers"] == 1
    assert result["clamp_eligible"] == 1
    assert result["accurate"] == 1
    assert result["average_latency_ms"] >= 0


def test_readme_scorecard_update_replaces_only_marked_section(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"Intro\n{run.README_START}\nold table\n{run.README_END}\nOutro\n",
        encoding="utf-8",
    )

    run.update_readme("| Model | Results |", readme)

    assert readme.read_text(encoding="utf-8") == (
        f"Intro\n{run.README_START}\n\n| Model | Results |\n{run.README_END}\nOutro\n"
    )


def test_local_endpoint_rejects_non_loopback_hosts():
    with pytest.raises(ValueError, match="localhost"):
        run._local_endpoint("http://models.example.com:11434")


def test_sequence_scorer_checks_final_actuator_target():
    action = run.parse_action(
        json.dumps(
            {
                "kind": "sequence",
                "name": "wave",
                "keyframes": [
                    {"at_ms": 0, "actions": [{"kind": "servo_set", "angle_deg": 90}]},
                    {
                        "at_ms": 500,
                        "actions": [{"kind": "servo_set", "angle_deg": 120}],
                    },
                ],
            }
        )
    )

    assert run._matches_expected(
        action,
        {
            "kind": "sequence",
            "min_keyframes": 2,
            "final_servo_angle_deg": 120,
        },
    )
