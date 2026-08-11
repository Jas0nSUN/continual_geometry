from __future__ import annotations


def test_package_imports() -> None:
    import continual_geometry

    assert continual_geometry.__version__


def test_head_combo_builder_metadata() -> None:
    from continual_geometry.presets import build_classil_head_erace_composition_tuned_resweep_runs

    runs = build_classil_head_erace_composition_tuned_resweep_runs()
    assert runs
    first = runs[0]
    assert first.benchmark.task_type == "classIL"
    assert "composition_suite" in first.method_cfg


def test_taskil_builder_metadata() -> None:
    from continual_geometry.presets import build_main_taskil_runs

    RUNS = build_main_taskil_runs()
    assert RUNS
    assert RUNS[0].benchmark.task_type == "taskIL"
