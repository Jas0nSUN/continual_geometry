from __future__ import annotations

"""Multi-process experiment orchestrator."""

import importlib
import json
import multiprocessing as mp
import os
import random
import traceback
from dataclasses import replace
import re
from queue import Empty
from typing import Callable, List, Tuple

from continual_geometry.presets import DEVICE_IDS, FAIL_ROOT, RESULTS_JSON_ROOT, ensure_output_dirs

SUITE_NAME = os.getenv("SUITE_NAME", "task_il_main")
SHUFFLE_SPECS = os.getenv("SHUFFLE_SPECS", "1") not in {"0", "false", "False"}
FAIL_FAST = os.getenv("FAIL_FAST", "0") in {"1", "true", "True"}
QUEUE_GET_TIMEOUT = 2.0
SET_CPU_THREAD_LIMITS = True
PREVIEW_LIMIT = 8
WORKERS_PER_GPU = int(os.getenv("WORKERS_PER_GPU", "1"))


def _suite_descriptor() -> Tuple[str, str, str]:
    mapping = {
        "class_il_main": ("continual_geometry.runners.class_il", "RUNS", "run_one"),
        "task_il_main": ("continual_geometry.runners.task_il", "RUNS", "run_one"),
        "class_il_posthoc_calibration": ("continual_geometry.experiments.class_il_posthoc_calibration", "RUNS", "run_one"),
        "head_step_matched_sweep": ("continual_geometry.experiments.head_step_matched_sweep", "RUNS", "run_one"),
        "optimizer_fairness_matrix": ("continual_geometry.experiments.optimizer_fairness_matrix", "RUNS", "run_one"),
        "representation_coupling_ladder": ("continual_geometry.experiments.representation_coupling_ladder", "RUNS", "run_one"),
        "realized_dynamics_logging": ("continual_geometry.experiments.realized_dynamics_logging", "RUNS", "run_one"),
        "class_il_vfs_ablations": ("continual_geometry.experiments.class_il_vfs_ablations", "RUNS", "run_one"),
        "class_il_vfs_component_ablation": ("continual_geometry.experiments.class_il_vfs_component_ablation", "RUNS", "run_one"),
        "class_il_mechanism_compare": ("continual_geometry.experiments.class_il_mechanism_compare", "RUNS", "run_one"),
        "baseline_tuning": ("continual_geometry.experiments.baseline_tuning", "RUNS", "run_one"),
        "baseline_resweep_frozen": ("continual_geometry.experiments.baseline_resweep_frozen", "RUNS", "run_one"),
        "vfs_tuning": ("continual_geometry.experiments.vfs_tuning", "RUNS", "run_one"),
        "vfs_resweep_frozen": ("continual_geometry.experiments.vfs_resweep_frozen", "RUNS", "run_one"),
        "task_il_broader_baselines": ("continual_geometry.experiments.task_il_broader_baselines", "RUNS", "run_one"),
        "class_il_head_erace_composition": ("continual_geometry.experiments.class_il_head_erace_composition", "RUNS", "run_one"),
        "class_il_head_erace_ece_gap": ("continual_geometry.experiments.class_il_head_erace_ece_gap", "RUNS", "run_one"),
        "class_il_head_derpp_composition": ("continual_geometry.experiments.class_il_head_derpp_composition", "RUNS", "run_one"),
        "class_il_head_der_composition": ("continual_geometry.experiments.class_il_head_der_composition", "RUNS", "run_one"),
        "class_il_head_combo_frontier": ("continual_geometry.experiments.class_il_head_combo_frontier", "RUNS", "run_one"),
        "class_il_head_erace_composition_tuning": ("continual_geometry.experiments.class_il_head_erace_composition_tuning", "RUNS", "run_one"),
        "class_il_head_derpp_composition_tuning": ("continual_geometry.experiments.class_il_head_derpp_composition_tuning", "RUNS", "run_one"),
        "class_il_head_combo_tuning": ("continual_geometry.experiments.class_il_head_combo_tuning", "RUNS", "run_one"),
        "class_il_head_erace_composition_tuned_resweep": ("continual_geometry.experiments.class_il_head_erace_composition_tuned_resweep", "RUNS", "run_one"),
        "class_il_head_derpp_composition_tuned_resweep": ("continual_geometry.experiments.class_il_head_derpp_composition_tuned_resweep", "RUNS", "run_one"),
        "class_il_head_combo_tuned_frontier": ("continual_geometry.experiments.class_il_head_combo_tuned_frontier", "RUNS", "run_one"),
        "debug": ("continual_geometry.experiments.debug_smoke", "RUNS", "run_one"),
    }
    if SUITE_NAME not in mapping:
        raise KeyError(f"Unknown SUITE_NAME: {SUITE_NAME}")
    return mapping[SUITE_NAME]




def _sanitize_tag(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "-", str(value).strip().lower()).strip("-")
    return value or "default"


def _parse_backbone_overrides() -> dict[str, str]:
    overrides: dict[str, str] = {}
    global_backbone = os.getenv("CG_BACKBONE", "").strip()
    if global_backbone:
        overrides["*"] = global_backbone
    mapping_env = os.getenv("CG_BACKBONE_MAP", "").strip()
    if mapping_env:
        for item in mapping_env.split(","):
            item = item.strip()
            if not item or ":" not in item:
                continue
            dataset_name, backbone_name = item.split(":", 1)
            dataset_name = dataset_name.strip()
            backbone_name = backbone_name.strip()
            if dataset_name and backbone_name:
                overrides[dataset_name] = backbone_name
    return overrides


def _override_backbone_for_spec(spec):
    overrides = _parse_backbone_overrides()
    if not overrides or not hasattr(spec, "backbone_name"):
        return spec
    dataset_name = str(getattr(getattr(spec, "benchmark", None), "dataset_name", ""))
    new_backbone = overrides.get(dataset_name, overrides.get("*", "")).strip()
    if not new_backbone or new_backbone == str(getattr(spec, "backbone_name", "")):
        return spec

    old_run_name = str(getattr(spec, "run_name", ""))
    old_tag = _sanitize_tag(getattr(spec, "backbone_name", ""))
    new_tag = _sanitize_tag(new_backbone)
    bb_suffix = f"_bb{new_tag}"
    if old_run_name.endswith(f"_bb{old_tag}"):
        new_run_name = old_run_name[: -len(f"_bb{old_tag}")] + bb_suffix
    elif "_bb" in old_run_name:
        new_run_name = re.sub(r"_bb[A-Za-z0-9-]+$", bb_suffix, old_run_name)
    else:
        new_run_name = old_run_name + bb_suffix

    note_prefix = str(getattr(spec, "notes", "") or "")
    note_extra = f" backbone_override={new_backbone}"
    if note_extra.strip() in note_prefix:
        new_notes = note_prefix
    else:
        new_notes = (note_prefix + note_extra).strip()

    return replace(spec, backbone_name=new_backbone, run_name=new_run_name, notes=new_notes)


def _apply_runtime_overrides(specs: List):
    return [_override_backbone_for_spec(spec) for spec in specs]

def _load_suite_objects() -> Tuple[List, Callable]:
    module_name, runs_attr, runner_attr = _suite_descriptor()
    mod = importlib.import_module(module_name)
    runs = getattr(mod, runs_attr)
    runner = getattr(mod, runner_attr)
    return list(runs), runner


def _apply_env_filters(specs: List):
    method_env = os.getenv("CG_ONLY_METHODS", "").strip()
    if method_env:
        keep = {m.strip().lower() for m in method_env.split(",") if m.strip()}
        specs = [s for s in specs if str(getattr(s, "method", "")).lower() in keep]
    dataset_env = os.getenv("CG_ONLY_DATASETS", "").strip()
    if dataset_env:
        keep = {d.strip() for d in dataset_env.split(",") if d.strip()}
        specs = [s for s in specs if str(getattr(getattr(s, "benchmark", None), "dataset_name", "")) in keep]
    return specs




def _should_prepare_datasets() -> bool:
    if SUITE_NAME != "debug":
        return True
    mode = os.getenv("CG_SMOKE_EXECUTE", "auto").strip().lower()
    if mode in {"0", "false", "no", "off", "dry", "dryrun", "preview"}:
        return False
    if mode in {"1", "true", "yes", "on", "execute"}:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec("avalanche") is not None
    except Exception:
        return False

def _bind_single_gpu(physical_gpu_id: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if SET_CPU_THREAD_LIMITS:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _write_fail_log(worker_id: int, physical_gpu_id: int, spec, tb: str) -> str:
    FAIL_ROOT.mkdir(parents=True, exist_ok=True)
    fname = f"worker{worker_id}_gpu{physical_gpu_id}_{spec.run_name}.log"
    path = FAIL_ROOT / fname
    with path.open("a", encoding="utf-8") as f:
        f.write(f"spec={spec}\n")
        f.write(tb)
        f.write("\n" + "=" * 80 + "\n")
    return str(path)


def _result_json_path(spec):
    return RESULTS_JSON_ROOT / f"{spec.run_name}.json"


def _has_completed_json(spec) -> bool:
    path = _result_json_path(spec)
    if not path.exists() or not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    row = payload.get("row")
    if not isinstance(row, dict):
        return False
    return str(row.get("run_name")) == str(spec.run_name)


def _partition_specs_by_completion(specs: List) -> Tuple[List, List]:
    pending, skipped = [], []
    for spec in specs:
        (skipped if _has_completed_json(spec) else pending).append(spec)
    return pending, skipped


def _preview_names(specs: List, limit: int = PREVIEW_LIMIT) -> str:
    if not specs:
        return "[]"
    names = [str(getattr(spec, "run_name", spec)) for spec in specs[:limit]]
    suffix = "" if len(specs) <= limit else f", ... (+{len(specs) - limit} more)"
    return "[" + ", ".join(names) + suffix + "]"


def _worker(worker_id: int, physical_gpu_id: int, task_queue: mp.Queue, err_queue: mp.Queue):
    _bind_single_gpu(physical_gpu_id)
    try:
        import torch
        torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
        torch.set_num_interop_threads(int(os.getenv("TORCH_NUM_INTEROP_THREADS", "1")))
    except Exception:
        pass
    _, runner = _load_suite_objects()
    print(f"[WORKER START] worker={worker_id} physical_gpu={physical_gpu_id} -> local_cuda=0", flush=True)
    while True:
        try:
            spec = task_queue.get(timeout=QUEUE_GET_TIMEOUT)
        except Empty:
            continue
        if spec is None:
            print(f"[WORKER EXIT] worker={worker_id} physical_gpu={physical_gpu_id}", flush=True)
            return
        local_spec = replace(spec, gpu_id=0)
        try:
            runner(local_spec)
        except Exception:
            tb = traceback.format_exc()
            fail_path = _write_fail_log(worker_id, physical_gpu_id, local_spec, tb)
            msg = f"[FAILED SPEC] worker={worker_id} physical_gpu={physical_gpu_id} run={local_spec.run_name}\nfail_log={fail_path}\n{tb}"
            print(msg, flush=True)
            err_queue.put(msg)
            if FAIL_FAST:
                os._exit(1)


def main() -> int:
    # Keep the original orchestration logic intact, but ensure the multiprocessing
    # start method is correct even when suite.main() is invoked via an imported
    # helper script (e.g. scripts/run_suite.py) rather than executing suite.py
    # as __main__.
    try:
        current = mp.get_start_method(allow_none=True)
    except TypeError:
        current = None
    if current != "spawn":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

    from continual_geometry.core import prepare_all_unique_datasets, write_runtime_manifest

    ensure_output_dirs()
    runs, _runner = _load_suite_objects()
    all_specs = _apply_runtime_overrides(_apply_env_filters(list(runs)))
    pending_specs, skipped_specs = _partition_specs_by_completion(all_specs)

    total_planned = len(all_specs)
    skipped_count = len(skipped_specs)
    queued_runs = len(pending_specs)

    if len(DEVICE_IDS) <= 0:
        raise RuntimeError("DEVICE_IDS is empty.")
    if WORKERS_PER_GPU <= 0:
        raise RuntimeError("WORKERS_PER_GPU must be >= 1.")

    expanded_gpu_ids: List[int] = []
    for gpu_id in DEVICE_IDS:
        expanded_gpu_ids.extend([gpu_id] * WORKERS_PER_GPU)

    max_workers = len(expanded_gpu_ids)
    num_workers = min(max_workers, queued_runs) if queued_runs > 0 else 0
    active_gpu_ids = expanded_gpu_ids[:num_workers]

    print(f"[START] suite={SUITE_NAME} total_planned={total_planned} queued_runs={queued_runs} skipped_existing_json={skipped_count} workers={num_workers}", flush=True)
    print(f"[START] active_gpu_ids={active_gpu_ids}", flush=True)
    if skipped_specs:
        print(f"[START] skipped_examples={_preview_names(skipped_specs)}", flush=True)
    if pending_specs:
        print(f"[START] queued_examples={_preview_names(pending_specs)}", flush=True)

    if queued_runs == 0:
        write_runtime_manifest()
        print(f"[DONE] total_planned={total_planned} queued_runs=0 skipped_existing_json={skipped_count} workers=0 exit_code=0", flush=True)
        return 0

    if SHUFFLE_SPECS:
        random.shuffle(pending_specs)

    if _should_prepare_datasets():
        prepare_all_unique_datasets(pending_specs)
    write_runtime_manifest()

    # Start workers before filling the queue. This avoids a producer-side deadlock
    # when a large suite has more queued specs than the bounded multiprocessing
    # queue can hold before any consumer exists.
    task_queue: mp.Queue = mp.Queue(maxsize=max(512, min(4096, queued_runs + num_workers + 8)))
    err_queue: mp.Queue = mp.Queue()

    procs: List[mp.Process] = []
    for wid, physical_gpu_id in enumerate(active_gpu_ids):
        p = mp.Process(target=_worker, args=(wid, physical_gpu_id, task_queue, err_queue), daemon=False)
        p.start()
        procs.append(p)

    for spec in pending_specs:
        task_queue.put(spec)
    for _ in range(num_workers):
        task_queue.put(None)

    exit_code = 0
    for p in procs:
        p.join()
        if p.exitcode not in (0, None):
            exit_code = p.exitcode

    errors = []
    while True:
        try:
            errors.append(err_queue.get_nowait())
        except Empty:
            break
        except Exception:
            break
    if errors:
        print("\n========== ERRORS ==========")
        for e in errors[:50]:
            print(e)
        if len(errors) > 50:
            print(f"... ({len(errors) - 50} more)")
    print(f"[DONE] total_planned={total_planned} queued_runs={queued_runs} skipped_existing_json={skipped_count} workers={num_workers} exit_code={exit_code}", flush=True)
    return 0 if exit_code == 0 else 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    raise SystemExit(main())
