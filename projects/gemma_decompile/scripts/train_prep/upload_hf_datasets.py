"""Upload verified training and holdout evaluation datasets to Hugging Face Hub (Private by default).

Supports multi-config uploads so ``offline_grpo`` can be added later to the same training
repository after Stage-2 Student K=6 rollout collection without re-uploading ``sft`` or
``env_grpo``.

Example:
    python projects/gemma_decompile/scripts/train_prep/upload_hf_datasets.py \\
        --data-root /path/to/data
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TRAIN_REPO = "johmaru/gemma-decompile-halo"
DEFAULT_EVAL_REPO = "johmaru/gemma-decompile-eval"
VALID_TRAIN_CONFIGS: tuple[str, ...] = (
    "sft",
    "sft_star_e4b",
    "env_grpo",
    "offline_grpo",
    "offline_grpo_v2",
    "offline_grpo_v3",
    "offline_grpo_thinking_on_v4",
    "offline_grpo_thinking_on_v4_5",
    "offline_grpo_thinking_on_v4_6",
    "offline_grpo_thinking_on_v5",
    "offline_grpo_26b_v2",
    "rft_26b",
)


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL dataset not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    if not rows:
        raise ValueError(f"JSONL dataset is empty: {path}")
    return rows


def _extract_yaml_frontmatter(readme_text: str) -> str:
    """Return the leading ``--- ... ---`` YAML frontmatter block if present."""
    if not readme_text.startswith("---"):
        return ""
    lines = readme_text.splitlines(keepends=True)
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "".join(lines[: idx + 1])
    return ""


def _extract_config_stats_from_frontmatter(readme_text: str) -> dict[str, dict[str, int]]:
    """Parse existing Hub train/test split counts per config from YAML frontmatter."""
    frontmatter = _extract_yaml_frontmatter(readme_text)
    if not frontmatter:
        return {}
    inner = "\n".join(frontmatter.splitlines()[1:-1])
    parsed = yaml.safe_load(inner)
    if not isinstance(parsed, Mapping):
        return {}
    raw_infos = parsed.get("dataset_info")
    infos = [raw_infos] if isinstance(raw_infos, Mapping) else raw_infos
    if not isinstance(infos, list):
        return {}
    out: dict[str, dict[str, int]] = {}
    for entry in infos:
        if not isinstance(entry, Mapping):
            continue
        cfg_name = entry.get("config_name")
        splits = entry.get("splits")
        if cfg_name not in VALID_TRAIN_CONFIGS or not isinstance(splits, list):
            continue
        counts: dict[str, int] = {}
        for sp in splits:
            if isinstance(sp, Mapping) and "name" in sp and "num_examples" in sp:
                counts[str(sp["name"])] = int(sp["num_examples"])
        if counts:
            out[str(cfg_name)] = counts
    return out


def merge_frontmatter_and_body(existing_readme: str, markdown_body: str) -> str:
    """Preserve Hub-generated ``configs:`` YAML frontmatter while replacing the card body."""
    frontmatter = _extract_yaml_frontmatter(existing_readme)
    body = markdown_body.strip() + "\n"
    if frontmatter:
        return frontmatter.rstrip() + "\n\n" + body
    return body


def render_train_dataset_card(
    *,
    repo_id: str,
    config_stats: Mapping[str, Mapping[str, int]],
) -> str:
    """Render the Hugging Face Dataset Card body for the training repository."""
    rows_md: list[str] = []
    for cfg_name in VALID_TRAIN_CONFIGS:
        if cfg_name in config_stats:
            st = config_stats[cfg_name]
            rows_md.append(
                f"| `{cfg_name}` | `{st.get('train', 0)}` | `{st.get('test', 0)}` "
                f"| `{st.get('train', 0) + st.get('test', 0)}` |"
            )
    if not rows_md:
        rows_md.append("| *(pending)* | `0` | `0` | `0` |")
    table = "\n".join(rows_md)
    return f"""# {repo_id}

Built for the **White Circle Halo Competition** (`ft-gemma` track).

## Overview

Verified C11 decompilation post-training datasets for **Gemma 4** (`google/gemma-4-E4B-it` and scale-up `google/gemma-4-26B-A4B-it`), formatted natively for **Halo 1.3.0** (`repo:config` loading).

- **Task**: Reconstruct clean, warning-free, functionally equivalent C11 implementations from stripped x86-64 ELF disassembly (`llvm-objdump`) and raw Ghidra pseudo-C.
- **Verification**: Every training completion is verified through a deterministic C11 compiler + multi-TU test-harness execution verifier (`CVerifier`: compile, zero-warning, Ghidra-artifact cleanliness, and functional unit test pass rate).
- **Teacher Provenance** (permissive open-weight only):
  - `google/gemma-4-26b-a4b-it-maas` (279 synthesized functions; 616 SFT verified completions)
  - `Gemma-4-31B-it-QAT-Q4_0-MTP` (28 synthesized functions; 32 SFT verified completions)
- **Holdout Contamination Gate**: Strictly checked against all **96 holdout functions** (72 Standard + 24 Hard) via exact, normalized, and alpha-renamed source hashing — **0 leaks**. Train/test splits are strictly disjoint by `func_id` (276 train / 31 test unique functions across 307 seeds).

## Configs & Splits

| Config | `train` | `test` | Total |
|---|---:|---:|---:|
{table}

## Usage with Halo 1.3.0

```yaml
# Stage-1 SFT
dataset: {repo_id}:sft

# Stage-2 Offline GRPO v1 (dense reward)
dataset: {repo_id}:offline_grpo

# Stage-2 Offline GRPO v2 (strict pass-gated reward)
dataset: {repo_id}:offline_grpo_v2

# Phase-2 26B-A4B Offline GRPO v2 (strict pass-gated reward)
dataset: {repo_id}:offline_grpo_26b_v2

# Stage-2 Environmental GRPO
dataset: {repo_id}:env_grpo
```
"""


def render_eval_dataset_card(
    *,
    repo_id: str,
    eval_stats: Mapping[str, Mapping[str, Any]],
) -> str:
    """Render the Hugging Face Dataset Card body for the holdout evaluation repository."""
    rows_md: list[str] = []
    for cfg_name in ("standard", "hard"):
        if cfg_name in eval_stats:
            st = eval_stats[cfg_name]
            opts = ", ".join(st.get("opt_levels", [])) or "N/A"
            rows_md.append(
                f"| `{cfg_name}` | `{st['rows']}` | `{st['unique_funcs']}` | `{opts}` |"
            )
    table = "\n".join(rows_md)
    return f"""# {repo_id}

Built for the **White Circle Halo Competition** (`ft-gemma` track).

## Overview

Held-out C11 decompilation evaluation benchmark for verifying **Gemma 4** post-training improvements with deterministic compilation and unit-test execution (`CVerifier`).

- **Zero Training Overlap**: Strictly disjoint from `johmaru/gemma-decompile-halo` across all **96 unique holdout functions** (72 Standard + 24 Hard), verified by exact, whitespace-normalized, and alpha-renamed source hashing (**0 leaks**).
- **Split**: Each config stores its rows in the `test` split.

## Configs

| Config | Rows (`test`) | Unique Functions | Optimization Levels |
|---|---:|---:|---|
{table}

## Usage

```python
from datasets import load_dataset

std_ds = load_dataset("{repo_id}", "standard", split="test")
hard_ds = load_dataset("{repo_id}", "hard", split="test")
```
"""


def _download_existing_readme(repo_id: str) -> str:
    """Download current Hub README.md text if present, else return an empty string."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError  # noqa: PLC0415

    try:
        readme_path = hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="dataset")
        return Path(readme_path).read_text(encoding="utf-8")
    except (EntryNotFoundError, HfHubHTTPError, FileNotFoundError):
        return ""


def _upload_readme_preserving_frontmatter(
    *,
    api: Any,
    repo_id: str,
    markdown_body: str,
    commit_message: str,
    existing_readme: str | None = None,
) -> None:
    """Download current Hub README.md (if any), preserve YAML configs frontmatter, and upload."""
    existing = _download_existing_readme(repo_id) if existing_readme is None else existing_readme
    merged = merge_frontmatter_and_body(existing, markdown_body)
    api.upload_file(
        path_or_fileobj=merged.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
    )


def upload_train_datasets(
    *,
    data_root: Path,
    repo_id: str,
    configs: Sequence[str],
    offline_grpo_dir: Path | None = None,
    offline_grpo_v2_dir: Path | None = None,
    offline_grpo_26b_v2_dir: Path | None = None,
    rft_26b_dir: Path | None = None,
    private: bool = True,
    dry_run: bool = False,
) -> dict[str, dict[str, int]]:
    """Push selected training DatasetDict configs to ``repo_id``."""
    from datasets import DatasetDict, load_from_disk  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    dir_map: dict[str, Path] = {
        "sft": data_root / "train" / "sft_dataset",
        "sft_star_e4b": data_root / "train" / "sft_star_e4b_dataset",
        "env_grpo": data_root / "train" / "env_grpo_dataset",
        "offline_grpo": offline_grpo_dir or (data_root / "train" / "offline_grpo_dataset"),
        "offline_grpo_v2": (
            offline_grpo_v2_dir or (data_root / "train" / "offline_grpo_v2_dataset")
        ),
        "offline_grpo_v3": data_root / "train" / "offline_grpo_v3_dataset",
        "offline_grpo_thinking_on_v4": data_root / "train" / "offline_grpo_thinking_on_v4_dataset",
        "offline_grpo_thinking_on_v4_5": (
            data_root / "train" / "v45_curated" / "offline_grpo_v45_curated_dataset"
        ),
        "offline_grpo_thinking_on_v4_6": (
            data_root / "train" / "v46_round2" / "offline_grpo_v46_round2_dataset"
        ),
        "offline_grpo_thinking_on_v5": (
            data_root / "train" / "v5_thinking_on" / "offline_grpo_thinking_on_v5_dataset"
        ),
        "offline_grpo_26b_v2": (
            offline_grpo_26b_v2_dir or (data_root / "train" / "offline_grpo_26b_v2_dataset")
        ),
        "rft_26b": rft_26b_dir or (data_root / "train" / "rft_26b_dataset"),
    }

    loaded: dict[str, Any] = {}
    stats: dict[str, dict[str, int]] = {}
    for cfg_name in configs:
        if cfg_name not in dir_map:
            raise ValueError(f"Unknown train config {cfg_name!r}; choose from {VALID_TRAIN_CONFIGS}")
        ds_dir = dir_map[cfg_name]
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Training DatasetDict directory not found for {cfg_name}: {ds_dir}")
        ds = load_from_disk(str(ds_dir))
        if not isinstance(ds, DatasetDict) or "train" not in ds or "test" not in ds:
            raise ValueError(f"Expected DatasetDict with 'train' and 'test' splits at {ds_dir}")
        loaded[cfg_name] = ds
        stats[cfg_name] = {"train": len(ds["train"]), "test": len(ds["test"])}

    if dry_run:
        render_train_dataset_card(repo_id=repo_id, config_stats=stats)
        print(f"[DRY-RUN] train repo={repo_id} private={private} stats={stats}")  # noqa: T201
        return stats

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for cfg_name, ds in loaded.items():
        print(f"Uploading {repo_id}:{cfg_name} ({stats[cfg_name]}) private={private}...")  # noqa: T201
        ds.push_to_hub(
            repo_id=repo_id,
            config_name=cfg_name,
            private=private,
            commit_message=f"Upload {cfg_name} config ({stats[cfg_name]['train']} train / {stats[cfg_name]['test']} test)",
        )
    existing_readme = _download_existing_readme(repo_id)
    merged_stats = {**_extract_config_stats_from_frontmatter(existing_readme), **stats}
    card_body = render_train_dataset_card(repo_id=repo_id, config_stats=merged_stats)
    _upload_readme_preserving_frontmatter(
        api=api,
        repo_id=repo_id,
        markdown_body=card_body,
        commit_message="Update White Circle Halo Competition dataset card",
        existing_readme=existing_readme,
    )
    return stats


def upload_eval_datasets(
    *,
    data_root: Path,
    repo_id: str,
    private: bool = True,
    dry_run: bool = False,
) -> dict[str, dict[str, Any]]:
    """Push ``standard`` and ``hard`` holdout JSONL eval benchmarks to ``repo_id``."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    sources: dict[str, Path] = {
        "standard": data_root / "eval_holdout" / "eval_holdout.jsonl",
        "hard": data_root / "eval_holdout_hard" / "eval_holdout_hard.jsonl",
    }

    loaded: dict[str, Any] = {}
    stats: dict[str, dict[str, Any]] = {}
    for cfg_name, jsonl_path in sources.items():
        rows = load_jsonl_rows(jsonl_path)
        unique_funcs = len({str(r["func_id"]) for r in rows if "func_id" in r})
        opt_levels = sorted({str(r["opt_level"]) for r in rows if r.get("opt_level")})
        loaded[cfg_name] = DatasetDict({"test": Dataset.from_list(rows)})
        stats[cfg_name] = {
            "rows": len(rows),
            "unique_funcs": unique_funcs,
            "opt_levels": opt_levels,
        }

    card_body = render_eval_dataset_card(repo_id=repo_id, eval_stats=stats)
    if dry_run:
        print(f"[DRY-RUN] eval repo={repo_id} private={private} stats={stats}")  # noqa: T201
        return stats

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for cfg_name, ds in loaded.items():
        print(f"Uploading {repo_id}:{cfg_name} ({stats[cfg_name]}) private={private}...")  # noqa: T201
        ds.push_to_hub(
            repo_id=repo_id,
            config_name=cfg_name,
            private=private,
            commit_message=f"Upload {cfg_name} holdout eval ({stats[cfg_name]['rows']} rows / {stats[cfg_name]['unique_funcs']} funcs)",
        )
    _upload_readme_preserving_frontmatter(
        api=api,
        repo_id=repo_id,
        markdown_body=card_body,
        commit_message="Update White Circle Halo Competition eval dataset card",
    )
    return stats


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for HF Hub dataset uploads."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/train_prep/upload_hf_datasets.py",
        description="Upload verified Halo training and holdout eval datasets to Hugging Face Hub.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Root directory containing train/, eval_holdout/, eval_holdout_hard/.",
    )
    parser.add_argument(
        "--train-repo",
        default=DEFAULT_TRAIN_REPO,
        help=f"Target HF Dataset repo for training data (default: {DEFAULT_TRAIN_REPO}).",
    )
    parser.add_argument(
        "--eval-repo",
        default=DEFAULT_EVAL_REPO,
        help=f"Target HF Dataset repo for holdout eval data (default: {DEFAULT_EVAL_REPO}).",
    )
    parser.add_argument(
        "--train-configs",
        nargs="+",
        choices=VALID_TRAIN_CONFIGS,
        default=["sft", "env_grpo"],
        help=(
            "Training configs to upload (default: sft env_grpo; pass offline_grpo, "
            "offline_grpo_v2, or offline_grpo_26b_v2 after K=6 rollouts)."
        ),
    )
    parser.add_argument(
        "--offline-grpo-dir",
        type=Path,
        default=None,
        help="Optional explicit path to offline_grpo_dataset DatasetDict.",
    )
    parser.add_argument(
        "--offline-grpo-v2-dir",
        type=Path,
        default=None,
        help="Optional explicit path to offline_grpo_v2_dataset DatasetDict.",
    )
    parser.add_argument(
        "--offline-grpo-26b-v2-dir",
        type=Path,
        default=None,
        help="Optional explicit path to offline_grpo_26b_v2_dataset DatasetDict.",
    )
    parser.add_argument(
        "--rft-26b-dir",
        type=Path,
        default=None,
        help="Optional explicit path to rft_26b_dataset DatasetDict.",
    )
    parser.add_argument("--skip-train", action="store_true", help="Skip uploading training configs.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip uploading eval configs.")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Upload as public repositories (default: Private until final submission).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate datasets and print stats without uploading.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    private = not args.public

    if not args.skip_train:
        train_stats = upload_train_datasets(
            data_root=args.data_root,
            repo_id=args.train_repo,
            configs=args.train_configs,
            offline_grpo_dir=args.offline_grpo_dir,
            offline_grpo_v2_dir=args.offline_grpo_v2_dir,
            offline_grpo_26b_v2_dir=args.offline_grpo_26b_v2_dir,
            rft_26b_dir=args.rft_26b_dir,
            private=private,
            dry_run=args.dry_run,
        )
        print(f"Train upload complete ({args.train_repo}, private={private}): {train_stats}")  # noqa: T201

    if not args.skip_eval:
        eval_stats = upload_eval_datasets(
            data_root=args.data_root,
            repo_id=args.eval_repo,
            private=private,
            dry_run=args.dry_run,
        )
        print(f"Eval upload complete ({args.eval_repo}, private={private}): {eval_stats}")  # noqa: T201

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
