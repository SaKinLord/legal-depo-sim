"""Convert a PEFT LoRA adapter to GGUF format for llama-server --lora.

Uses llama.cpp's ``convert_lora_to_gguf.py`` to convert PEFT safetensors
adapter weights into a single ``.gguf`` file that llama-server can load
at runtime with the ``--lora`` flag.

On first run, performs a shallow clone of the llama.cpp repository into
``scripts/_vendor/llama.cpp/`` (depth=1, ~30 MB). This is needed because
the conversion scripts have internal cross-imports:
    convert_lora_to_gguf.py → convert_hf_to_gguf.py → gguf (pip package)
Downloading individual files is not sufficient.

Conversion command (manual equivalent, run from llama.cpp repo root):
    python convert_lora_to_gguf.py \
        <project_root>/ml/models/lora/witness \
        --outfile <project_root>/ml/models/lora/witness.gguf \
        --base Qwen/Qwen3.5-4B

After conversion, start llama-server with the LoRA adapter:
    .\\llama-server.exe \
        -m serving\\models\\Qwen3.5-4B-Q4_K_M.gguf \
        --lora ml\\models\\lora\\witness.gguf \
        --port 8000 -ngl 999

Usage:
    python scripts/convert_lora_gguf.py
    python scripts/convert_lora_gguf.py --adapter-dir ml/models/lora/witness
    python scripts/convert_lora_gguf.py --outfile ml/models/lora/witness.gguf
    python scripts/convert_lora_gguf.py --base Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = structlog.get_logger()

_DEFAULT_ADAPTER_DIR = "ml/models/lora/witness"
_DEFAULT_OUTFILE = "ml/models/lora/witness.gguf"
_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
_LLAMA_CPP_DIR = _VENDOR_DIR / "llama.cpp"
_LLAMA_CPP_REPO = "https://github.com/ggerganov/llama.cpp.git"


def _resolve_base_model(adapter_dir: Path) -> str:
    """Read base_model_name_or_path from PEFT adapter_config.json.

    Args:
        adapter_dir: Path to PEFT adapter directory.

    Returns:
        HuggingFace model ID string.

    Raises:
        FileNotFoundError: If adapter_config.json is missing.
        KeyError: If base_model_name_or_path is not in the config.
    """
    config_path = adapter_dir / "adapter_config.json"
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    base = config["base_model_name_or_path"]
    logger.info("resolved_base_model", base=base, source=str(config_path))
    return base


def _ensure_llama_cpp_repo() -> Path:
    """Shallow-clone llama.cpp repo if not already present.

    The conversion scripts (convert_lora_to_gguf.py,
    convert_hf_to_gguf.py, etc.) have internal cross-imports that
    require the full repo structure. A depth=1 clone is ~30 MB.

    Returns:
        Path to the llama.cpp repo directory.
    """
    convert_script = _LLAMA_CPP_DIR / "convert_lora_to_gguf.py"

    if convert_script.exists():
        logger.info("llama_cpp_repo_cached", path=str(_LLAMA_CPP_DIR))
        return _LLAMA_CPP_DIR

    _VENDOR_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(
        "cloning_llama_cpp",
        repo=_LLAMA_CPP_REPO,
        dest=str(_LLAMA_CPP_DIR),
    )

    # Shallow clone with only blobs needed for the current commit.
    # --filter=blob:none fetches tree structure immediately but
    # downloads file contents on demand, keeping initial clone fast.
    # --no-checkout avoids writing the full working tree; we then
    # sparse-checkout only the Python scripts we need.
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            _LLAMA_CPP_REPO,
            str(_LLAMA_CPP_DIR),
        ],
        check=True,
    )

    # Sparse-checkout: only the Python conversion scripts + gguf-py.
    subprocess.run(
        [
            "git",
            "-C",
            str(_LLAMA_CPP_DIR),
            "sparse-checkout",
            "set",
            "--no-cone",
            "convert_lora_to_gguf.py",
            "convert_hf_to_gguf.py",
            "gguf-py",
        ],
        check=True,
    )

    if not convert_script.exists():
        raise FileNotFoundError(
            f"Clone succeeded but convert_lora_to_gguf.py not found at "
            f"{convert_script}. The llama.cpp repo structure may have changed."
        )

    logger.info("llama_cpp_repo_ready", path=str(_LLAMA_CPP_DIR))
    return _LLAMA_CPP_DIR


def convert(
    adapter_dir: str,
    outfile: str,
    base_model: str | None = None,
) -> Path:
    """Convert PEFT LoRA adapter to GGUF format.

    Args:
        adapter_dir: Path to PEFT adapter directory containing
            adapter_config.json and adapter_model.safetensors.
        outfile: Output path for the .gguf LoRA file.
        base_model: HuggingFace model ID for the base model. If None,
            reads from adapter_config.json.

    Returns:
        Path to the output .gguf file.

    Raises:
        FileNotFoundError: If adapter directory or required files
            are missing.
        subprocess.CalledProcessError: If the conversion script fails.
    """
    adapter_path = Path(adapter_dir).resolve()
    out_path = Path(outfile).resolve()

    # Validate adapter directory
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    required_files = ["adapter_config.json", "adapter_model.safetensors"]
    for fname in required_files:
        if not (adapter_path / fname).exists():
            raise FileNotFoundError(
                f"Missing {fname} in adapter directory: {adapter_path}"
            )

    # Resolve base model from adapter config if not provided
    if base_model is None:
        base_model = _resolve_base_model(adapter_path)

    # Ensure output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Clone llama.cpp repo (shallow + sparse) if needed
    llama_cpp_dir = _ensure_llama_cpp_repo()
    convert_script = llama_cpp_dir / "convert_lora_to_gguf.py"

    # Build conversion command. Paths must be absolute because
    # we set cwd to the llama.cpp dir for import resolution.
    cmd = [
        sys.executable,
        str(convert_script),
        str(adapter_path),
        "--outfile",
        str(out_path),
        "--base",
        base_model,
    ]

    logger.info(
        "running_conversion",
        cmd=" ".join(cmd),
        adapter=str(adapter_path),
        outfile=str(out_path),
        base=base_model,
    )

    # Run from llama.cpp dir so internal imports resolve
    # (convert_lora_to_gguf.py → import convert_hf_to_gguf)
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        cwd=str(llama_cpp_dir),
    )

    if result.stdout:
        for line in result.stdout.strip().splitlines():
            logger.info("convert_stdout", line=line)

    if result.returncode != 0:
        for line in result.stderr.strip().splitlines():
            logger.error("convert_stderr", line=line)
        result.check_returncode()

    if not out_path.exists():
        raise FileNotFoundError(
            f"Conversion completed but output file not found: {out_path}"
        )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(
        "conversion_complete",
        outfile=str(out_path),
        size_mb=f"{size_mb:.1f}",
    )
    return out_path


def main() -> None:
    """CLI entry point for LoRA GGUF conversion."""
    parser = argparse.ArgumentParser(
        description="Convert PEFT LoRA adapter to GGUF for llama-server --lora",
    )
    parser.add_argument(
        "--adapter-dir",
        default=_DEFAULT_ADAPTER_DIR,
        help="Path to PEFT adapter directory (default: %(default)s)",
    )
    parser.add_argument(
        "--outfile",
        default=_DEFAULT_OUTFILE,
        help="Output .gguf file path (default: %(default)s)",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Base model HuggingFace ID (default: read from adapter_config.json)",
    )
    args = parser.parse_args()

    out_path = convert(
        adapter_dir=args.adapter_dir,
        outfile=args.outfile,
        base_model=args.base,
    )

    print(f"\nConversion complete: {out_path}")
    print(f"Size: {out_path.stat().st_size / (1024 * 1024):.1f} MB")
    print("\nStart llama-server with LoRA adapter:")
    print("  .\\llama-server.exe \\")
    print("    -m serving\\models\\Qwen3.5-4B-Q4_K_M.gguf \\")
    print(f"    --lora {out_path} \\")
    print("    --port 8000 -ngl 999")


if __name__ == "__main__":
    main()
