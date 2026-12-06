"""Unit tests for scripts/setup_docker.sh."""

import os
import subprocess
import pytest

SCRIPT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "setup_docker.sh"))


def test_setup_docker_help():
    """Verify -h / --help prints usage and exits with 0."""
    result = subprocess.run([SCRIPT_PATH, "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "Usage: setup_docker.sh [OPTIONS]" in result.stdout
    assert "--profile <aiy|usb>" in result.stdout


def test_setup_docker_version():
    """Verify -v / --version prints script version and exits with 0."""
    result = subprocess.run([SCRIPT_PATH, "--version"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "1.2.0" in result.stdout


def test_setup_docker_invalid_profile():
    """Verify an invalid profile exits with code 1 and error message."""
    result = subprocess.run([SCRIPT_PATH, "--profile", "unsupported"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "Error: Invalid profile" in result.stderr


def test_setup_docker_dry_run():
    """Verify --dry-run mode executes cleanly without modifying system files."""
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--user", "pi"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Mode: DRY RUN" in result.stdout
    assert "Profile: AIY | Target User: pi" in result.stdout
    assert "Dry-run complete. System was not modified." in result.stdout


def test_setup_docker_prewarm_dry_run():
    """Verify --prewarm flag triggers pre-warming command preview in dry run."""
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--prewarm"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Pre-warming dialogue audio cache..." in result.stdout
    assert "Would run: docker compose run --rm alsageist python3" in result.stdout
    assert "prewarm_cache.py --all" in result.stdout


def test_setup_docker_usb_profile_dry_run():
    """Verify USB audio profile flags in dry-run mode."""
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--profile", "usb"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Profile: USB" in result.stdout
    assert "Dry-run complete. System was not modified." in result.stdout


def test_setup_docker_uses_verified_model_downloader():
    """Models come from download_model.py (pinned SHA-256), and no installer is piped into a shell."""
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--user", "pi"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Downloading and verifying voice and speech recognition models" in result.stdout
    assert "en_GB-alan-medium.onnx" in result.stdout

    with open(SCRIPT_PATH, encoding="utf-8") as handle:
        source = handle.read()
    assert "| sh" not in source and "| run_root sh" not in source
    assert "curl -fSL" not in source


def test_setup_docker_help_lists_personality_option():
    result = subprocess.run([SCRIPT_PATH, "--help"], capture_output=True, text=True)
    assert "--personality <name>" in result.stdout
    assert "jinglebones" in result.stdout


def test_setup_docker_personality_is_written_to_env_in_dry_run():
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--personality", "jinglebones"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "Would generate .env file with PERSONALITY=jinglebones" in result.stdout


def test_setup_docker_personality_defaults_to_grimjaw():
    result = subprocess.run([SCRIPT_PATH, "--dry-run", "--non-interactive"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "Would generate .env file with PERSONALITY=grimjaw" in result.stdout


@pytest.mark.parametrize("name", ["nosuchperson", "../grimjaw", "Grimjaw", "grimjaw.override"])
def test_setup_docker_rejects_an_unknown_personality(name):
    result = subprocess.run(
        [SCRIPT_PATH, "--dry-run", "--non-interactive", "--personality", name], capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "Unknown personality" in result.stderr
    assert "grimjaw" in result.stderr and "jinglebones" in result.stderr


def test_setup_docker_personality_needs_a_value():
    result = subprocess.run([SCRIPT_PATH, "--personality"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "requires a value" in result.stderr


def _copy_install(tmp_path):
    """A throwaway install folder with the scripts and personalities, so the script writes its own .env."""
    import shutil
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    root = tmp_path / "install"
    shutil.copytree(os.path.join(repo, "scripts"), root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "data").mkdir()
    shutil.copytree(os.path.join(repo, "data", "personalities"), root / "data" / "personalities")
    return root


def test_setup_docker_dry_run_keeps_an_existing_env_but_reports_the_requested_personality(tmp_path):
    root = _copy_install(tmp_path)
    (root / ".env").write_text("PERSONALITY=grimjaw\nVOLUME=0.7\n", encoding="utf-8")
    result = subprocess.run(
        [str(root / "scripts" / "setup_docker.sh"), "--dry-run", "--non-interactive", "--personality", "jinglebones"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "Would set PERSONALITY=jinglebones in the existing" in result.stdout
    assert (root / ".env").read_text(encoding="utf-8") == "PERSONALITY=grimjaw\nVOLUME=0.7\n"  # a dry run changes nothing
