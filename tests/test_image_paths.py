from pathlib import Path

from src.config import PROJECT_ROOT
from src.utils.paths import existing_project_file, project_path_for_metadata, resolve_project_path


IMAGE_RELATIVE = Path("data/processed/attention_is_all_you_need/images/page_003_image_94.png")
IMAGE_FILE = PROJECT_ROOT / IMAGE_RELATIVE


def test_relative_and_legacy_windows_paths_resolve_to_project_image():
    legacy = r"C:\Users\utilisateur\Desktop\MaintiDoc\data\processed\attention_is_all_you_need\images\page_003_image_94.png"

    assert resolve_project_path(IMAGE_RELATIVE.as_posix()) == IMAGE_FILE.resolve()
    assert resolve_project_path(legacy) == IMAGE_FILE.resolve()
    assert existing_project_file(legacy) == IMAGE_FILE.resolve()


def test_docker_absolute_path_maps_to_project_data():
    docker_path = "/app/data/processed/attention_is_all_you_need/images/page_003_image_94.png"

    assert resolve_project_path(docker_path) == IMAGE_FILE.resolve()


def test_missing_image_is_not_returned_as_existing():
    assert existing_project_file("data/processed/not-present/missing.png") is None


def test_metadata_paths_are_project_relative_posix_paths():
    assert project_path_for_metadata(IMAGE_FILE) == IMAGE_RELATIVE.as_posix()
