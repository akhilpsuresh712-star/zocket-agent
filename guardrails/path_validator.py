from pathlib import Path

from schemas import TechDoc


def validate_paths(tech_doc: TechDoc, repo_path: Path) -> list[str]:
    missing: list[str] = []
    for file_path in tech_doc.affected_files:
        candidate = (repo_path / file_path).resolve()
        if not candidate.exists() or not str(candidate).startswith(str(repo_path.resolve())):
            missing.append(file_path)
    return missing
