"""Skills: progressive disclosure + on-demand loading + provenance.

Adame treats a skill as a folder bundle (SKILL.md with YAML frontmatter +
optional scripts/references/templates). Skill *names and one-line descriptions*
are surfaced into the system prompt as a lightweight catalog (cheap), and the
full SKILL.md body + bundled resources are only loaded into context when the
agent invokes the skill. This is how the agent gains domain competence on demand
instead of paying the full token cost up front.

This module provides discovery, frontmatter parsing, the catalog text, on-demand
loading (with runnable script paths), and provenance tracking for agent-created
skills.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

PROVENANCE_FILE = ".adame-skill.json"
MAX_BUNDLED_FILES = 50
DEFAULT_CATALOG_CHAR_LIMIT = 3_000


def safe_skill_name(name: str) -> str:
    """Return the filesystem-safe skill folder/command name used for user skills."""
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in name.strip())
    return cleaned.strip("-_")[:80] or "skill"


def _quote_frontmatter_value(value: str) -> str:
    return json.dumps(value.strip())


def bundled_root() -> Path:
    # Packaged app: the Electron bridge passes the bundled-skills location
    # (Resources/skills) via this env var, because a frozen PyInstaller binary
    # can't recover the repo layout from __file__ (parents[2] would point inside
    # the bundle, not at a real skills/ dir). Dev leaves it unset.
    env_root = os.environ.get("ADAME_BUNDLED_SKILLS_DIR")
    if env_root:
        return Path(env_root)
    # Dev: backend/adame_backend/skills.py -> parents[2] == repo root
    return Path(__file__).resolve().parents[2] / "skills"


def user_skills_root(data_dir: str | None) -> Path:
    return Path(data_dir or ".").resolve() / "skills"


@dataclass
class SkillManifest:
    name: str
    description: str
    skill_md: Path
    directory: Path
    source: str  # 'user' | 'agent' | 'bundled'
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "path": str(self.skill_md),
            "directory": str(self.directory),
            "updatedAt": self.updated_at,
        }


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Minimal YAML-frontmatter parser: returns (top-level key->value, body).

    Only top-level `key: value` lines are read (enough for name/description);
    nested/indented lines are ignored. Avoids a hard YAML dependency.
    """
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    block = text[3:end].strip("\n")
    body = text[end + 4 :].lstrip("\n")
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if not line or line[0].isspace():
            continue  # skip nested entries
        match = re.match(r"^([A-Za-z][\w-]*):\s*(.*)$", line)
        if match:
            key, value = match.group(1), match.group(2).strip()
            value = value.strip().strip('"').strip("'")
            meta[key.lower()] = value
    return meta, body


def _provenance_source(directory: Path, default: str) -> str:
    provenance = directory / PROVENANCE_FILE
    if provenance.is_file():
        try:
            data = json.loads(provenance.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("createdBy") == "agent":
                return "agent"
        except (json.JSONDecodeError, OSError):
            return default
    return default


def write_provenance(directory: Path, created_by: str = "agent") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"createdBy": created_by, "updatedAt": time.time()}
    (directory / PROVENANCE_FILE).write_text(json.dumps(payload), encoding="utf-8")


def _skill_updated_at(skill_md: Path) -> float:
    try:
        return skill_md.stat().st_mtime
    except OSError:
        return 0.0


def _manifest_from(skill_md: Path, default_source: str) -> SkillManifest | None:
    try:
        text = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    meta, _body = parse_frontmatter(text)
    directory = skill_md.parent
    name = meta.get("name") or directory.name
    source = _provenance_source(directory, default_source)
    return SkillManifest(
        name=name,
        description=meta.get("description", ""),
        skill_md=skill_md,
        directory=directory,
        source=source,
        updated_at=_skill_updated_at(skill_md),
    )


def discover_skills(data_dir: str | None) -> list[SkillManifest]:
    """All skills, user/agent first, deduped by name (user beats bundled)."""
    roots = [(user_skills_root(data_dir), "user"), (bundled_root(), "bundled")]
    skills: list[SkillManifest] = []
    seen: set[str] = set()
    for root, default_source in roots:
        if not root.is_dir():
            continue
        for skill_md in sorted(root.rglob("SKILL.md")):
            manifest = _manifest_from(skill_md, default_source)
            if manifest is None:
                continue
            key = manifest.name.lower()
            if key in seen:
                continue
            seen.add(key)
            skills.append(manifest)
    # Order: agent-created, then user, then bundled.
    rank = {"agent": 0, "user": 1, "bundled": 2}
    skills.sort(key=lambda skill: (rank.get(skill.source, 3), skill.name.lower()))
    return skills


def discover_skills_for_config_raw(data_dir: str | None) -> list[SkillManifest]:
    """All Configure-screen skills, without user-vs-bundled name deduping.

    Runtime skill discovery intentionally lets user skills shadow bundled skills in
    the agent catalog. The Configure UI is different: it needs to show the
    default/bundled inventory even when a user skill with the same frontmatter
    name exists. Otherwise the "Default Skills" section can appear empty in an
    app profile that already has copied or customized skills under data_dir.
    """
    roots = [(user_skills_root(data_dir), "user"), (bundled_root(), "bundled")]
    skills: list[SkillManifest] = []
    for root, default_source in roots:
        if not root.is_dir():
            continue
        for skill_md in sorted(root.rglob("SKILL.md")):
            manifest = _manifest_from(skill_md, default_source)
            if manifest is not None:
                skills.append(manifest)
    rank = {"agent": 0, "user": 1, "bundled": 2}
    skills.sort(key=lambda skill: (rank.get(skill.source, 3), skill.name.lower(), str(skill.directory)))
    return skills


def find_skill(data_dir: str | None, name: str) -> SkillManifest | None:
    target = name.strip().lower()
    matches = [
        _apply_skill_override(data_dir, skill)
        for skill in discover_skills(data_dir)
        if _skill_enabled(data_dir, skill) and (skill.name.lower() == target or skill.directory.name.lower() == target)
    ]
    return matches[0] if matches else None


def discover_enabled_skills(data_dir: str | None) -> list[SkillManifest]:
    """Skills available to the agent after Configure-screen enablement."""
    return [_apply_skill_override(data_dir, skill) for skill in discover_skills(data_dir) if _skill_enabled(data_dir, skill)]


def bundled_files(directory: Path) -> list[dict[str, str]]:
    """Non-SKILL.md resources (scripts/references/templates) with absolute paths."""
    files: list[dict[str, str]] = []
    if not directory.is_dir():
        return files
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "SKILL.md" or path.name == PROVENANCE_FILE:
            continue
        files.append({"name": str(path.relative_to(directory)), "path": str(path)})
        if len(files) >= MAX_BUNDLED_FILES:
            break
    return files


def build_catalog(skills: list[SkillManifest], char_limit: int = DEFAULT_CATALOG_CHAR_LIMIT) -> str:
    if not skills or char_limit <= 0:
        return ""
    header = (
        "Available skills (domain playbooks). When a task matches one, call "
        "skill_use with its name to load the full instructions and any bundled scripts:"
    )
    lines: list[str] = [header]
    used = len(header)
    shown = 0
    for skill in skills:
        description = (skill.description or "").strip().replace("\n", " ")
        if len(description) > 120:
            description = description[:117] + "..."
        line = f"- {skill.name}: {description}" if description else f"- {skill.name}"
        if used + len(line) + 1 > char_limit:
            break
        lines.append(line)
        used += len(line) + 1
        shown += 1
    remaining = len(skills) - shown
    if remaining > 0:
        lines.append(f"- ...and {remaining} more (call skills_list to browse).")
    return "\n".join(lines)

SKILLS_CONFIG_FILE = "skills_config.json"
SKILL_OVERRIDES_DIR = "skill_overrides"


def skill_overrides_root(data_dir: str | None) -> Path:
    return Path(data_dir or ".").resolve() / SKILL_OVERRIDES_DIR


def _skills_config_path(data_dir: str | None) -> Path:
    return Path(data_dir or ".").resolve() / SKILLS_CONFIG_FILE


def _load_skills_config(data_dir: str | None) -> dict[str, object]:
    path = _skills_config_path(data_dir)
    if not path.is_file():
        return {"enabled": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"enabled": {}}
    return data if isinstance(data, dict) else {"enabled": {}}


def _save_skills_config(data_dir: str | None, data: dict[str, object]) -> None:
    path = _skills_config_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _skill_id(skill: SkillManifest) -> str:
    return f"{skill.source}:{skill.name}"


def _config_source(skill: SkillManifest) -> str:
    return "default" if skill.source == "bundled" else skill.source


def _skill_enabled(data_dir: str | None, skill: SkillManifest) -> bool:
    config = _load_skills_config(data_dir)
    enabled = config.get("enabled") if isinstance(config.get("enabled"), dict) else {}
    return bool(enabled.get(_skill_id(skill), True)) if isinstance(enabled, dict) else True


def _apply_skill_override(data_dir: str | None, skill: SkillManifest) -> SkillManifest:
    if skill.source != "bundled":
        return skill
    override = skill_overrides_root(data_dir) / skill.directory.name / "SKILL.md"
    if not override.is_file():
        return skill
    # Keep the bundled directory for resource lookup while reading instructions
    # from the user override file.
    return SkillManifest(
        name=skill.name,
        description=skill.description,
        skill_md=override,
        directory=skill.directory,
        source=skill.source,
    )


def _read_skill_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def discover_skills_for_config(data_dir: str | None) -> list[dict[str, object]]:
    """Return skills for the Configure screen, including full SKILL.md text.

    User/agent skills are shown as custom skills. Bundled skills are shown as
    default skills and may have user override files under data_dir/skill_overrides.
    Enablement is intentionally separate from source content.
    """
    config = _load_skills_config(data_dir)
    enabled = config.get("enabled") if isinstance(config.get("enabled"), dict) else {}
    items: list[dict[str, object]] = []

    for skill in discover_skills_for_config_raw(data_dir):
        if skill.source == "bundled":
            override = skill_overrides_root(data_dir) / skill.directory.name / "SKILL.md"
            content_path = override if override.is_file() else skill.skill_md
            overridden = override.is_file()
        else:
            content_path = skill.skill_md
            overridden = False
        sid = _skill_id(skill)
        items.append(
            {
                "id": sid,
                "name": skill.name,
                "description": skill.description,
                "source": _config_source(skill),
                "enabled": bool(enabled.get(sid, True)) if isinstance(enabled, dict) else True,
                "content": _read_skill_text(content_path),
                "overridden": overridden,
                "updatedAt": _skill_updated_at(content_path),
            }
        )
    return items




def _skill_exists(data_dir: str | None, skill_name: str, directory_name: str | None = None) -> bool:
    targets = {skill_name.lower()}
    if directory_name:
        targets.add(directory_name.lower())
    for skill in discover_skills_for_config_raw(data_dir):
        if skill.name.lower() in targets or skill.directory.name.lower() in targets:
            return True
    return False


def _item_for_created_skill(data_dir: str | None, created_id: str) -> dict[str, object]:
    for item in discover_skills_for_config(data_dir):
        if item.get("id") == created_id:
            return item
    raise KeyError(f"Skill not found after create: {created_id}")

def create_skill_config(data_dir: str | None, name: object, description: object = "") -> dict[str, object]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Skill name is required")
    if description is not None and not isinstance(description, str):
        raise ValueError("Skill description must be a string")

    skill_name = safe_skill_name(name)
    skill_description = (description or "").strip()
    root = user_skills_root(data_dir)
    skill_dir = root / skill_name
    skill_md = skill_dir / "SKILL.md"

    if skill_md.exists() or skill_dir.exists() or _skill_exists(data_dir, skill_name):
        raise ValueError(f"Skill already exists: {skill_name}")

    content = "\n".join(
        [
            "---",
            f"name: {_quote_frontmatter_value(skill_name)}",
            f"description: {_quote_frontmatter_value(skill_description)}",
            "---",
            "",
            f"# {skill_name}",
            "",
            "Describe when and how Adame should use this skill.",
        ]
    )
    skill_dir.mkdir(parents=True, exist_ok=False)
    skill_md.write_text(content, encoding="utf-8")
    write_provenance(skill_dir, created_by="user")

    return _item_for_created_skill(data_dir, f"user:{skill_name}")


def import_skill_config(data_dir: str | None, source_path: object) -> dict[str, object]:
    if not isinstance(source_path, str) or not source_path.strip():
        raise ValueError("Skill path is required")

    source = Path(source_path).expanduser().resolve()
    if source.is_file():
        if source.name != "SKILL.md":
            raise ValueError("Choose a skill folder or SKILL.md file")
        source_dir = source.parent
        source_md = source
    else:
        source_dir = source
        source_md = source_dir / "SKILL.md"
    if not source_dir.is_dir() or not source_md.is_file():
        raise ValueError("Selected folder does not contain SKILL.md")

    manifest = _manifest_from(source_md, "user")
    skill_name = safe_skill_name(manifest.name if manifest else source_dir.name)
    root = user_skills_root(data_dir)
    target_dir = root / skill_name
    manifest_name = manifest.name if manifest else source_dir.name
    if target_dir.exists() or _skill_exists(data_dir, skill_name, source_dir.name) or _skill_exists(data_dir, manifest_name):
        raise ValueError(f"Skill already exists: {skill_name}")

    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target_dir, ignore=shutil.ignore_patterns(".git", "__pycache__", ".DS_Store"))
    write_provenance(target_dir, created_by="user")

    imported = _manifest_from(target_dir / "SKILL.md", "user")
    imported_name = imported.name if imported else skill_name
    return _item_for_created_skill(data_dir, f"user:{imported_name}")


def find_skill_for_config(data_dir: str | None, skill_id: str) -> SkillManifest | None:
    if ":" in skill_id:
        source, name = skill_id.split(":", 1)
    else:
        source, name = "", skill_id
    for skill in discover_skills_for_config_raw(data_dir):
        if skill.name == name and (not source or skill.source == source or (source == "default" and skill.source == "bundled")):
            return skill
    return None


def delete_skill_config(data_dir: str | None, skill_id: str) -> dict[str, object]:
    skill = find_skill_for_config(data_dir, skill_id)
    if skill is None:
        raise KeyError(f"Skill not found: {skill_id}")
    if skill.source == "bundled":
        raise ValueError("Default skills cannot be removed")

    skill_dir = skill.directory.resolve()
    root = user_skills_root(data_dir).resolve()
    try:
        skill_dir.relative_to(root)
    except ValueError as exc:
        raise ValueError("Only custom skills can be removed") from exc

    shutil.rmtree(skill_dir)

    config = _load_skills_config(data_dir)
    enabled_map = config.get("enabled") if isinstance(config.get("enabled"), dict) else {}
    if isinstance(enabled_map, dict):
        enabled_map.pop(_skill_id(skill), None)
        config["enabled"] = enabled_map
        _save_skills_config(data_dir, config)
    return {"deleted": True, "id": _skill_id(skill)}


def update_skill_config(data_dir: str | None, skill_id: str, enabled: object = None, content: object = None) -> dict[str, object]:
    skill = find_skill_for_config(data_dir, skill_id)
    if skill is None:
        raise KeyError(f"Skill not found: {skill_id}")
    config = _load_skills_config(data_dir)
    enabled_map = config.get("enabled") if isinstance(config.get("enabled"), dict) else {}
    if not isinstance(enabled_map, dict):
        enabled_map = {}
    if enabled is not None:
        enabled_map[_skill_id(skill)] = bool(enabled)
        config["enabled"] = enabled_map
        _save_skills_config(data_dir, config)
    if isinstance(content, str):
        if skill.source == "bundled":
            target_dir = skill_overrides_root(data_dir) / skill.directory.name
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "SKILL.md").write_text(content, encoding="utf-8")
        else:
            skill.skill_md.write_text(content, encoding="utf-8")
    for item in discover_skills_for_config(data_dir):
        if item.get("id") == _skill_id(skill):
            return item
    raise KeyError(f"Skill not found after update: {skill_id}")


def restore_default_skill(data_dir: str | None, skill_id: str) -> dict[str, object]:
    skill = find_skill_for_config(data_dir, skill_id)
    if skill is None or skill.source != "bundled":
        raise KeyError(f"Default skill not found: {skill_id}")
    override = skill_overrides_root(data_dir) / skill.directory.name / "SKILL.md"
    try:
        override.unlink()
    except FileNotFoundError:
        pass
    for item in discover_skills_for_config(data_dir):
        if item.get("id") == _skill_id(skill):
            return item
    raise KeyError(f"Skill not found after restore: {skill_id}")
