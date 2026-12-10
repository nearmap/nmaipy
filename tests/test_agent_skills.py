"""The bundled Agent Skills stay loadable by the agents that read them.

Codex reads repository skills from .agents/skills, Gemini CLI from .gemini/skills or the .agents/skills alias, and
Claude Code from .claude/skills, where each skill is a copy of its .agents/skills directory, since Windows cannot create
a symlink without extra rights. Every one of them reads the SKILL.md frontmatter of the Agent Skills format
(agentskills.io), so the skills keep to that format.
"""

from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / ".agents" / "skills"
SKILL_DIRS = sorted(p for p in SKILLS_DIR.iterdir() if p.is_dir())
CLAUDE_SKILLS_DIR = REPO_ROOT / ".claude" / "skills"
# Frontmatter fields the Agent Skills format defines; tools differ in what else they accept.
SPEC_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def test_skills_exist() -> None:
    assert SKILL_DIRS, f"Expected at least one skill under {SKILLS_DIR}"


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda p: p.name)
def test_frontmatter_follows_the_agent_skills_format(skill_dir: Path) -> None:
    fields = _frontmatter(skill_dir / "SKILL.md")
    assert set(fields) <= SPEC_FIELDS, f"Fields outside the Agent Skills format: {set(fields) - SPEC_FIELDS}"
    assert fields.get("name") == skill_dir.name, "name should match the skill's directory"
    assert len(fields["name"]) <= 64, "name should be lowercase-hyphenated"
    assert NAME_PATTERN.fullmatch(fields["name"]), "name should be lowercase-hyphenated"
    assert 0 < len(fields.get("description", "")) <= 1024, "description should be 1-1024 characters"


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda p: p.name)
def test_claude_code_copy_matches_the_skill(skill_dir: Path) -> None:
    copy = CLAUDE_SKILLS_DIR / skill_dir.name
    links = sorted(p for p in (copy, *skill_dir.rglob("*"), *copy.rglob("*")) if p.is_symlink())
    assert not links, f"{links} should be files or directories, not symlinks, so that a Windows checkout gets them"
    assert copy.is_dir(), f"{copy} should be a copy of {skill_dir}"
    expected, actual = _tree_bytes(skill_dir), _tree_bytes(copy)
    differing = sorted(path for path in expected.keys() | actual.keys() if expected.get(path) != actual.get(path))
    assert not differing, (
        f"{copy} differs from {skill_dir} in {differing}. .agents/skills/{skill_dir.name} is canonical; "
        f"make any change there, then replace .claude/skills/{skill_dir.name} with a fresh copy of it"
    )


def test_claude_code_has_no_skill_without_a_canonical_copy() -> None:
    orphans = sorted(p.name for p in CLAUDE_SKILLS_DIR.iterdir() if p.is_dir() and not (SKILLS_DIR / p.name).is_dir())
    assert not orphans, f"{CLAUDE_SKILLS_DIR} holds {orphans} with no match under {SKILLS_DIR}, which is canonical"


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda p: p.name)
def test_referenced_files_exist(skill_dir: Path) -> None:
    text = (skill_dir / "SKILL.md").read_text()
    for relative in sorted(set(re.findall(r"`(references/[\w./-]+\.md)`", text))):
        assert (skill_dir / relative).is_file(), f"SKILL.md refers to {relative}, which doesn't exist"


def _frontmatter(skill_md: Path) -> dict:
    """The top-level ``key: value`` lines between the opening ``---`` and the next."""
    lines = skill_md.read_text().splitlines()
    assert lines[0] == "---", f"{skill_md} should open with a '---' frontmatter line"
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        if line and not line.startswith((" ", "\t")):
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return fields


def _tree_bytes(root: Path) -> dict[Path, bytes]:
    """The bytes of each file under ``root`` by relative path, skipping any path with a part that starts with '.'."""
    relative_paths = (p.relative_to(root) for p in root.rglob("*") if p.is_file())
    return {r: (root / r).read_bytes() for r in relative_paths if not any(part.startswith(".") for part in r.parts)}
