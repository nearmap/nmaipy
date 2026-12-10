"""The bundled Agent Skills stay loadable by the agents that read them.

Codex reads repository skills from .agents/skills, Gemini CLI from .gemini/skills or the .agents/skills alias, and
Claude Code from .claude/skills. Windows cannot create a symlink without extra rights, so each skill there holds only
a SKILL.md: the .agents/skills one with its references/ paths pointed at the .agents/skills directory. Every one of
them reads the SKILL.md frontmatter of the Agent Skills format (agentskills.io), so the skills keep to that format.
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
def test_claude_code_skill_matches_the_skill(skill_dir: Path) -> None:
    claude_dir = CLAUDE_SKILLS_DIR / skill_dir.name
    links = sorted(p for p in (claude_dir, *skill_dir.rglob("*"), *claude_dir.rglob("*")) if p.is_symlink())
    assert not links, f"{links} should be files or directories, not symlinks, so that a Windows checkout gets them"
    assert claude_dir.is_dir(), f"{claude_dir} should hold the SKILL.md of {skill_dir}"
    references = f"../../../.agents/skills/{skill_dir.name}/references/"
    regenerate = (
        f".agents/skills/{skill_dir.name} is canonical; regenerate .claude/skills/{skill_dir.name}/SKILL.md from its "
        f"SKILL.md, pointing references/ paths at {references}"
    )
    relative_paths = (p.relative_to(claude_dir) for p in claude_dir.rglob("*") if p.is_file())
    files = sorted(r for r in relative_paths if not any(part.startswith(".") for part in r.parts))
    assert files == [Path("SKILL.md")], f"{claude_dir} holds {files}, not only SKILL.md. {regenerate}"
    expected = (skill_dir / "SKILL.md").read_text().replace("`references/", f"`{references}")
    text = (claude_dir / "SKILL.md").read_text()
    assert text == expected, f"{claude_dir / 'SKILL.md'} differs from {skill_dir / 'SKILL.md'}. {regenerate}"
    for relative in sorted(set(re.findall(r"`(\.\./\.\./\.\./\.agents/[\w./-]+\.md)`", text))):
        assert (claude_dir / relative).is_file(), f"{claude_dir / 'SKILL.md'} refers to {relative}, which doesn't exist"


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
