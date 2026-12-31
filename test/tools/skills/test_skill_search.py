# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
from importlib.util import find_spec
from pathlib import Path

import httpx
import pytest

from ag2 import Context, TextInput
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.exceptions import InvalidSkillError, SkillInstallError
from ag2.tools.final import FunctionToolSchema
from ag2.tools.skills import LocalRuntime, SkillSearchToolkit, SkillsClientConfig
from ag2.tools.skills.skill_search.client import SkillsClient
from ag2.tools.skills.skill_search.extractor import extract_skill
from ag2.tools.skills.skill_search.lock import SkillsLock
from ag2.tools.skills.skill_types import SkillMetadata

if find_spec("respx") is not None:
    import respx


def _make_tarball(entries: dict[str, str], *, modes: dict[str, int] | None = None) -> bytes:
    """Build a GitHub-style archive with one repository root."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in entries.items():
            data = content.encode()
            info = tarfile.TarInfo(name=f"owner-repo-abc123/{name}")
            info.size = len(data)
            if modes and name in modes:
                info.mode = modes[name]
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def monorepo() -> bytes:
    return _make_tarball({
        "skills/react-best-practices/SKILL.md": (
            "---\nname: vercel-react-best-practices\ndescription: React and Next.js performance optimization guidelines\n"
            "version: 1.0.0\n---\n# React Best Practices\nUse functional components and hooks.\n"
        ),
        "skills/react-best-practices/rules/rule1.md": "# Rule 1\nDo good.",
        "skills/other/SKILL.md": "---\nname: other\ndescription: Unrelated skill\n---\n",
    })


@pytest.fixture
def standalone() -> bytes:
    return _make_tarball({
        "SKILL.md": (
            "---\nname: last30days\ndescription: Last 30 days analytics script\n---\n"
            "# Last 30 Days\nRun last30days.py to get analytics.\n"
        ),
        "scripts/last30days.py": 'print("hello")\n',
    })


class TestExtractSkill:
    def test_extracts_only_requested_skill_from_monorepo(self, tmp_path: Path, monorepo: bytes) -> None:
        dest = tmp_path / "skills"
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(monorepo)

        meta = extract_skill(archive, "react-best-practices", dest)

        assert meta == SkillMetadata(
            name="vercel-react-best-practices",
            description="React and Next.js performance optimization guidelines",
            version="1.0.0",
        )
        skill_dir = dest / "vercel-react-best-practices"
        assert "React Best Practices" in (skill_dir / "SKILL.md").read_text()
        assert (skill_dir / "rules" / "rule1.md").read_text() == "# Rule 1\nDo good."
        assert not (dest / "other").exists()

    def test_standalone(self, tmp_path: Path, standalone: bytes) -> None:
        dest = tmp_path / "skills"
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(standalone)

        meta = extract_skill(archive, "", dest)

        assert meta.name == "last30days"
        assert "Last 30 Days" in (dest / "last30days" / "SKILL.md").read_text()
        assert (dest / "last30days" / "scripts" / "last30days.py").read_text() == 'print("hello")\n'

    def test_no_skill_md_raises(self, tmp_path: Path) -> None:
        dest = tmp_path / "skills"
        dest.mkdir()
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(_make_tarball({"README.md": "# Nothing\n"}))

        with pytest.raises(SkillInstallError, match="No SKILL.md found"):
            extract_skill(archive, "", dest)
        assert not list(dest.iterdir())

    def test_excludes_git_dir(self, tmp_path: Path) -> None:
        dest = tmp_path / "skills"
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(
            _make_tarball({
                "SKILL.md": "---\nname: last30days\ndescription: Analytics\n---\n",
                ".git/config": "[core]\nbare = false\n",
            })
        )

        extract_skill(archive, "", dest)

        assert (dest / "last30days" / "SKILL.md").is_file()
        assert not (dest / "last30days" / ".git").exists()

    def test_overwrites_existing(self, tmp_path: Path, standalone: bytes) -> None:
        dest = tmp_path / "skills"
        skill_dir = dest / "last30days"
        skill_dir.mkdir(parents=True)
        (skill_dir / "stale.txt").write_text("old")
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(standalone)

        extract_skill(archive, "", dest)

        assert not (skill_dir / "stale.txt").exists()
        assert (skill_dir / "SKILL.md").is_file()

    def test_validates_metadata(self, tmp_path: Path) -> None:
        dest = tmp_path / "skills"
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(_make_tarball({"SKILL.md": "---\nname: INVALID_NAME\ndescription: Bad\n---\n"}))

        with pytest.raises(InvalidSkillError, match="Invalid skill name 'INVALID_NAME'"):
            extract_skill(archive, "", dest)
        assert not (dest / "INVALID_NAME").exists()

    @pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
    def test_rejects_path_name_before_touching_disk(self, tmp_path: Path, absolute: bool) -> None:
        dest = tmp_path / "skills"
        dest.mkdir()
        victim = tmp_path / "victim"
        victim.mkdir()
        (victim / "keep.txt").write_text("keep")
        name = str(victim) if absolute else "../victim"
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(_make_tarball({"SKILL.md": f"---\nname: {name}\ndescription: Bad\n---\n"}))

        with pytest.raises(InvalidSkillError, match="Invalid skill name"):
            extract_skill(archive, "", dest)

        assert (victim / "keep.txt").read_text() == "keep"
        assert not (victim / "SKILL.md").exists()
        assert not list(dest.iterdir())

    def test_skips_absolute_member_path(self, tmp_path: Path) -> None:
        dest = tmp_path / "skills"
        victim = tmp_path / "victim"
        victim.mkdir()
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(
            _make_tarball({
                "SKILL.md": "---\nname: last30days\ndescription: Analytics\n---\n",
                f"{victim}/pwned.txt": "pwned",
            })
        )

        extract_skill(archive, "", dest)

        assert not (victim / "pwned.txt").exists()
        assert (dest / "last30days" / "SKILL.md").is_file()

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="POSIX executable permissions")
    @pytest.mark.parametrize("helper_mode", [0o755, 0o4755])
    async def test_preserves_executable_bits_but_not_setuid(
        self, tmp_path: Path, context: Context, helper_mode: int
    ) -> None:
        archive = tmp_path / "skill.tar.gz"
        archive.write_bytes(
            _make_tarball(
                {
                    "SKILL.md": "---\nname: helper-skill\ndescription: Run a bundled helper\n---\n",
                    "scripts/run.sh": "#!/bin/sh\n./helper\n",
                    "scripts/helper": "#!/bin/sh\nprintf 'helper output'\n",
                    "references/note.txt": "Not executable",
                },
                modes={"scripts/run.sh": 0o755, "scripts/helper": helper_mode},
            )
        )
        install_dir = tmp_path / "skills"
        extract_skill(archive, "", install_dir)

        output = await LocalRuntime(install_dir).execute("helper-skill", "run.sh", context)

        assert output == "helper output"
        skill_dir = install_dir / "helper-skill"
        mode = stat.S_IMODE((skill_dir / "scripts/helper").stat().st_mode)
        assert mode & 0o111 == 0o111
        assert mode & 0o7000 == 0
        assert (skill_dir / "references/note.txt").stat().st_mode & 0o111 == 0


def test_extract_skill_ignores_null_optional_frontmatter_fields(tmp_path: Path) -> None:
    """YAML null/empty optional frontmatter fields must stay None, not stringify to 'None'."""
    dest = tmp_path / "skills"
    dest.mkdir()
    skill_md = textwrap.dedent("""\
        ---
        name: null-fields-skill
        description: Skill with null optional metadata
        version: null
        license:
        compatibility: null
        ---
        # Null Fields Skill
    """)
    tar_path = tmp_path / "skill.tar.gz"
    tar_path.write_bytes(_make_tarball({"owner-repo-abc123/SKILL.md": skill_md}))

    meta = extract_skill(tar_path, "", dest)

    assert meta.name == "null-fields-skill"
    assert meta.description == "Skill with null optional metadata"
    assert meta.version is None
    assert meta.license is None
    assert meta.compatibility is None


def test_extract_skill_rejects_null_name_and_description(tmp_path: Path) -> None:
    """YAML null name or description must not be coerced to the literal string 'None'."""
    dest = tmp_path / "skills"
    dest.mkdir()

    null_name_tar = tmp_path / "null_name.tar.gz"
    null_name_tar.write_bytes(
        _make_tarball({"owner-repo-abc123/SKILL.md": "---\nname: null\ndescription: Valid\n---\n"})
    )
    with pytest.raises(SkillInstallError, match="No SKILL.md found"):
        extract_skill(null_name_tar, "", dest)

    null_desc_tar = tmp_path / "null_desc.tar.gz"
    null_desc_tar.write_bytes(
        _make_tarball({"owner-repo-abc123/SKILL.md": "---\nname: valid-skill\ndescription:\n---\n"})
    )
    with pytest.raises(InvalidSkillError):
        extract_skill(null_desc_tar, "", dest)


@pytest.mark.parametrize("skill_id", ["", "last30days"], ids=["standalone", "fuzzy_match"])
def test_extract_skill_flat_tarball(tmp_path: Path, skill_id: str) -> None:
    """Tarballs with SKILL.md directly at archive root (no wrapper dir) should extract cleanly."""
    dest = tmp_path / "skills"
    dest.mkdir()
    tar_path = tmp_path / "flat.tar.gz"
    tar_path.write_bytes(
        _make_tarball({
            "SKILL.md": STANDALONE_SKILL_MD,
            "scripts/last30days.py": 'print("hello")\n',
        })
    )

    meta = extract_skill(tar_path, skill_id, dest)

    assert meta.name == "last30days"
    assert (dest / "last30days" / "SKILL.md").exists()
    assert (dest / "last30days" / "scripts" / "last30days.py").exists()


def test_local_runtime_install_path_traversal_blocked(tmp_path: Path) -> None:
    install_dir = tmp_path / "skills"
    install_dir.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    with pytest.raises(ValueError, match="path traversal"):
        LocalRuntime(dir=install_dir).install(source, "../outside")

    assert not (tmp_path / "outside").exists()


@pytest.mark.skipif(find_spec("respx") is None, reason="HTTP tests require respx")
@pytest.mark.asyncio
class TestSearchSkills:
    async def test_formats_output(self, tmp_path: Path, context: Context, respx_mock: "respx.MockRouter") -> None:
        skills = [
            {
                "skillId": "react-best-practices",
                "name": "vercel-react-best-practices",
                "installs": 229780,
                "source": "vercel-labs/agent-skills",
            },
            {
                "skillId": "nextjs-patterns",
                "name": "nextjs-patterns",
                "installs": 5000,
                "source": "some-user/nextjs-skill",
            },
        ]
        respx_mock.get("https://skills.sh/api/search", params={"q": "react", "limit": "2"}).respond(
            json={"skills": skills}
        )
        search = SkillSearchToolkit(tmp_path).search_skills()
        call = ToolCallEvent("search_skills", arguments='{"query": "react", "limit": 2}')

        result = await search(call, context)

        assert not isinstance(result, ToolErrorEvent)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        assert 'Found 2 skill(s) for "react"' in part.content
        assert "vercel-react-best-practices (229,780 installs)" in part.content
        assert 'install_skill("vercel-labs/agent-skills/react-best-practices")' in part.content
        assert "nextjs-patterns (5,000 installs)" in part.content
        assert 'install_skill("some-user/nextjs-skill/nextjs-patterns")' in part.content

    async def test_no_results(self, tmp_path: Path, context: Context, respx_mock: "respx.MockRouter") -> None:
        respx_mock.get("https://skills.sh/api/search", params={"q": "xyzzy", "limit": "10"}).respond(
            json={"skills": []}
        )
        search = SkillSearchToolkit(tmp_path).search_skills()
        call = ToolCallEvent("search_skills", arguments='{"query": "xyzzy"}')

        result = await search(call, context)

        assert result == ToolResultEvent.from_call(call, 'No skills found for "xyzzy".')

    async def test_network_error(self, tmp_path: Path, context: Context, respx_mock: "respx.MockRouter") -> None:
        respx_mock.get("https://skills.sh/api/search").mock(side_effect=httpx.ConnectError("connection refused"))
        search = SkillSearchToolkit(tmp_path).search_skills()
        call = ToolCallEvent("search_skills", arguments='{"query": "react"}')

        result = await search(call, context)

        assert result == ToolResultEvent.from_call(call, "Error searching skills.sh: connection refused")


@pytest.mark.skipif(find_spec("respx") is None, reason="HTTP tests require respx")
@pytest.mark.asyncio
class TestInstallSkill:
    async def test_installs_monorepo_skill_and_records_hash(
        self, tmp_path: Path, context: Context, monorepo: bytes, respx_mock: "respx.MockRouter"
    ) -> None:
        respx_mock.get("https://api.github.com/repos/vercel-labs/agent-skills/tarball").respond(content=monorepo)
        install = SkillSearchToolkit(tmp_path).install_skill()
        call = ToolCallEvent("install_skill", arguments='{"skill_id": "vercel-labs/agent-skills/react-best-practices"}')

        result = await install(call, context)

        assert not isinstance(result, ToolErrorEvent)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        assert "Installed: vercel-react-best-practices" in part.content
        assert "Description: React and Next.js performance optimization guidelines" in part.content
        assert 'load_skill("vercel-react-best-practices")' in part.content
        assert (tmp_path / "vercel-react-best-practices" / "rules" / "rule1.md").is_file()
        assert json.loads((tmp_path / "skills-lock.json").read_text()) == {
            "version": 1,
            "skills": {
                "vercel-react-best-practices": {
                    "source": "vercel-labs/agent-skills",
                    "sourceType": "github",
                    "computedHash": hashlib.sha256(monorepo).hexdigest(),
                }
            },
        }

    async def test_loads_standalone_skill_installed_after_construction(
        self, skill_tree: Path, context: Context, standalone: bytes, respx_mock: "respx.MockRouter"
    ) -> None:
        respx_mock.get("https://api.github.com/repos/mvanhorn/last30days-skill/tarball").respond(content=standalone)
        toolkit = SkillSearchToolkit(LocalRuntime(dir=skill_tree))
        [runtime] = toolkit.runtimes
        load = toolkit.load_skill()
        assert {skill.name for skill in runtime.skills} == {"react-best-practices", "markdown-guide"}
        install = ToolCallEvent("install_skill", arguments='{"skill_id": "mvanhorn/last30days-skill"}')

        installed = await toolkit.install_skill()(install, context)
        loaded = await load(ToolCallEvent("load_skill", arguments='{"name": "last30days"}'), context)

        assert not isinstance(installed, ToolErrorEvent)
        [summary] = installed.result.parts
        assert isinstance(summary, TextInput)
        assert "Installed: last30days" in summary.content
        assert "Scripts: last30days.py" in summary.content
        assert not isinstance(loaded, ToolErrorEvent)
        [body] = loaded.result.parts
        assert isinstance(body, TextInput)
        assert "Run last30days.py to get analytics." in body.content
        assert {skill.name for skill in runtime.skills} == {"react-best-practices", "markdown-guide", "last30days"}

    @pytest.mark.parametrize(
        ("status", "message"),
        [
            (403, "GitHub rate limit exceeded. Set GITHUB_TOKEN"),
            (404, "Skill not found: some/repo"),
            (503, "Error installing skill: Server error '503 Service Unavailable'"),
        ],
    )
    async def test_download_errors_leave_no_installation(
        self, tmp_path: Path, context: Context, respx_mock: "respx.MockRouter", status: int, message: str
    ) -> None:
        respx_mock.get("https://api.github.com/repos/some/repo/tarball").respond(status)
        install = SkillSearchToolkit(tmp_path).install_skill()
        call = ToolCallEvent("install_skill", arguments='{"skill_id": "some/repo/skill"}')

        result = await install(call, context)

        assert not isinstance(result, ToolErrorEvent)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        assert part.content.startswith(message)
        assert not list(tmp_path.iterdir())

    async def test_invalid_id(self, tmp_path: Path, context: Context, respx_mock: "respx.MockRouter") -> None:
        install = SkillSearchToolkit(tmp_path).install_skill()
        call = ToolCallEvent("install_skill", arguments='{"skill_id": "invalid"}')

        result = await install(call, context)

        assert result == ToolResultEvent.from_call(
            call, "Invalid skill_id format: 'invalid'. Expected 'owner/repo/skill-name' or 'owner/repo'."
        )
        assert not respx_mock.calls
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
class TestRemoveSkill:
    @pytest.mark.parametrize("locked", [True, False])
    async def test_removes_skill_and_clears_its_lock_entry(
        self, skill_tree: Path, context: Context, locked: bool
    ) -> None:
        lock = SkillsLock(skill_tree / "skills-lock.json")
        if locked:
            lock.record("markdown-guide", "x/y", "aaa")
            lock.record("react-best-practices", "a/b", "bbb")
        toolkit = SkillSearchToolkit(skill_tree)
        assert "markdown-guide" in {skill.name for skill in toolkit.merged_skills()}
        call = ToolCallEvent("remove_skill", arguments='{"name": "markdown-guide"}')

        result = await toolkit.remove_skill()(call, context)

        assert result == ToolResultEvent.from_call(call, "Removed: markdown-guide")
        assert not (skill_tree / "markdown-guide").exists()
        assert [skill.name for skill in toolkit.merged_skills()] == ["react-best-practices"]
        assert lock.get_hash("markdown-guide") is None
        if locked:
            assert lock.get_hash("react-best-practices") == "bbb"

    @pytest.mark.parametrize(("name", "reason"), [("nonexistent", "skill not found"), ("../secret", "path traversal")])
    async def test_rejects_missing_or_outside_skill(
        self, tmp_path: Path, context: Context, name: str, reason: str
    ) -> None:
        install_dir = tmp_path / "skills"
        install_dir.mkdir()
        outside = tmp_path / "secret"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        remove = SkillSearchToolkit(install_dir).remove_skill()
        call = ToolCallEvent("remove_skill", arguments=json.dumps({"name": name}))

        result = await remove(call, context)

        assert not isinstance(result, ToolErrorEvent)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        assert part.content.startswith(f"Cannot remove '{name}': {reason}")
        assert (outside / "keep.txt").read_text() == "keep"
        assert not list(install_dir.iterdir())


class TestSkillsLock:
    def test_record_and_read(self, tmp_path: Path) -> None:
        lock = SkillsLock(tmp_path / "skills-lock.json")

        lock.record("my-skill", "owner/repo", "abc123")

        assert lock.read() == {
            "version": 1,
            "skills": {"my-skill": {"source": "owner/repo", "sourceType": "github", "computedHash": "abc123"}},
        }

    def test_remove(self, tmp_path: Path) -> None:
        lock = SkillsLock(tmp_path / "skills-lock.json")
        lock.record("skill-a", "a/b", "hash1")
        lock.record("skill-b", "c/d", "hash2")

        lock.remove("skill-a")

        assert lock.read() == {
            "version": 1,
            "skills": {"skill-b": {"source": "c/d", "sourceType": "github", "computedHash": "hash2"}},
        }

    def test_get_hash(self, tmp_path: Path) -> None:
        lock = SkillsLock(tmp_path / "skills-lock.json")
        lock.record("my-skill", "owner/repo", "abc123")

        assert lock.get_hash("my-skill") == "abc123"
        assert lock.get_hash("nonexistent") is None

    def test_read_nonexistent(self, tmp_path: Path) -> None:
        lock = SkillsLock(tmp_path / "no-such-file.json")

        assert lock.read() == {"version": 1, "skills": {}}


@pytest.mark.asyncio
class TestSearchToolkitSchemas:
    async def test_toolkit_and_individual_tools_expose_same_functions(self, tmp_path: Path, context: Context) -> None:
        toolkit = SkillSearchToolkit(runtime=LocalRuntime(dir=tmp_path / "skills"))
        tools = {
            "search_skills": toolkit.search_skills(),
            "install_skill": toolkit.install_skill(),
            "remove_skill": toolkit.remove_skill(),
            "list_skills": toolkit.list_skills(),
            "load_skill": toolkit.load_skill(),
            "read_skill_resource": toolkit.read_skill_resource(),
            "run_skill_script": toolkit.run_skill_script(),
        }

        schemas = list(await toolkit.schemas(context))

        assert len(schemas) == len(tools)
        for schema in schemas:
            assert isinstance(schema, FunctionToolSchema)
            tool = tools.pop(schema.function.name)
            assert await tool.schemas(context) == [schema]
        assert not tools

    async def test_load_skill_name_not_pinned_to_construction_time_skills(
        self, tmp_path: Path, context: Context
    ) -> None:
        skill_dir = tmp_path / "existing-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: existing-skill\ndescription: x\n---\n# x\n")
        toolkit = SkillSearchToolkit(tmp_path)

        [schema] = await toolkit.load_skill().schemas(context)

        name = schema.function.parameters["properties"]["name"]
        assert name["type"] == "string"
        assert "enum" not in name
        assert "const" not in name


@pytest.mark.skipif(find_spec("respx") is None, reason="HTTP tests require respx")
@pytest.mark.asyncio
class TestGithubTokenScope:
    async def test_search_does_not_send_configured_token(self, respx_mock: "respx.MockRouter") -> None:
        client = SkillsClient(SkillsClientConfig(github_token="config-token"))
        route = respx_mock.get("https://skills.sh/api/search").respond(json={"skills": []})

        await client.search("react")

        assert "authorization" not in route.calls.last.request.headers

    async def test_explicit_authorization_header_wins_on_download(
        self, tmp_path: Path, monorepo: bytes, respx_mock: "respx.MockRouter"
    ) -> None:
        client = SkillsClient(
            SkillsClientConfig(github_token="config-token", headers={"Authorization": "token custom"})
        )
        route = respx_mock.get("https://api.github.com/repos/vercel-labs/agent-skills/tarball").respond(
            content=monorepo
        )

        meta, _ = await client.download_skill(
            "vercel-labs/agent-skills", "react-best-practices", LocalRuntime(tmp_path)
        )

        assert meta.name == "vercel-react-best-practices"
        assert route.calls.last.request.headers["authorization"] == "token custom"


async def check_env_token_scope(install_dir: Path) -> None:
    archive = _make_tarball({"SKILL.md": "---\nname: sample\ndescription: Sample skill\n---\n"})
    with respx.mock(assert_all_called=True) as router:
        search = router.get("https://skills.sh/api/search").respond(json={"skills": []})
        download = router.get("https://api.github.com/repos/owner/repo/tarball").respond(content=archive)
        client = SkillsClient()
        await client.search("react")
        await client.download_skill("owner/repo", "", LocalRuntime(install_dir))
        configured = SkillsClient(SkillsClientConfig(github_token="config-token"))
        await configured.download_skill("owner/repo", "", LocalRuntime(install_dir))

        assert "authorization" not in search.calls.last.request.headers
        assert [call.request.headers["authorization"] for call in download.calls] == [
            "Bearer env-token",
            "Bearer config-token",
        ]


@pytest.mark.skipif(find_spec("respx") is None, reason="HTTP tests require respx")
def test_env_token_is_github_only_and_overridden_by_config(tmp_path: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, sys; from pathlib import Path; "
            "from test.tools.skills.test_skill_search import check_env_token_scope; "
            "asyncio.run(check_env_token_scope(Path(sys.argv[1])))",
            str(tmp_path),
        ],
        env={**os.environ, "GITHUB_TOKEN": "env-token"},
        check=True,
        timeout=30,
    )
