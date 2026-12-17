"""Typer CLI entrypoint (`collabosm`) for serving the Control Plane and driving Colab GPUs."""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from collabosm import __version__, gitflow, release, runtime_spec
from collabosm import recipes as registry
from collabosm import shortcut as shortcut_mod
from collabosm.colab.auth import auth_logout, auth_status, run_oauth_login
from collabosm.colab.client import ColabClient
from collabosm.colab.provisioner import ColabProvisioner
from collabosm.config import (
    DEFAULT_PROXY_TIMEOUT_S,
    UPSTREAM_DIR,
    ServerSettings,
    default_state_dir,
    resolve_recipes_path,
)
from collabosm.control import ControlPlane
from collabosm.local_access import copy_local_key, local_identity, local_key_path
from collabosm.server import app_answers, create_app

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="collabosm",
    help="Control Plane & OpenAI-compatible gateway for MoE LLMs on Google Colab GPUs.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)
recipes_app = typer.Typer(help="Inspect and validate GPU/model recipes.")
auth_app = typer.Typer(help="Manage Google Colab OAuth authentication.")
build_app = typer.Typer(help="Validate custom patches and build Python/CUDA runtime artifacts.")
release_app = typer.Typer(help="Prepare, tag, and publish SemVer releases and changelogs.")
flow_app = typer.Typer(help="Create topic branches from main and open draft PRs back to main.")
app.add_typer(recipes_app, name="recipes")
app.add_typer(auth_app, name="auth")
app.add_typer(build_app, name="build")
app.add_typer(release_app, name="release")
app.add_typer(flow_app, name="flow")


@app.command("local-key")
def local_key_command(
    copy: Annotated[bool, typer.Option("--copy", help="Copy the persistent local bearer to the clipboard.")] = False,
) -> None:
    """Show the local identity file or copy its key. Never print the bearer."""
    key = local_identity(default_state_dir())
    if copy:
        copy_local_key(key)
        console.print("Local API key copied.")
    else:
        console.print(str(local_key_path()), markup=False)


@app.command("mcp")
def mcp_command(
    transport: Annotated[str, typer.Option(help="stdio or streamable-http (loopback + bearer)")] = "stdio",
    control_url: Annotated[str, typer.Option(help="Existing local Control Plane")] = "http://127.0.0.1:3020",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 3021,
    chat_only: Annotated[bool, typer.Option("--chat-only", help="Expose only group chat tools.")] = False,
) -> None:
    """Expose runtime management and VM Bash through the official MCP SDK v2."""
    import logging

    from collabosm.mcp_server import ControlClient, LocalBearerGate, create_mcp

    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = ControlClient(control_url, default_state_dir())
    server = create_mcp(client, chat_only=chat_only)
    if transport == "stdio":
        server.run(transport="stdio")
    elif transport == "streamable-http":
        asgi = server.streamable_http_app(host="127.0.0.1", stateless_http=True, json_response=True)
        asgi.mount("/legacy", server.sse_app())
        uvicorn.run(LocalBearerGate(asgi, client), host="127.0.0.1", port=port, log_level="warning", access_log=False)
    else:
        raise typer.BadParameter("transport must be stdio or streamable-http")


def _wants_browser(no_browser: bool) -> bool:
    if no_browser or os.environ.get("COLLABOSM_NO_BROWSER") == "1":
        return False
    return not (
        sys.platform.startswith("linux")
        and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    )


def _run_server(settings: ServerSettings) -> int:
    if not (UPSTREAM_DIR / "index.html").is_file():
        err_console.print("[red]!! upstream/index.html missing from package assets[/red]")
        return 2

    url = settings.page_url
    if app_answers(url):
        console.print(f"[cyan][fe][/cyan] collabosm is already running at {url}")
        if settings.open_browser:
            webbrowser.open(url)
        return 0

    control = ControlPlane(settings)
    server_holder: dict[str, uvicorn.Server] = {}

    def _request_shutdown() -> None:
        control.shutdown()
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    asgi = create_app(control, settings, shutdown_fn=_request_shutdown)
    uv_cfg = uvicorn.Config(
        asgi,
        host=settings.host,
        port=settings.port,
        timeout_graceful_shutdown=5,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uv_cfg)
    server_holder["server"] = server

    idle = "keep warm" if control.settings.keep_warm else f"idle stop {control.idle_stop_min} min"
    console.print(
        f"[cyan][fe][/cyan] control    colab ({idle}, "
        f"budget {control.budget_cu:g} CU, max {control.max_session_h:g} h)"
    )
    if settings.external_endpoint:
        console.print(f"[cyan][fe][/cyan] external   {settings.external_endpoint}")
    console.print(f"[green][fe][/green] panel      {url}")

    if settings.create_shortcut and not settings.external_endpoint:
        threading.Thread(
            target=shortcut_mod.ensure_once,
            args=(control.state_dir,),
            kwargs={"log": console.print},
            daemon=True,
        ).start()

    if settings.open_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()

    try:
        server.run()
    finally:
        control.shutdown()
    return 0


@app.callback(invoke_without_command=True)
def default_cmd(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", "-V", help="Show version and exit.")] = False,
) -> None:
    if version:
        console.print(f"collabosm {__version__}")
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        settings = ServerSettings(
            port=int(os.environ.get("FRONTEND_PORT", "3020")),
            session=os.environ.get("COLLABOSM_SESSION", ""),
            external_endpoint=os.environ.get("COLLABOSM_EXTERNAL"),
            external_key=os.environ.get("COLLABOSM_EXTERNAL_KEY"),
            open_browser=_wants_browser(False),
            create_shortcut=os.environ.get("COLLABOSM_NO_SHORTCUT") != "1",
        )
        raise typer.Exit(_run_server(settings))


@app.command("serve")
def serve_cmd(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="FRONTEND_PORT", help="Bind port.")] = 3020,
    ctx_default: Annotated[int, typer.Option("--ctx", help="Default WebUI context meter ceiling.")] = 1048576,
    timeout: Annotated[float, typer.Option(help="Upstream read timeout in seconds.")] = DEFAULT_PROXY_TIMEOUT_S,
    session: Annotated[str, typer.Option(envvar="COLLABOSM_SESSION", help="Colab session name.")] = "",
    budget_cu: Annotated[float, typer.Option(help="Monthly compute unit budget.")] = 200.0,
    idle_stop_min: Annotated[int, typer.Option(help="Auto-stop VM after N idle minutes.")] = 20,
    keep_warm: Annotated[bool, typer.Option(help="Skip local idle release, keeping budget and time limits.")] = False,
    max_session_h: Annotated[float, typer.Option(help="Maximum single session duration in hours.")] = 6.0,
    state_dir: Annotated[Path | None, typer.Option(help="State directory (default ~/.collabosm).")] = None,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
    external_endpoint: Annotated[
        str | None, typer.Option(envvar="COLLABOSM_EXTERNAL", help="Proxy /v1/* to an existing endpoint.")
    ] = None,
    external_key: Annotated[
        str | None, typer.Option(envvar="COLLABOSM_EXTERNAL_KEY", help="Bearer key for external endpoint.")
    ] = None,
    external_model: Annotated[str | None, typer.Option(help="Display label for external endpoint.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not open the browser.")] = False,
    no_shortcut: Annotated[bool, typer.Option("--no-shortcut", help="Do not create a desktop shortcut.")] = False,
    recover_stale_ssh: Annotated[bool, typer.Option(help="Close a stale SSH connection on the recorded VM at startup.")] = False,
) -> None:
    """Start the local Control Plane UI and OpenAI-compatible gateway."""
    settings = ServerSettings(
        host=host,
        port=port,
        ctx_default=ctx_default,
        proxy_timeout_s=timeout,
        session=session,
        budget_cu=budget_cu,
        idle_stop_min=idle_stop_min,
        keep_warm=keep_warm,
        max_session_h=max_session_h,
        state_dir=state_dir or default_state_dir(),
        recipes_file=resolve_recipes_path(recipes_file),
        external_endpoint=external_endpoint,
        external_key=external_key,
        external_model=external_model,
        recover_stale_ssh=recover_stale_ssh,
        open_browser=_wants_browser(no_browser),
        create_shortcut=not (no_shortcut or os.environ.get("COLLABOSM_NO_SHORTCUT") == "1"),
    )
    raise typer.Exit(_run_server(settings))


@app.command("up")
def up_cmd(
    recipe: Annotated[str | None, typer.Option("--recipe", "-r", help="Recipe ID.")] = None,
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = "",
    override: Annotated[
        list[str] | None, typer.Option("--override", "-o", help="Runtime env override KEY=VALUE (repeatable).")
    ] = None,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Provision a Colab GPU, bootstrap weights/runtime, and wait for tunnel readiness."""
    ov: dict[str, str] = {}
    for item in override or []:
        k, sep, v = item.partition("=")
        if not sep or (not registry.ENV_NAME.match(k) and not k.replace("_", "").islower()):
            err_console.print(f"[red]!! Invalid --override {item!r} (expected key=value or UPPER_KEY=value)[/red]")
            raise typer.Exit(2)
        ov[k] = v
    rc = ColabProvisioner().up(
        recipe_id=recipe,
        session=session,
        overrides=ov,
        recipes_path=recipes_file,
    )
    raise typer.Exit(rc)


@app.command("down")
def down_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = "",
    endpoint: Annotated[str | None, typer.Option("--endpoint", "-e", help="Endpoint ID to reattach first.")] = None,
) -> None:
    """Stop the billing Colab GPU session."""
    rc = ColabProvisioner().down(session=session, endpoint=endpoint, on_line=print)
    raise typer.Exit(rc)


@app.command("sessions")
def sessions_cmd() -> None:
    """List live billing Colab sessions on your account."""
    sessions, raw, _sign_in = ColabClient().list_sessions()
    if sessions is None:
        console.print(raw)
        raise typer.Exit(1)
    if not sessions:
        console.print("[green]No active billing sessions.[/green]")
        raise typer.Exit(0)
    table = Table(title="Active Colab Sessions")
    table.add_column("Session")
    table.add_column("Endpoint")
    table.add_column("Hardware")
    for s in sessions:
        table.add_row(str(s.get("name") or "?"), str(s.get("endpoint") or "?"), str(s.get("hardware") or "?"))
    console.print(table)


@app.command("balance")
def balance_cmd() -> None:
    """Query your Colab Compute Unit balance and hourly burn rate."""
    try:
        bal = ColabClient().fetch_balance()
    except Exception as exc:
        err_console.print(f"[red]!! balance check failed: {exc}[/red]")
        raise typer.Exit(1) from None
    console.print_json(json.dumps(bal))


@app.command("shortcut")
def shortcut_cmd(
    desktop: Annotated[Path | None, typer.Option(help="Override destination desktop folder.")] = None,
) -> None:
    """Create the OS desktop shortcut for collabosm."""
    try:
        path = shortcut_mod.create(desktop)
    except Exception as exc:
        err_console.print(f"[red]!! could not create shortcut: {exc}[/red]")
        raise typer.Exit(1) from None
    console.print(f"[green]shortcut:[/green] {path}")


# ---- recipes subcommands ------------------------------------------------- #


@recipes_app.command("list")
def recipes_list(
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """List all GPU/model recipes."""
    reg = registry.load(recipes_file)
    table = Table(title="collabosm Recipes")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Status")
    table.add_column("GPU")
    table.add_column("Model")
    table.add_column("CU/h", justify="right")
    table.add_column("Context", justify="right")
    table.add_column("ETA", justify="right")
    for r in registry.flat(reg):
        ctx_val = (r["facts"].get("context") or {}).get("v")
        if isinstance(ctx_val, int):
            ctx_str = "1M" if ctx_val >= 1048576 else f"{round(ctx_val / 1000)}K"
        else:
            ctx_str = "?"
        table.add_row(
            r["id"],
            r["status"],
            r["card"],
            r["model"],
            f"{r['cu_per_hour']:.2f}" if r["cu_per_hour"] is not None else "unknown",
            ctx_str,
            f"~{r['eta_min']}m" if r["eta_min"] is not None else "?",
        )
    console.print(table)


@recipes_app.command("check")
def recipes_check(
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Validate recipes.json schema and pins."""
    try:
        reg = registry.load(recipes_file)
    except (OSError, ValueError) as exc:
        err_console.print(f"[red][recipe] !! {exc}[/red]")
        raise typer.Exit(2) from None
    console.print(
        f"[green][recipe] ok:[/green] {len(reg['recipes'])} recipes, "
        f"{len(reg['gpus'])} gpus, {len(reg['models'])} models"
    )


@recipes_app.command("show")
def recipes_show(
    recipe_id: Annotated[str, typer.Argument()] = registry.DEFAULT_RECIPE,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Print full JSON metadata for a recipe."""
    reg = registry.load(recipes_file)
    try:
        registry.find(reg, recipe_id)
    except KeyError as exc:
        err_console.print(f"[red][recipe] !! {exc.args[0]}[/red]")
        raise typer.Exit(2) from None
    row = next(x for x in registry.flat(reg) if x["id"] == recipe_id)
    print(json.dumps(row, indent=2, ensure_ascii=False))


@recipes_app.command("env")
def recipes_env(
    recipe_id: Annotated[str, typer.Argument()] = registry.DEFAULT_RECIPE,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Print shell export lines for a recipe."""
    reg = registry.load(recipes_file)
    try:
        r = registry.find(reg, recipe_id)
    except KeyError as exc:
        err_console.print(f"[red][recipe] !! {exc.args[0]}[/red]")
        raise typer.Exit(2) from None
    if r["status"] == "placeholder" and os.environ.get("FORCE_RECIPE") != "1":
        err_console.print(f"[red][recipe] !! {recipe_id} is a placeholder[/red]")
        raise typer.Exit(3)
    print(registry.render_sh_env(registry.launch_env(reg, recipe_id)))


@recipes_app.command("vmenv")
def recipes_vmenv(
    recipe_id: Annotated[str, typer.Argument()] = registry.DEFAULT_RECIPE,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Print /content/collabosm_env.sh exports for a recipe."""
    reg = registry.load(recipes_file)
    try:
        r = registry.find(reg, recipe_id)
    except KeyError as exc:
        err_console.print(f"[red][recipe] !! {exc.args[0]}[/red]")
        raise typer.Exit(2) from None
    if r["status"] == "placeholder" and os.environ.get("FORCE_RECIPE") != "1":
        err_console.print(f"[red][recipe] !! {recipe_id} is a placeholder[/red]")
        raise typer.Exit(3)
    print(registry.render_vmenv(reg, recipe_id), end="")


# ---- auth subcommands ---------------------------------------------------- #


@auth_app.command("status")
def auth_status_cmd() -> None:
    """Inspect Google Colab OAuth status."""
    console.print_json(json.dumps(auth_status()))


@auth_app.command("login")
def auth_login_cmd(
    port: Annotated[int, typer.Option(help="Loopback port (0 = auto).")] = 0,
    timeout: Annotated[int, typer.Option(help="Timeout seconds.")] = 300,
) -> None:
    """Sign in to Google Colab via browser OAuth."""
    raise typer.Exit(run_oauth_login(port=port, timeout=timeout))


@auth_app.command("logout")
def auth_logout_cmd() -> None:
    """Revoke and delete the local Google Colab OAuth token."""
    ok, detail = auth_logout()
    console.print(f"logout: {detail}")
    raise typer.Exit(0 if ok else 1)


# ---- build subcommands --------------------------------------------------- #


@build_app.command("targets")
def build_targets_cmd() -> None:
    """List declarative runtime build targets from runtime.toml."""
    manifest = runtime_spec.load_runtime_manifest()
    table = Table(title="Runtime Build Targets (runtime.toml)")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Engine")
    table.add_column("CUDA")
    table.add_column("Archs")
    table.add_column("Patches", justify="right")
    table.add_column("Enabled")
    for rt in manifest.runtimes:
        table.add_row(
            rt.id,
            rt.engine,
            rt.cuda_version,
            ",".join(f"sm_{a}" for a in rt.cuda_archs),
            str(len(rt.patches)),
            "[green]yes[/green]" if rt.enabled else "[dim]no[/dim]",
        )
    console.print(table)


@build_app.command("check-patches")
def build_check_patches_cmd(
    target: Annotated[str | None, typer.Option("--target", "-t", help="Runtime target ID.")] = None,
    online: Annotated[
        bool, typer.Option("--online", help="Fetch pinned upstream commit and run `git apply --check`.")
    ] = False,
) -> None:
    """Validate runtime.toml schema and custom patch series integrity."""
    root = runtime_spec.find_repo_root()
    manifest = runtime_spec.load_runtime_manifest(root / "runtime.toml")
    results = runtime_spec.verify_all_patches(manifest, root, target_id=target, online=online)
    failed = False
    for r in results:
        if r.ok:
            mode = "online git-apply" if r.online_verified else "offline"
            console.print(f"[green][patches] ok:[/green] {r.target_id} ({len(r.patches)} patches, {mode})")
        else:
            failed = True
            err_console.print(f"[red][patches] FAIL:[/red] {r.target_id}")
            for err in r.errors:
                err_console.print(f"  - {err}")
    raise typer.Exit(1 if failed else 0)


@build_app.command("package")
def build_package_cmd(
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Output directory (default ./dist).")] = None,
) -> None:
    """Build Python wheel + sdist via `uv build` and generate SHA256SUMS.txt."""
    root = runtime_spec.find_repo_root()
    rc, files = runtime_spec.build_python_package(root, out_dir=out_dir)
    if rc != 0:
        raise typer.Exit(rc)
    for f in files:
        console.print(f"[green]built:[/green] {f}")


@build_app.command("runtime")
def build_runtime_cmd(
    target: Annotated[str, typer.Option("--target", "-t", help="Runtime target ID.")] = "strata-colab-cuda12",
    ref: Annotated[str | None, typer.Option("--ref", help="Git ref for remote GitHub Actions build.")] = None,
    tag: Annotated[str | None, typer.Option("--tag", help="Release tag label for artifact naming.")] = None,
    watch: Annotated[bool, typer.Option("--watch", help="Stream GitHub Actions run progress.")] = False,
) -> None:
    """Retired: runtime compilation no longer runs on GitHub Actions."""
    root = runtime_spec.find_repo_root()
    manifest = runtime_spec.load_runtime_manifest(root / "runtime.toml")
    try:
        rt = manifest.get(target)
    except KeyError as exc:
        err_console.print(f"[red]!! {exc.args[0]}[/red]")
        raise typer.Exit(2) from None
    check = runtime_spec.check_target_patches(rt, root, online=False)
    if not check.ok:
        err_console.print("[red]!! Patch verification failed before dispatch:[/red]")
        for e in check.errors:
            err_console.print(f"  - {e}")
        raise typer.Exit(1)
    branch_ref = ref or gitflow.current_branch(root)
    rel_tag = tag or f"v{release.current_version(root)}"
    rc, msg = runtime_spec.dispatch_remote_runtime_build(
        rt, repo=manifest.release_repo, ref=branch_ref, tag=rel_tag, watch=watch
    )
    if rc != 0:
        err_console.print(f"[red]!! dispatch failed: {msg}[/red]")
        raise typer.Exit(rc)
    console.print(f"[green][build][/green] {msg}")


# ---- release subcommands ------------------------------------------------- #


@release_app.command("status")
def release_status_cmd() -> None:
    """Show local SemVer, latest git tag, GitHub Releases, and CUDA build runs."""
    root = runtime_spec.find_repo_root()
    manifest = runtime_spec.load_runtime_manifest(root / "runtime.toml")
    console.print_json(json.dumps(release.query_github_release_status(root, repo=manifest.release_repo)))


@release_app.command("changelog")
def release_changelog_cmd(
    version: Annotated[str | None, typer.Option("--version", help="Target SemVer for preview.")] = None,
    since: Annotated[str | None, typer.Option("--since", help="Base git ref (default latest v* tag).")] = None,
) -> None:
    """Preview Keep-a-Changelog entry generated from Conventional Commits."""
    root = runtime_spec.find_repo_root()
    ver = release.SemVer.parse(version) if version else release.current_version(root)
    base = since or release.latest_tag(root)
    commits = release.collect_commits(root, since_ref=base)
    print(release.render_changelog_entry(ver, commits))


@release_app.command("prepare")
def release_prepare_cmd(
    bump: Annotated[str, typer.Argument(help="major | minor | patch | rc | explicit SemVer (e.g. 0.3.0)")],
    branch: Annotated[bool, typer.Option("--branch/--no-branch", help="Create a release/<tag> topic branch.")] = True,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview changes without modifying files.")] = False,
) -> None:
    """Bump SemVer, update CHANGELOG.md, and optionally create a release topic branch."""
    root = runtime_spec.find_repo_root()
    cur = release.current_version(root)
    nxt = cur.bump(bump)
    base_tag = release.latest_tag(root)
    commits = release.collect_commits(root, since_ref=base_tag)
    entry = release.render_changelog_entry(nxt, commits)

    if dry_run:
        console.print(f"[cyan]dry-run:[/cyan] {cur} -> {nxt} ({len(commits)} commits since {base_tag or 'root'})")
        print(entry)
        return

    if not gitflow.is_clean(root):
        err_console.print("[red]!! working tree is dirty; commit or stash changes first[/red]")
        raise typer.Exit(1)

    if branch:
        created = gitflow.start_branch(root, "release", nxt.tag)
        console.print(f"[green][flow][/green] created {created}")

    touched = release.bump_project_version(root, nxt)
    cl = release.update_changelog(root, entry)
    touched.append(cl)
    console.print(f"[green][release][/green] bumped {cur} -> {nxt}")
    for p in touched:
        console.print(f"  updated {p.relative_to(root)}")
    console.print("[dim]Next: run `uv lock && uv run pytest`, commit, merge via PR, then `collabosm release publish`[/dim]")


@release_app.command("publish")
def release_publish_cmd(
    tag: Annotated[str | None, typer.Argument(help="SemVer tag (default v<pyproject version>).")] = None,
    no_push: Annotated[bool, typer.Option("--no-push", help="Create local tag without pushing to origin.")] = False,
) -> None:
    """Create annotated SemVer tag and push to origin (CI checks only; no publication)."""
    root = runtime_spec.find_repo_root()
    ver = release.SemVer.parse(tag) if tag else release.current_version(root)
    ok, msg = release.publish_tag(root, ver, push=not no_push)
    if not ok:
        err_console.print(f"[red]!! {msg}[/red]")
        raise typer.Exit(1)
    console.print(f"[green][release][/green] {msg}")


# ---- flow subcommands ---------------------------------------------------- #


@flow_app.command("status")
def flow_status_cmd() -> None:
    """Show the trunk and local topic branches."""
    root = runtime_spec.find_repo_root()
    console.print_json(json.dumps(gitflow.flow_status(root)))


@flow_app.command("init")
def flow_init_cmd(
    push: Annotated[bool, typer.Option("--push", help="Push main to origin when setting up a new remote.")] = False,
) -> None:
    """Verify that the local main branch exists."""
    root = runtime_spec.find_repo_root()
    try:
        notes = gitflow.init_flow(root, push=push)
    except RuntimeError as exc:
        err_console.print(f"[red]!! {exc}[/red]")
        raise typer.Exit(1) from None
    for n in notes:
        console.print(f"[green][flow][/green] {n}")


@flow_app.command("start")
def flow_start_cmd(
    kind: Annotated[str, typer.Argument(help="feature | patch | release | hotfix")],
    name: Annotated[str, typer.Argument(help="Short lowercase branch slug (e.g. qsa-int8-indexer)")],
) -> None:
    """Create a topic branch from local main."""
    root = runtime_spec.find_repo_root()
    try:
        created = gitflow.start_branch(root, kind, name)
    except (RuntimeError, ValueError) as exc:
        err_console.print(f"[red]!! {exc}[/red]")
        raise typer.Exit(1) from None
    console.print(f"[green][flow][/green] switched to {created}")


@flow_app.command("finish")
def flow_finish_cmd(
    title: Annotated[str | None, typer.Option("--title", "-t", help="Conventional PR title.")] = None,
    local: Annotated[bool, typer.Option("--local", help="Merge locally (--no-ff) instead of opening a PR.")] = False,
) -> None:
    """Push the active topic branch and open a draft PR to main."""
    root = runtime_spec.find_repo_root()
    try:
        res = gitflow.finish_branch(root, open_pr=not local, local_merge=local, title=title)
    except (RuntimeError, ValueError) as exc:
        err_console.print(f"[red]!! {exc}[/red]")
        raise typer.Exit(1) from None
    console.print_json(json.dumps(res))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
