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

from collabosm import __version__
from collabosm import recipes as registry
from collabosm import shortcut as shortcut_mod
from collabosm.colab.auth import auth_logout, auth_status, run_oauth_login
from collabosm.colab.client import ColabClient
from collabosm.colab.provisioner import ColabProvisioner
from collabosm.config import UPSTREAM_DIR, ServerSettings, default_state_dir, resolve_recipes_path
from collabosm.control import ControlPlane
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
app.add_typer(recipes_app, name="recipes")
app.add_typer(auth_app, name="auth")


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
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uv_cfg)
    server_holder["server"] = server

    console.print(
        f"[cyan][fe][/cyan] control    colab (idle stop {settings.idle_stop_min} min, "
        f"budget {settings.budget_cu:.0f} CU)"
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
            session=os.environ.get("COLLABOSM_SESSION", "collabosm"),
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
    ctx_default: Annotated[int, typer.Option("--ctx", help="Default WebUI context meter ceiling.")] = 614224,
    timeout: Annotated[float, typer.Option(help="Upstream proxy timeout in seconds.")] = 600.0,
    session: Annotated[str, typer.Option(envvar="COLLABOSM_SESSION", help="Colab session name.")] = "collabosm",
    budget_cu: Annotated[float, typer.Option(help="Monthly compute unit budget.")] = 200.0,
    idle_stop_min: Annotated[int, typer.Option(help="Auto-stop VM after N idle minutes.")] = 20,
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
        max_session_h=max_session_h,
        state_dir=state_dir or default_state_dir(),
        recipes_file=resolve_recipes_path(recipes_file),
        external_endpoint=external_endpoint,
        external_key=external_key,
        external_model=external_model,
        open_browser=_wants_browser(no_browser),
        create_shortcut=not (no_shortcut or os.environ.get("COLLABOSM_NO_SHORTCUT") == "1"),
    )
    raise typer.Exit(_run_server(settings))


@app.command("up")
def up_cmd(
    recipe: Annotated[str | None, typer.Option("--recipe", "-r", help="Recipe ID.")] = None,
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = "collabosm",
    override: Annotated[
        list[str] | None, typer.Option("--override", "-o", help="Runtime env override KEY=VALUE (repeatable).")
    ] = None,
    recipes_file: Annotated[Path | None, typer.Option(help="Custom recipes.json path.")] = None,
) -> None:
    """Provision a Colab GPU, bootstrap weights/runtime, and wait for tunnel readiness."""
    ov: dict[str, str] = {}
    for item in override or []:
        k, sep, v = item.partition("=")
        if not sep or not registry.ENV_NAME.match(k):
            err_console.print(f"[red]!! Invalid --override {item!r} (expected UPPER_KEY=value)[/red]")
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
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = "collabosm",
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
            f"{r['cu_per_hour']:.2f}",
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
