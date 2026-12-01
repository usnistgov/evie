"""Interactive management of EVIE's ``.evierc`` config file.

Exposes :func:`config_menu` which is called from the main menu in
:mod:`evie.app`. Users can inspect the currently loaded config, list / view /
delete profiles, create a starter config file, save a profile from the most
recent session, or bind a directory to an existing profile.

The menu always returns the current :class:`~evie.config.EvieConfig` (reloaded
from disk after any mutation) so that subsequent workflow runs pick up the
latest state without restarting EVIE.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from rich.console import Console
from rich.prompt import Confirm, Prompt
from rich.table import Table

from evie.config import (
    EvieConfig,
    _write_toml,
    list_profiles,
    load_config,
    save_profile,
)
from evie.prompts import prompt_menu
from evie.session import load_sessions


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def config_menu(console: Console, config: EvieConfig) -> EvieConfig:
    """Interactive config-management submenu.

    Returns the (possibly reloaded) :class:`EvieConfig`.
    """
    while True:
        console.print()
        _print_config_summary(console, config)

        choice = prompt_menu(
            console,
            [
                "[1] List profiles",
                "[2] View a profile",
                "[3] Delete a profile",
                "[4] Save profile from last session",
                "[5] Bind a directory to a profile",
                "[6] Create starter .evierc",
                "[q] Back to main menu",
            ],
            title="Config management (.evierc)",
        )

        if choice == "q":
            return config
        elif choice == "1":
            _list_profiles(console, config)
        elif choice == "2":
            _view_profile(console, config)
        elif choice == "3":
            config = _delete_profile(console, config)
        elif choice == "4":
            config = _save_profile_from_session(console, config)
        elif choice == "5":
            config = _bind_directory(console, config)
        elif choice == "6":
            config = _create_starter(console, config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _print_config_summary(console: Console, config: EvieConfig) -> None:
    if config.source_path:
        console.print(f" [heading]Config file:[/] {config.source_path}")
    else:
        console.print(" [muted]No .evierc found. Use [6] to create one.[/]")
    n_prof = len(config.profiles)
    n_bind = len(config.directories)
    n_perf = len(config.performance)
    console.print(
        f" [muted]{n_prof} profile(s), {n_bind} directory binding(s), "
        f"{len(config.defaults)} default field(s), "
        f"{len(config.mmd)} MMD field(s), "
        f"{n_perf} performance override(s)[/]"
    )
    if n_perf:
        items = ", ".join(f"{k}={v}" for k, v in config.performance.items())
        console.print(f" [muted]  performance: {items}[/]")


def _list_profiles(console: Console, config: EvieConfig) -> None:
    names = list_profiles(config)
    if not names:
        console.print(" [muted]No profiles defined.[/]")
        return
    tbl = Table(title="Profiles", show_header=True, header_style="table.header")
    tbl.add_column("Name", style="table.label")
    tbl.add_column("seg_type", justify="center")
    tbl.add_column("Fields", justify="right")
    for name in names:
        prof = config.profiles[name]
        tbl.add_row(name, str(prof.get("seg_type", "-")), str(len(prof)))
    console.print(tbl)


def _pick_profile(console: Console, config: EvieConfig,
                  prompt: str = "Profile name") -> Optional[str]:
    names = list_profiles(config)
    if not names:
        console.print(" [muted]No profiles defined.[/]")
        return None
    console.print("  [muted]Available: " + ", ".join(names) + "[/]")
    raw = Prompt.ask(f"  {prompt}", default=names[0], console=console)
    raw = raw.strip()
    if raw not in config.profiles:
        console.print(f" [error]Unknown profile: {raw}[/]")
        return None
    return raw


def _view_profile(console: Console, config: EvieConfig) -> None:
    name = _pick_profile(console, config)
    if name is None:
        return
    prof = config.profiles[name]
    tbl = Table(title=f"Profile: {name}", show_header=True,
                header_style="table.header")
    tbl.add_column("Field", style="table.label")
    tbl.add_column("Value")
    for k in sorted(prof.keys()):
        tbl.add_row(k, repr(prof[k]))
    console.print(tbl)


def _delete_profile(console: Console, config: EvieConfig) -> EvieConfig:
    if not config.source_path:
        console.print(" [error]No config file loaded; nothing to delete.[/]")
        return config
    name = _pick_profile(console, config, prompt="Profile to delete")
    if name is None:
        return config
    if not Confirm.ask(f"  Really delete profile '{name}'?",
                       default=False, console=console):
        return config

    raw = _read_raw(config.source_path)
    raw.get("profile", {}).pop(name, None)
    # Also drop any directory bindings pointing at this profile
    if "directories" in raw:
        raw["directories"] = {
            k: v for k, v in raw["directories"].items() if v != name
        }
    _write_toml(Path(config.source_path), raw)
    console.print(f" [success]Deleted profile '{name}'.[/]")
    return load_config(config.source_path)


def _save_profile_from_session(console: Console,
                               config: EvieConfig) -> EvieConfig:
    sessions = load_sessions()
    if not sessions:
        console.print(" [muted]No sessions recorded yet.[/]")
        return config
    latest = sessions[-1]
    if not latest.seg_kw:
        console.print(" [warning]Most recent session has no seg params.[/]")
        return config

    console.print(
        f"\n [heading]Latest session:[/] {latest.workflow} on "
        f"{Path(latest.img_dir).name} ({latest.timestamp})"
    )
    name = Prompt.ask("  Profile name", console=console).strip()
    if not name:
        console.print(" [muted]Cancelled.[/]")
        return config
    if name in config.profiles and not Confirm.ask(
        f"  Profile '{name}' exists. Overwrite?",
        default=False, console=console,
    ):
        return config

    params: Dict[str, Any] = dict(latest.seg_kw)
    if latest.pipeline_kw:
        params.update(latest.pipeline_kw)
    try:
        path = save_profile(name, params,
                            config_path=config.source_path)
    except Exception as exc:
        console.print(f" [error]Failed to save profile: {exc}[/]")
        return config
    console.print(f" [success]Saved profile '{name}' to {path}[/]")
    return load_config(path)


def _bind_directory(console: Console, config: EvieConfig) -> EvieConfig:
    if not config.profiles:
        console.print(" [muted]Define a profile first ([4]) before binding.[/]")
        return config
    target = _pick_profile(console, config, prompt="Profile to bind")
    if target is None:
        return config
    pattern = Prompt.ask(
        "  Directory path or suffix (e.g. battery_images)", console=console,
    ).strip()
    if not pattern:
        return config

    path = config.source_path or str(Path.home() / ".evierc")
    raw = _read_raw(path)
    raw.setdefault("directories", {})[pattern] = target
    _write_toml(Path(path), raw)
    console.print(f" [success]Bound '{pattern}' -> '{target}' in {path}[/]")
    return load_config(path)


def _create_starter(console: Console, config: EvieConfig) -> EvieConfig:
    """Write a starter `.evierc` to ~/.evierc, unless one already exists.

    The starter ships a commented ``[defaults]`` + ``[mmd]`` block that mirrors
    the built-in prompt defaults so the user can adjust them by editing the file.
    """
    target = Path.home() / ".evierc"
    if target.exists():
        console.print(f" [muted].evierc already exists at {target}[/]")
        if not Confirm.ask("  Overwrite with a fresh starter file?",
                           default=False, console=console):
            return config

    from evie.workflows import default_seg_kw
    seg = default_seg_kw()
    starter = {
        "defaults": {
            "seg_type": seg["seg_type"],
            "scale": seg["scale"],
            "min_arc": seg["min_arc"],
            "r": 40,
            "n_re": 500,
            "cut": False,
        },
        "mmd": {
            "alpha": 0.01,
            "shuff": 1000,
            "r_vals": [10, 50, 100],
            "nre_vals": [250, 500, 750],
            "test": "both",
        },
    }
    _write_toml(target, starter)
    console.print(f" [success]Wrote starter config to {target}[/]")
    console.print(
        "  [muted]Edit this file directly to tune defaults, or use this menu "
        "to add profiles and directory bindings.[/]"
    )
    return load_config(str(target))


def _read_raw(path: str) -> Dict[str, Any]:
    """Load *path* as TOML."""
    import tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)
