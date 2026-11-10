"""Main application loop for EVIE."""

import os
import traceback

from rich.console import Console
from rich.prompt import Confirm

from evie import __version__
from evie.banner import render_banner
from evie.session import (
    load_sessions, format_latest, get_replayable_by_workflow,
    format_replay_table,
)
from evie.prompts import prompt_menu
from evie.theme import EVIE_THEME


def main(*, quick: bool = False, quick_compare: bool = False,
         img_dir_override: str = None,
         allow_external: bool = False,
         config_path: str = None,
         save_profile_name: str = None) -> None:
    """Launch the EVIE interactive terminal."""
    console = Console(theme=EVIE_THEME)
    from evie import _check_editable_install
    _check_editable_install()

    # Load config file (.evierc) and apply any [performance] overrides
    # (mutates evie.planar_curves.parallel module attributes).
    from evie.config import load_config, apply_performance_overrides
    config = load_config(config_path)
    if config.source_path:
        console.print(f"  [muted]Config: {config.source_path}[/]")
    applied_perf = apply_performance_overrides(config)
    if applied_perf:
        items = ", ".join(f"{k}={v}" for k, v in applied_perf.items())
        console.print(
            f"  [muted]Performance overrides applied: {items}[/]"
        )

    # Render banner
    sessions = load_sessions()
    last_session = format_latest(sessions)
    cwd = os.getcwd()
    render_banner(console, __version__, cwd, last_session)

    last_run_saved = True  # nothing to warn about initially

    # Quick-start mode: run G2Image with defaults and exit
    if quick:
        console.print("  [accent.bold]Quick-start mode[/]\n")
        from evie.workflows.g2_image import run as run_g2
        try:
            run_g2(console, quick=True, img_dir_override=img_dir_override,
                   allow_external=allow_external, config=config,
                   save_profile_name=save_profile_name)
        except Exception:
            console.print(f"\n[error]{traceback.format_exc()}[/]")
        console.print("\n Goodbye!\n", style="accent.bold")
        return

    # Quick-compare mode: run mmdG2Image with defaults and exit
    if quick_compare:
        console.print("  [accent.bold]Quick-compare mode[/]\n")
        from evie.workflows.mmd_g2_image import run as run_mmd
        try:
            run_mmd(console, quick=True, img_dir_override=img_dir_override,
                    allow_external=allow_external, config=config,
                    save_profile_name=save_profile_name)
        except Exception:
            console.print(f"\n[error]{traceback.format_exc()}[/]")
        console.print("\n Goodbye!\n", style="accent.bold")
        return

    # Main loop — the replay prompt used to fire here at startup, but it
    # interrupted users who just wanted the main menu.  It now lives behind
    # the [r] entry so the same functionality is available on demand.
    while True:
        try:
            choice = prompt_menu(
                console,
                [
                    "[1] Analyze shapes (G2Image)",
                    "[2] Compare ensembles (mmdG2Image)",
                    "[3] Load saved results",
                    "[r] Re-run a previous session",
                    "[c] Manage config (.evierc)",
                    "[?] Help / glossary",
                    "[q] Quit",
                ],
            )

            if choice == "q":
                if not last_run_saved:
                    really = Confirm.ask(
                        "  Results from last run were not saved. Quit anyway?",
                        default=False,
                        console=console,
                    )
                    if not really:
                        continue
                console.print("\n Goodbye!\n", style="accent.bold")
                break
            elif choice == "1":
                from evie.workflows.g2_image import run as run_g2
                saved = run_g2(console, allow_external=allow_external,
                               config=config,
                               save_profile_name=save_profile_name)
                last_run_saved = saved
            elif choice == "2":
                from evie.workflows.mmd_g2_image import run as run_mmd
                saved = run_mmd(console, allow_external=allow_external,
                                config=config,
                                save_profile_name=save_profile_name)
                last_run_saved = saved
            elif choice == "3":
                from evie.load import run_load
                run_load(console)
            elif choice == "r":
                saved = _offer_replay(console, config, allow_external)
                if saved is not None:
                    last_run_saved = saved
            elif choice == "c":
                from evie.config_menu import config_menu
                config = config_menu(console, config)
            elif choice == "?":
                from evie.help import help_menu
                help_menu(console)

        except (KeyboardInterrupt, EOFError):
            console.print("\n\n Goodbye!\n", style="accent.bold")
            break
        except Exception:
            console.print(f"\n[error]{traceback.format_exc()}[/]")
            console.print("[muted]Returning to menu...[/]\n")
            continue


def _offer_replay(console: Console, config,
                  allow_external: bool = False) -> "bool | None":
    """Show replayable sessions and run the user's selection.

    Reloads the session log on each call so a run completed earlier in this
    same session shows up.  Returns the workflow's ``saved`` flag (so the
    caller can update its ``last_run_saved`` warning), or ``None`` when the
    user cancelled or no replayable sessions exist.

    *allow_external* is this launch's setting.  A session recorded under
    ``--allow-external-paths`` replays only when launched with it again.
    """
    sessions = load_sessions()
    replayable = get_replayable_by_workflow(sessions)
    if not replayable:
        console.print("\n  [muted]No replayable sessions found.[/]\n")
        return None

    console.print("\n [heading]Replayable sessions:[/]\n")
    for wf in sorted(replayable.keys()):
        console.print(format_replay_table(replayable[wf]))

    replay_options = []
    if "g2_image" in replayable:
        replay_options.append("[1] Replay G2Image")
    if "mmd_g2_image" in replayable:
        replay_options.append("[2] Replay mmdG2Image")
    replay_options.append("[q] Cancel")

    replay_choice = prompt_menu(console, replay_options,
                                title="Re-run a previous session?")

    replay_rec = None
    if replay_choice == "1" and "g2_image" in replayable:
        replay_rec = replayable["g2_image"]
    elif replay_choice == "2" and "mmd_g2_image" in replayable:
        replay_rec = replayable["mmd_g2_image"]

    if replay_rec is None:
        return None

    try:
        if replay_rec.workflow == "g2_image":
            from evie.workflows.g2_image import run as run_g2
            return run_g2(console, replay=replay_rec, config=config,
                          allow_external=allow_external)
        elif replay_rec.workflow == "mmd_g2_image":
            from evie.workflows.mmd_g2_image import run as run_mmd
            return run_mmd(console, replay=replay_rec, config=config,
                           allow_external=allow_external)
    except ValueError as exc:
        # A refused directory, or parameters that no longer validate: say
        # which, without a traceback.
        console.print(f"\n[error]Cannot replay this session: {exc}[/]")
        if "outside the allowed" in str(exc):
            console.print("[muted]If the directory is one you trust, relaunch "
                          "with --allow-external-paths.[/]")
        console.print("[muted]Returning to menu...[/]\n")
    except Exception:
        console.print(f"\n[error]{traceback.format_exc()}[/]")
        console.print("[muted]Returning to menu...[/]\n")
    return None
