"""Entry point for `python -m evie`."""

import argparse
import os
import sys

from evie import __version__
from evie.terminal import tolerate_unencodable_output


def cli():
    # Before anything prints: a help page's math or a user's path must not
    # crash the command when its output goes to a file on Windows.
    tolerate_unencodable_output()
    parser = argparse.ArgumentParser(
        prog="evie",
        description="EVIE: Ensemble Visualization and Imaging Environment",
    )
    parser.add_argument(
        "--version", action="version",
        version=f"evie {__version__}",
        help="Print evie version and exit",
    )
    parser.add_argument(
        "--help-glossary", action="store_true",
        help="Print the glossary (terms, parameters, routines) and exit",
    )
    parser.add_argument(
        "--help-topic", type=str, default=None, metavar="TOPIC",
        help="Print one help page (e.g. srqd, scale, gated_tree) and exit. "
             "The same pages as `help` in the dashboard terminal",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="With --help-topic: append the routine's full reference docstring",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run the complete configuration in --config without asking "
             "anything or drawing anything: results to .npz, progress to a log. "
             "Needs a [run] table (the dashboard's config export writes one) "
             "and the data directory via --dir. Exit status 0 = saved.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick-start: skip the parameter prompts and use defaults for the "
             "G2Image workflow. Still interactive afterwards (plots, save); "
             "for unattended runs use --headless",
    )
    parser.add_argument(
        "--quick_compare", action="store_true",
        help="Quick-compare: skip the parameter prompts and use defaults for "
             "the mmdG2Image workflow. Expects a directory with 2+ subfolders "
             "(each = one ensemble). Defaults: r=[10,50,100], "
             "n_re=[250,500,750], morph seg. Still interactive afterwards; "
             "for unattended runs use --headless",
    )
    parser.add_argument(
        "--dir", type=str, default=None,
        help="Image directory (used with --headless, --quick or "
             "--quick_compare, else prompts)",
    )
    parser.add_argument(
        "--allow-external-paths", action="store_true",
        help="Allow image directories outside the default data/ root",
    )
    parser.add_argument(
        "--load", type=str, default=None, metavar="PATH",
        help="Load and display saved results from a .npz file (skips menu)",
    )
    parser.add_argument(
        "--config", type=str, default=None, metavar="PATH",
        help="Path to .evierc config file (default: search ./ then ~/). "
             "Required with --headless",
    )
    parser.add_argument(
        "--save-profile", type=str, default=None, metavar="NAME",
        help="After a run, save the used parameters as a named profile",
    )
    parser.add_argument(
        "--output", type=str, default=None, metavar="PATH",
        help="--headless only: results file (default: [run] output, else "
             "results/evie_<workflow>_<dataset>_<timestamp>.npz)",
    )
    parser.add_argument(
        "--log", type=str, default=None, metavar="PATH",
        help="--headless only: log file (default: [run] log, else the "
             "results path with .log)",
    )
    args = parser.parse_args()

    if args.help_glossary or args.help_topic:
        from rich.console import Console
        from evie.theme import EVIE_THEME
        from evie.help import print_index, print_topic
        console = Console(theme=EVIE_THEME)
        if args.help_topic:
            found = print_topic(console, args.help_topic, full=args.full)
            sys.exit(0 if found else 1)
        print_index(console)
        return
    if args.full:
        parser.error("--full applies to --help-topic only")

    if args.headless:
        clash = [flag for flag, on in (
            ("--quick", args.quick), ("--quick_compare", args.quick_compare),
            ("--load", args.load), ("--save-profile", args.save_profile),
        ) if on]
        if clash:
            parser.error(f"--headless cannot be combined with {', '.join(clash)}")
        if not args.config:
            parser.error("--headless needs --config: the file describing the run")
        # Before anything imports matplotlib: a headless run draws nothing,
        # and an interactive backend on a cluster node can fail outright.
        os.environ["MPLBACKEND"] = "Agg"
        from evie.headless import run_headless
        sys.exit(run_headless(args.config, args.dir,
                              allow_external=args.allow_external_paths,
                              output=args.output, log=args.log))
    if args.output or args.log:
        parser.error("--output and --log apply to --headless runs only")

    # Direct load mode — display results and exit
    if args.load:
        from rich.console import Console
        from evie.theme import EVIE_THEME
        from evie.load import run_load
        console = Console(theme=EVIE_THEME)
        run_load(console, load_path=args.load)
        return

    from evie.app import main
    main(quick=args.quick, quick_compare=args.quick_compare,
         img_dir_override=args.dir,
         allow_external=args.allow_external_paths,
         config_path=args.config,
         save_profile_name=args.save_profile)


if __name__ == "__main__":
    cli()
