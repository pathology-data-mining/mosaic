"""CLI argument parser for Mosaic.

Import-light: building the parser must not import torch, Gradio or the
models, so ``mosaic --help`` and usage errors answer immediately.
"""

from argparse import (
    Action,
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    ArgumentTypeError,
    RawDescriptionHelpFormatter,
)

from mosaic import __version__
from mosaic.settings import (
    DEFAULT_PALADIN_WEIGHTS,
    IHC_SUBTYPES,
    PALADIN_WEIGHTS,
    SEX_OPTIONS,
)

EXAMPLES = """\
examples:
  # web interface
  mosaic

  # one slide; Aeon infers the cancer subtype (needs --sex)
  mosaic --slide-path slide.svs --sex Female --output-dir results/

  # one slide with a known subtype (OncoTree code or name, any case)
  mosaic --slide-path slide.svs --cancer-subtype LUAD --output-dir results/

  # several slides; rows sharing a Sample ID are analysed as one sample
  mosaic --slide-csv settings.csv --output-dir results/

See the README for the settings CSV format and the output files.
"""


class _HelpFormatter(ArgumentDefaultsHelpFormatter, RawDescriptionHelpFormatter):
    """Show meaningful defaults and keep the examples' line breaks."""

    def _get_help_string(self, action):
        if action.default in (None, False, "") or "default:" in (action.help or ""):
            return action.help
        return super()._get_help_string(action)


class _VersionAction(Action):
    """--version with the source commit, looked up only when asked for."""

    def __init__(self, option_strings, dest, **kwargs):
        kwargs.setdefault("nargs", 0)
        kwargs.setdefault("default", None)
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        from mosaic.build_info import _git_sha, get_build_sha

        sha = get_build_sha() or _git_sha()
        version = f"mosaic {__version__}" + (f" ({sha[:12]})" if sha else "")
        print(version)
        parser.exit()


def _any_case(options):
    """An argparse type: ``value`` in any case, returned as spelled in
    ``options`` (so ``choices`` still validates and shows the canonical form).
    Unrecognised values are passed through for ``choices`` to reject."""
    by_lower = {str(o).lower(): o for o in options}

    def convert(value: str) -> str:
        return by_lower.get(value.strip().lower(), value)

    return convert


class _Once(Action):
    """Store an option's value, refusing a second one (argparse would keep
    only the last, silently)."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            hint = (
                "to analyse several slides, list them in a --slide-csv"
                if self.dest == "slide_path"
                else "combine the slides into one CSV"
            )
            parser.error(f"{option_string} given more than once; {hint}")
        setattr(namespace, self.dest, values)


def _workers(value: str) -> int:
    number = int(value)
    if number < 0:
        raise ArgumentTypeError("must be 0 or more")
    return number


def build_parser() -> ArgumentParser:
    """Build and return the Mosaic CLI argument parser."""
    parser = ArgumentParser(
        prog="mosaic",
        description=(
            "Cancer subtype (Aeon) and biomarker (Paladin) inference from H&E\n"
            "whole slide images. Without --slide-path or --slide-csv, starts\n"
            "the web interface."
        ),
        epilog=EXAMPLES,
        formatter_class=_HelpFormatter,
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")

    inputs = parser.add_argument_group("input (choose one)")
    exclusive = inputs.add_mutually_exclusive_group()
    exclusive.add_argument(
        "--slide-path",
        type=str,
        action=_Once,
        help="Analyse one slide (.svs, .tif or .tiff)",
    )
    exclusive.add_argument(
        "--slide-csv",
        type=str,
        action=_Once,
        help=(
            "Analyse the slides listed in a settings CSV (see README); "
            "relative slide paths are resolved against the CSV's folder"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory for the results (required with --slide-path/--slide-csv)",
    )

    single = parser.add_argument_group(
        "single-slide settings (with --slide-path; a CSV sets these per row)"
    )
    single.add_argument(
        "--site-type",
        type=_any_case(["Primary", "Metastatic"]),
        choices=["Primary", "Metastatic"],
        default="Primary",
        help="Primary tumour or metastatic site",
    )
    single.add_argument(
        "--sex",
        type=_any_case(SEX_OPTIONS),
        choices=SEX_OPTIONS,
        default=None,
        help=(
            "Patient sex (any case); required when the cancer subtype is "
            "Unknown (Aeon uses it)"
        ),
    )
    single.add_argument(
        "--tissue-site",
        type=str,
        default="Unknown",
        help="Anatomical site of the tissue, e.g. Lung (any case)",
    )
    single.add_argument(
        "--cancer-subtype",
        type=str,
        default="Unknown",
        help=(
            "OncoTree code (e.g. LUAD) or name, any case; Unknown lets Aeon " "infer it"
        ),
    )
    single.add_argument(
        "--ihc-subtype",
        type=_any_case(IHC_SUBTYPES),
        choices=IHC_SUBTYPES,
        default="",
        help=(
            "Breast IHC subtype; accepted for compatibility but currently has "
            "no effect on the analysis"
        ),
    )
    single.add_argument(
        "--segmentation-config",
        type=_any_case(["Biopsy", "Resection", "TCGA"]),
        choices=["Biopsy", "Resection", "TCGA"],
        default="Biopsy",
        help="Tissue segmentation preset",
    )

    run = parser.add_argument_group("analysis")
    run.add_argument(
        "--paladin-weights",
        type=_any_case(PALADIN_WEIGHTS),
        choices=PALADIN_WEIGHTS,
        default=DEFAULT_PALADIN_WEIGHTS,
        help="Paladin biomarker weights: 'ats' (pan-cancer Paladin-ATS models; "
        "subtypes without an ATS model use subtype-specific weights) "
        "or 'subtype' (subtype-specific models only)",
    )
    run.add_argument(
        "--num-workers",
        type=_workers,
        default=None,
        help=(
            "Data-loader workers for tile feature extraction (default: chosen "
            "for the GPU; most GPUs use at least 8, a T4 always uses 4)"
        ),
    )
    run.add_argument(
        "--skip-model-download",
        action="store_true",
        help="Use cached models without checking HuggingFace for them",
    )
    run.add_argument(
        "--download-models-only",
        action="store_true",
        help="Download all models from HuggingFace and exit",
    )

    web = parser.add_argument_group("web interface")
    web.add_argument(
        "--server-name",
        type=str,
        default="0.0.0.0",
        help="Address the web interface listens on",
    )
    web.add_argument(
        "--server-port",
        type=int,
        default=None,
        help="Port for the web interface (default: $GRADIO_SERVER_PORT or 7860)",
    )
    web.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link"
    )

    parser.add_argument(
        "--version",
        action=_VersionAction,
        help="Show the version (and source commit) and exit",
    )
    return parser
