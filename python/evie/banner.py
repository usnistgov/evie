"""ASCII art banner and greeting for EVIE."""

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from evie.terminal import ai_notice

LOGO = r"""
      ___                                    ___     
     /  /\          ___        ___          /  /\    
    /  /:/_        /__/\      /  /\        /  /:/_   
   /  /:/ /\       \  \:\    /  /:/       /  /:/ /\  
  /  /:/ /:/_       \  \:\  /__/::\      /  /:/ /:/_ 
 /__/:/ /:/ /\  ___  \__\:\ \__\/\:\__  /__/:/ /:/ /\
 \  \:\/:/ /:/ /__/\ |  |:|    \  \:\/\ \  \:\/:/ /:/
  \  \::/ /:/  \  \:\|  |:|     \__\::/  \  \::/ /:/ 
   \  \:\/:/    \  \:\__|:|     /__/:/    \  \:\/:/  
    \  \::/      \  \:::::|     \__\/      \  \::/   
     \__\/        \__\___/                  \__\/    
"""


def render_banner(console: Console, version: str, cwd: str,
                  last_session: str = "") -> None:
    """Print the EVIE startup banner."""
    lines = Text()
    lines.append(LOGO, style="accent.bold")
    lines.append("\n Ensemble Visualization and Imaging Environment\n", style="heading")
    lines.append(f" v{version}", style="muted")
    lines.append(f"\n cwd: {cwd}\n", style="muted")
    if last_session:
        lines.append(f"\n {last_session}\n", style="italic muted")

    console.print(Panel(lines, border_style="accent", expand=False))
    console.print(Text(ai_notice(indent=" ") + "\n", style="warning"))
    console.print(" Hello! I'm [accent.bold]Evie[/]. I help you analyze and compare shapes in images.\n")
