from __future__ import annotations

import sys

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TransferSpeedColumn,
)

from src.audio import SOUNDFONT_PATH, SOUNDFONT_URL, FluidPlayer, ensure_soundfont
from src.corpus import COMPOSERS, load_composer
from src.markov import MarkovModel, build_model
from src.tui import MarkovTunesApp


def precompute(console: Console) -> dict[tuple[str, int], MarkovModel]:
    models: dict[tuple[str, int], MarkovModel] = {}
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=False,
    ) as progress:
        for spec in COMPOSERS.values():
            task = progress.add_task(f"Cargando [cyan]{spec.label}[/]…", total=spec.max_pieces)

            def cb(_key: str, done: int, total: int, task_id=task) -> None:
                progress.update(task_id, completed=done, total=total)

            sequences = load_composer(spec, progress=cb)
            progress.update(task, description=f"[green]✓[/] {spec.label}  ({len(sequences)} piezas)")

            for order in (1, 2):
                models[(spec.key, order)] = build_model(sequences, order=order)
    return models


def fetch_soundfont(console: Console) -> bool:
    if SOUNDFONT_PATH.exists() and SOUNDFONT_PATH.stat().st_size > 1024 * 1024:
        size_mb = SOUNDFONT_PATH.stat().st_size / 1024 / 1024
        console.print(f"[green]✓[/] SoundFont en caché ([dim]{size_mb:.0f} MB[/])\n")
        return True

    console.print(f"[yellow]Descargando SoundFont (primer arranque)[/] · {SOUNDFONT_URL}\n")
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]descargando soundfont"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("downloading", total=None)

        def cb(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total or None)

        try:
            ensure_soundfont(progress=cb)
        except Exception as e:
            console.print(f"\n[red]Error descargando SoundFont:[/] {e}")
            console.print(f"\nDescárgalo manualmente desde:\n  [cyan]{SOUNDFONT_URL}[/]")
            console.print(f"y guárdalo en:\n  [cyan]{SOUNDFONT_PATH}[/]\n")
            return False
    console.print()
    return True


def main() -> int:
    console = Console()
    console.print("\n[bold magenta]♪ Markov Tunes ♪[/]  —  Generador de melodías con cadenas de Markov\n")

    if not fetch_soundfont(console):
        return 1

    console.print("[dim]Precomputando matrices de transición desde corpus reales…[/]\n")
    models = precompute(console)

    console.print("\n[dim]Inicializando audio (FluidSynth)…[/]")
    try:
        player = FluidPlayer(SOUNDFONT_PATH)
    except Exception as e:
        console.print(f"[red]Error iniciando FluidSynth:[/] {e}")
        return 1
    console.print("[green]✓[/] Audio listo. Iniciando TUI…\n")

    try:
        app = MarkovTunesApp(models, player)
        app.run()
    finally:
        player.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
