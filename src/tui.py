from __future__ import annotations

import numpy as np
from rich.console import Group
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.reactive import reactive
from textual.timer import Timer
from textual.widgets import Static

from src.audio import SOUNDFONT_PATH, FluidPlayer, render_sequence_wav
from src.corpus import COMPOSERS
from src.markov import MarkovModel, generate


# Paleta pastel por compositor
COMPOSER_COLORS: dict[str, str] = {
    "bach":      "#b8b5d8",   # periwinkle lavanda
    "mozart":    "#e8d5a8",   # crema cálida
    "beethoven": "#d8b0b8",   # rosa polvo
    "folk":      "#a8d0b8",   # menta suave
}

TEXT = "#cfcfcf"
DIM = "#888888"
FAINT = "#5a5a5a"

DENSITY_CHARS = " ·▁▂▃▄▅▆▇█"


def to_fullwidth(s: str) -> str:
    out: list[str] = []
    for c in s:
        o = ord(c)
        if 0x21 <= o <= 0x7e:
            out.append(chr(o - 0x21 + 0xff01))
        else:
            out.append(c)
    return "".join(out)


def density_char(p: float, p_max: float) -> str:
    if p_max <= 0 or p <= 0:
        return " "
    r = min(p / p_max, 1.0)
    idx = int(r * (len(DENSITY_CHARS) - 1))
    return DENSITY_CHARS[idx]


def fade_style(age: float, accent: str) -> str:
    if age <= 0.0:
        return f"bold {accent}"
    if age < 0.25:
        return TEXT
    if age < 0.55:
        return DIM
    return FAINT


class TitleBar(Static):
    pass


class NoteView(Static):
    pass


class HistoryView(Static):
    pass


class MatrixView(Static):
    pass


class StatusBar(Static):
    pass


class KeyHints(Static):
    pass


class MarkovTunesApp(App):
    CSS = """
    Screen {
        background: transparent;
        align: center middle;
    }

    #root {
        width: 110;
        height: auto;
        background: transparent;
    }

    TitleBar {
        height: 2;
        background: transparent;
        padding: 1 0 0 0;
        content-align: center middle;
    }

    #body {
        height: auto;
        background: transparent;
    }

    #left {
        width: 58;
        height: auto;
        background: transparent;
        padding: 0 4;
    }

    #right {
        width: 52;
        height: auto;
        background: transparent;
        padding: 1 4 0 2;
    }

    NoteView {
        height: 9;
        background: transparent;
        content-align: center middle;
    }

    HistoryView {
        height: 4;
        background: transparent;
        content-align: center middle;
        padding: 1 0;
    }

    StatusBar {
        height: 3;
        background: transparent;
        content-align: center middle;
        padding: 1 0 0 0;
    }

    KeyHints {
        height: 3;
        background: transparent;
        content-align: center middle;
        padding: 1 0 1 0;
    }

    MatrixView {
        background: transparent;
    }
    """

    BINDINGS = [
        ("space", "toggle_play", "play"),
        ("1", "composer('bach')", "bach"),
        ("2", "composer('mozart')", "mozart"),
        ("3", "composer('beethoven')", "beethoven"),
        ("4", "composer('folk')", "folk"),
        ("o", "toggle_order", "orden"),
        ("plus", "tempo_up", "+"),
        ("equals_sign", "tempo_up", "+"),
        ("minus", "tempo_down", "-"),
        ("e", "export_wav", "wav"),
        ("q", "quit", "salir"),
    ]

    composer_key: reactive[str] = reactive("bach")
    order: reactive[int] = reactive(1)
    tempo: reactive[float] = reactive(0.4)
    playing: reactive[bool] = reactive(True)

    def __init__(
        self,
        models: dict[tuple[str, int], MarkovModel],
        player: FluidPlayer,
    ) -> None:
        super().__init__()
        self.models = models
        self.history: list[str] = []
        self.player = player
        self._timer: Timer | None = None
        self._rng = np.random.default_rng()

    def compose(self) -> ComposeResult:
        with Container(id="root"):
            yield TitleBar()
            with Horizontal(id="body"):
                with Vertical(id="left"):
                    yield NoteView()
                    yield HistoryView()
                with Vertical(id="right"):
                    yield MatrixView()
            yield StatusBar()
            yield KeyHints()

    def on_mount(self) -> None:
        # ansi-dark usa los colores ANSI por defecto del terminal, lo que respeta
        # la transparencia del fondo configurada en el terminal del usuario.
        self.theme = "ansi-dark"
        self._refresh_title()
        self._refresh_note()
        self._refresh_history()
        self._refresh_matrix()
        self._refresh_status()
        self._refresh_hints()
        self._schedule_tick()

    # ---------- modelo actual ----------

    def _current_model(self) -> MarkovModel:
        return self.models[(self.composer_key, self.order)]

    def _accent(self) -> str:
        return COMPOSER_COLORS[self.composer_key]

    # ---------- render ----------

    def _refresh_title(self) -> None:
        text = Text(justify="center")
        text.append("·  ", style=self._accent())
        text.append("markov tunes", style=DIM)
        text.append("  ·", style=self._accent())
        self.query_one(TitleBar).update(text)

    def _refresh_note(self) -> None:
        current = self.history[-1] if self.history else "·"
        accent = self._accent()
        body = Text(justify="center")
        body.append(to_fullwidth(current), style=f"bold {accent}")
        body.append("\n")
        underline_len = max(len(current) * 2, 2)
        body.append("─" * underline_len, style=FAINT)
        self.query_one(NoteView).update(body)

    def _refresh_history(self) -> None:
        view = self.query_one(HistoryView)
        # Mostrar hasta 6 notas anteriores (sin la actual), ajustado al ancho del panel
        past = self.history[:-1][-6:] if len(self.history) > 1 else []
        if not past:
            view.update(Text("·", style=FAINT, justify="center"))
            return
        n = len(past)
        text = Text(justify="center")
        for i, note in enumerate(past):
            age = (n - 1 - i) / max(n - 1, 1)
            text.append(note, style=fade_style(age, self._accent()))
            if i < n - 1:
                text.append("   ·   ", style=FAINT)
        view.update(text)

    def _refresh_matrix(self) -> None:
        model = self._current_model()
        accent = self._accent()

        # Top-8 notas por frecuencia (suma de probabilidad entrante)
        if model.order == 1:
            freq = model.matrix.sum(axis=0)
        else:
            freq = model.matrix.sum(axis=0)
        top_idx = np.argsort(freq)[::-1][:8]
        focus = [model.states[i] for i in top_idx]

        # Submatriz a mostrar
        if model.order == 1:
            sub = np.array([[model.matrix[a, b] for b in top_idx] for a in top_idx])
            sub_title = "P(j | i)"
        else:
            ns = len(model.states)
            sub = np.zeros((len(top_idx), len(top_idx)))
            for ri, b in enumerate(top_idx):
                col_acc = np.zeros(ns)
                for a in range(ns):
                    col_acc += model.matrix[a * ns + b]
                col_acc /= ns
                for ci, c in enumerate(top_idx):
                    sub[ri, ci] = col_acc[c]
            sub_title = "P(c | ·, b)"

        p_max = float(sub.max()) if sub.size else 1.0

        lines: list[Text] = []

        title = Text()
        title.append("matriz   ", style=DIM)
        title.append(sub_title, style=accent)
        title.append(f"   orden {model.order}", style=FAINT)
        lines.append(title)
        lines.append(Text(""))

        header = Text()
        header.append("      ", style=DIM)
        for s in focus:
            header.append(f"{s:>4}", style=DIM)
        lines.append(header)
        lines.append(Text(""))

        for ri, src in enumerate(focus):
            row = Text()
            row.append(f"{src:>4}  ", style=DIM)
            for ci in range(len(focus)):
                ch = density_char(sub[ri, ci], p_max)
                row.append(f"  {ch} ", style=accent)
            lines.append(row)

        lines.append(Text(""))
        legend = Text()
        legend.append("  ", style="")
        legend.append("· ▁ ▂ ▃ ▄ ▅ ▆ ▇ █", style=accent)
        legend.append("   menor → mayor probabilidad", style=FAINT)
        lines.append(legend)

        self.query_one(MatrixView).update(Group(*lines))

    def _refresh_status(self) -> None:
        spec = COMPOSERS[self.composer_key]
        accent = self._accent()
        bpm = int(60 / self.tempo)
        text = Text(justify="center")
        text.append(spec.label.lower(), style=f"bold {accent}")
        text.append("   ·   ", style=FAINT)
        text.append(spec.style.lower(), style=DIM)
        text.append("   ·   ", style=FAINT)
        text.append(f"orden {self.order}", style=DIM)
        text.append("   ·   ", style=FAINT)
        text.append(f"♩ {bpm}", style=DIM)
        if not self.playing:
            text.append("   ·   ", style=FAINT)
            text.append("pausa", style=accent)
        self.query_one(StatusBar).update(text)

    def _refresh_hints(self) -> None:
        items = [
            ("1-4", "compositor"),
            ("o", "orden"),
            ("␣", "play"),
            ("±", "tempo"),
            ("e", "wav"),
            ("q", "salir"),
        ]
        text = Text(justify="center")
        for i, (key, label) in enumerate(items):
            text.append(key, style=f"bold {TEXT}")
            text.append(" ", style=DIM)
            text.append(label, style=DIM)
            if i < len(items) - 1:
                text.append("    ", style=DIM)
        self.query_one(KeyHints).update(text)

    # ---------- loop de generación ----------

    def _schedule_tick(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        if self.playing:
            self._timer = self.set_interval(self.tempo, self._tick)

    def _tick(self) -> None:
        model = self._current_model()
        if len(self.history) < model.order:
            seed = generate(model, model.order, self._rng)
            self.history.extend(seed)
        else:
            need = self.history[-model.order :]
            row = model.row_for(need)
            idx = self._rng.choice(len(model.states), p=row)
            self.history.append(model.states[idx])

        self._refresh_note()
        self._refresh_history()
        self.player.play(self.history[-1], self.tempo * 0.95)

    # ---------- acciones ----------

    def action_toggle_play(self) -> None:
        self.playing = not self.playing
        if not self.playing:
            self.player.stop()
        self._schedule_tick()
        self._refresh_status()

    def action_composer(self, key: str) -> None:
        if key not in COMPOSERS:
            return
        self.composer_key = key
        self.history.clear()
        self.player.set_instrument(COMPOSERS[key].gm_preset)
        self._refresh_title()
        self._refresh_note()
        self._refresh_history()
        self._refresh_matrix()
        self._refresh_status()

    def action_toggle_order(self) -> None:
        self.order = 2 if self.order == 1 else 1
        self.history.clear()
        self._refresh_note()
        self._refresh_history()
        self._refresh_matrix()
        self._refresh_status()

    def action_tempo_up(self) -> None:
        self.tempo = max(0.12, self.tempo - 0.05)
        self._schedule_tick()
        self._refresh_status()

    def action_tempo_down(self) -> None:
        self.tempo = min(1.2, self.tempo + 0.05)
        self._schedule_tick()
        self._refresh_status()

    def action_export_wav(self) -> None:
        model = self._current_model()
        notes = generate(model, 80, self._rng)
        path = f"melody_{self.composer_key}_order{self.order}.wav"
        spec = COMPOSERS[self.composer_key]
        try:
            render_sequence_wav(notes, self.tempo, SOUNDFONT_PATH, path, spec.gm_preset)
            self.notify(f"exportado · {path}", severity="information")
        except Exception as e:
            self.notify(f"error exportando: {e}", severity="error")
