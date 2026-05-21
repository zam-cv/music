# Markov Tunes

Generador de melodías por cadenas de Markov. Las matrices de transición se aprenden directamente de partituras reales (Bach, Mozart, Beethoven, folk irlandés) vía `music21.corpus`, y la síntesis usa FluidSynth + SoundFont para sonar como un piano real.

## Requisitos

- macOS / Linux
- Python ≥ 3.11
- [`uv`](https://docs.astral.sh/uv/)
- `fluid-synth` (libfluidsynth)

```sh
brew install fluid-synth
uv sync
```

En el primer arranque se descarga automáticamente un SoundFont (~151 MB) a `.cache/soundfont.sf2`.

## Uso

```sh
uv run python -m src.main
```

## Controles

| Tecla | Acción |
|-------|--------|
| `1`–`4` | Cambiar compositor (Bach, Mozart, Beethoven, Folk) |
| `o` | Alternar orden Markov 1 ↔ 2 |
| `␣` | Play / pausa |
| `+` / `-` | Acelerar / ralentizar tempo |
| `e` | Exportar 80 notas a WAV |
| `q` | Salir |

## Estructura

```
src/
  corpus.py   carga MIDI de music21.corpus por compositor
  markov.py   construye matriz de transición (orden 1 y 2) y genera secuencias
  audio.py    FluidPlayer + render WAV offline
  tui.py      interfaz textual minimalista
  main.py     entry point
```

Las secuencias de notas se cachean en `.cache/<compositor>.pkl` tras la primera carga.
