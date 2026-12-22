[![ApexChess — One board, two ways to explore a position.](docs/spotlight/cover.png)](https://hammadshakeelai.github.io/apex-chess-engine/)

![Python · UCI · Chess engineering](docs/spotlight/badges.svg)

# ApexChess

Play against a browser opponent or send a position to the Python engine through the Universal Chess Interface. The two paths make it possible to study the same position from the board and the command line.

**[Open the arena](https://hammadshakeelai.github.io/apex-chess-engine/)** · [Local setup](#local-setup) · [Architecture](#architecture) · [Full guide](GUIDE.md)

[![The hosted arena with Stockfish selected as the browser opponent.](docs/spotlight/preview.png)](https://hammadshakeelai.github.io/apex-chess-engine/)

_The hosted arena with Stockfish selected as the browser opponent._

## Separate the arena from the engine

To exercise the Python engine, start the process below and enter `uci`, `isready`, `position startpos` and `go depth 3` on separate lines. Look for the engine’s `bestmove` response.

[Browser code](web/app.js) · [Python engine](src/engine/) · [Board tests](tests/test_board.py)

> The Stockfish label in the browser is not an Elo measurement for the Python engine. A strength comparison needs a named opponent, time control, opening set, hardware and game records.

## Local setup

Use a Python virtual environment for the engine. To serve just the board, run `python -m http.server 8000 --bind 127.0.0.1 --directory web`.

```sh
python -m pip install -r requirements.txt
python -m src.engine.uci
```

<details>
<summary>Run a project check</summary>

```sh
python -m unittest discover -s tests -v
```

</details>

## Architecture

```mermaid
flowchart LR
    A["UCI position"] --> B["Board state"] --> C["Search"] --> D["Best move"]
    C --> E[Position evaluation]
    E --> C
    style B fill:#f4ce89,color:#102032,stroke:#516172
```

| Follow the implementation | Source |
|---|---|
| UCI protocol | [`src/engine/uci.py`](src/engine/uci.py) |
| Search logic | [`src/engine/search.py`](src/engine/search.py) |
| Position scoring | [`src/engine/evaluator.py`](src/engine/evaluator.py) |

---

[Full technical guide](GUIDE.md) · [License](LICENSE)
