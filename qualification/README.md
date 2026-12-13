# Qualification files

- `reference-w128.json`, `reference-w1024.json`, `lite-reference.json`, `heidi-reference.json`,
  `compact-reference.json`: frozen references for the unchanged bots (legacy search, plain lite,
  Nelli 1.0, Heidi 1.1); unchanged by this release.
- `heidi12-reference.json` (Nelli 1.1, Python `LiteAgent(C1H, MODEL_V4)`) and
  `compact-reference-heidi12.json` (Heidi 1.2, WASM mode 4: the new network as the anchor only,
  VRPO3 the play-inference likelihood model, VRPO1 the rollouts) are generated from the network in
  `ai/models/vrpo4_final.pt` (sha256 0e980b4f3344...). They come from the final weights.
- `qualify*.py`, `package_lite.py`, `export_reference.py`, `run_reference.py`: the scripts the
  Dockerfile runs (see the Dockerfile for the exact commands).
- `heidi11-browser.json`, `browser-speed.json`, `hosted-heidi.json`: records of earlier releases.
- `heidi12-release.json`: this release's checks (browser, server, Linux image).
- `dan-reference.json`, `qualify_dan.py`: Dan 1.1 fixed NOLO roots (hosted worker, accepted-action checkpoints and restore), run in the final image.
- `nelli15-reference.json`: Nelli 1.5 (lite C1H on vrpo4sym_v1), checked by `qualify_heidi.py` in the final image.
- `compact-reference-heidi15.json`: Heidi 1.5 (compact controller mode 5, models/compact_sym, 64 worlds, PIB4) roots from the browser WASM, checked by `qualify_compact.py --mode 5` in the final image.
- `compact-reference-heidi16.json`: Heidi 1.6 (compact controller mode 7, models/compact_sym, 64 worlds, PIB4) roots from the browser WASM, checked by `qualify_compact.py --mode 7` in the final image.
- `compact-reference-nelli16.json`: Nelli 1.6 (compact controller mode 8, models/compact_sym, nine context words) roots from the browser WASM, checked by `qualify_compact.py --mode 8` in the final image.
- `compact-reference-nelli17.json`: Nelli 1.7 (compact controller mode 8 on models/compact_nelli17, P4 as role 2, nine context words) roots from the browser WASM, checked by `qualify_compact.py --mode 8` in the final image.
- `nelli17-hosted-reference.json`: hosted Nelli 1.7 (HostedLiteAgent c1h_look on P4, showing fix off), six deals, checked by `qualify_heidi.py` in the final image.
- `compact-reference-nelli18.json`: Nelli 1.8 (compact controller mode 8 with Sym2 on models/compact_nelli17, nine context words) roots from the browser WASM, checked by `qualify_compact.py --mode 8` in the final image.
- `nelli18-hosted-reference.json`: hosted Nelli 1.8 (HostedLiteAgent c1h_look_sym2 on P4, showing fix off), six deals, checked by `qualify_heidi.py` in the final image.
- `compact-reference-heidi18.json` / `compact-reference-heidi20.json`: Heidi 1.8 / Heidi 2.0 (compact controller mode 7 on models/compact_ha0 with the release settings) roots from the browser WASM, checked by `qualify_compact.py` in the final image.
- `compact-reference-nelli20.json`: Nelli 2.0 (mode 8, Sym2 and the sooli searches on models/compact_ha0, nine context words) roots from the browser WASM, checked by `qualify_compact.py` in the final image.
- `nelli20-hosted-reference.json`: hosted Nelli 2.0 (HostedLiteAgent c1h_look_sym2_sooli128 on A0, showing fix off), checked by `qualify_heidi.py` in the final image.
