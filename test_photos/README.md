# test_photos

Real photos of the printed paper board (`scripts/make_paper_board.py`, `config/board_paper.json`), with
what is truly in each zone, for tuning zones and color thresholds and for measuring the segmenter.

`truth.json` maps photo file name -> `{zone: part}`. List only occupied zones; a zone that isn't listed
is empty. Zones are `T1`-`T6`. Parts use the segmenter's names (`"red wire"`, `"black wire"`,
`"blue wire"`, `"green wire"`, `"yellow wire"`, `"diode"`). The `example_*` entries are a template:
replace them with your real photo names once the photos are in this folder.
