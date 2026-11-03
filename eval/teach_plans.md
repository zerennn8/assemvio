# Teach plans

For each round the expert builds the plan once, in learn mode (`python scripts/mentor_demo.py`), presses L, types the narration, and copies the saved plan. Run each round with `python scripts/mentor_demo.py --plan eval\plan_<X>.json`.

Every eval\plan_<X>.json is already written by `python eval/make_n40.py` straight from the schedule (no paid call). Teaching a round is optional: its Copy-Item line replaces that file with what learn mode saw.

Rounds A-L: red + blue (the N = 40 numbers).

## Round A

Build on the empty block: red wire in terminal 6; blue wire in terminal 3.

Press L, type: `red wire into terminal 6, then blue wire into terminal 3.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_A.json
```

## Round B

Build on the empty block: red wire in terminal 4; blue wire in terminal 2.

Press L, type: `red wire into terminal 4, then blue wire into terminal 2.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_B.json
```

## Round C

Build on the empty block: red wire in terminal 3; blue wire in terminal 6.

Press L, type: `red wire into terminal 3, then blue wire into terminal 6.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_C.json
```

## Round D

Build on the empty block: red wire in terminal 3; blue wire in terminal 1.

Press L, type: `red wire into terminal 3, then blue wire into terminal 1.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_D.json
```

## Round E

Build on the empty block: red wire in terminal 2; blue wire in terminal 4.

Press L, type: `red wire into terminal 2, then blue wire into terminal 4.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_E.json
```

## Round F

Build on the empty block: red wire in terminal 6; blue wire in terminal 5.

Press L, type: `red wire into terminal 6, then blue wire into terminal 5.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_F.json
```

## Round G

Build on the empty block: red wire in terminal 5; blue wire in terminal 1.

Press L, type: `red wire into terminal 5, then blue wire into terminal 1.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_G.json
```

## Round H

Build on the empty block: red wire in terminal 2; blue wire in terminal 5.

Press L, type: `red wire into terminal 2, then blue wire into terminal 5.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_H.json
```

## Round I

Build on the empty block: red wire in terminal 2; blue wire in terminal 7.

Press L, type: `red wire into terminal 2, then blue wire into terminal 7.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_I.json
```

## Round J

Build on the empty block: red wire in terminal 5; blue wire in terminal 4.

Press L, type: `red wire into terminal 5, then blue wire into terminal 4.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_J.json
```

## Round K

Build on the empty block: red wire in terminal 7; blue wire in terminal 4.

Press L, type: `red wire into terminal 7, then blue wire into terminal 4.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_K.json
```

## Round L

Build on the empty block: red wire in terminal 2; blue wire in terminal 6.

Press L, type: `red wire into terminal 2, then blue wire into terminal 6.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_L.json
```

Rounds M-P (optional, yellow; scored on their own from eval/rounds_yellow.csv).

## Round M

Build on the empty block: red wire in terminal 5; blue wire in terminal 3; yellow wire in terminal 2.

Press L, type: `red wire into terminal 5, then blue wire into terminal 3, then yellow wire into terminal 2.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_M.json
```

## Round N

Build on the empty block: red wire in terminal 6; blue wire in terminal 3; yellow wire in terminal 2.

Press L, type: `red wire into terminal 6, then blue wire into terminal 3, then yellow wire into terminal 2.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_N.json
```

## Round O

Build on the empty block: red wire in terminal 6; blue wire in terminal 5; yellow wire in terminal 1.

Press L, type: `red wire into terminal 6, then blue wire into terminal 5, then yellow wire into terminal 1.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_O.json
```

## Round P

Build on the empty block: red wire in terminal 4; blue wire in terminal 2; yellow wire in terminal 6.

Press L, type: `red wire into terminal 4, then blue wire into terminal 2, then yellow wire into terminal 6.`

Then save it:

```powershell
Copy-Item config\plan_learned.json eval\plan_P.json
```
