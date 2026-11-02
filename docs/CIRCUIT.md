# Demo circuit: a blinking LED through the terminal block

The finished build does something you can see: when the red and blue wires are in the right terminals, the
green LED blinks. Sketch: `arduino/blink_led/blink_led.ino` (pin 9, 500 ms on / 500 ms off).

## Wiring

```
Arduino pin 9 ── 220 Ω ── red jumper ──► T2 ──┐
                                              │  green LED under the block
                                              │  long leg (anode, +) in T2
                                              │  short leg (cathode, −) in T3
Arduino GND ───────────── blue jumper ─► T3 ──┘
```

| From | Through | To |
|---|---|---|
| Arduino pin 9 | 220 Ω resistor | red jumper, into T2 |
| Arduino GND | — | blue jumper, into T3 |
| T2 | green LED, **long leg** | — |
| T3 | green LED, **short leg** | — |

The LED sits under the block, so the camera never has to judge it; the camera checks the red wire in T2 and
the blue wire in T3. If the LED is in backwards it stays dark: swap its legs.

## Current

Upper bound, ignoring the LED's own drop:

$$I = \frac{V}{R} = \frac{5.0\ \text{V}}{220\ \Omega} \approx 23\ \text{mA}$$

A green LED drops about 2 V, so the real current is nearer
$\frac{5.0 - 2.0}{220} \approx 14\ \text{mA}$: under the 20 mA a typical 5 mm LED is rated for continuous.
Even the 23 mA bound is well under the 40 mA absolute maximum per Arduino pin.

## Fallback: 2 × AA

No Arduino? Put two AA cells in series (3.0 V) in place of pin 9 and GND: + to the resistor, − to the blue
jumper. The LED lights steady instead of blinking, and dimmer:
$I \approx \frac{3.0 - 2.0}{220} \approx 4.5\ \text{mA}$. Still enough to see.
