// Assemvio demo circuit: blink the green LED on the terminal block (see docs/CIRCUIT.md).
// Pin 9 -> 220 ohm -> red jumper (T2) -> LED long leg; LED short leg -> T3 -> blue jumper -> GND.

const int LED_PIN = 9;
const unsigned long HALF_PERIOD_MS = 500;   // 500 ms on, 500 ms off: 1 Hz

void setup() {
  pinMode(LED_PIN, OUTPUT);
}

void loop() {
  digitalWrite(LED_PIN, HIGH);
  delay(HALF_PERIOD_MS);
  digitalWrite(LED_PIN, LOW);
  delay(HALF_PERIOD_MS);
}
