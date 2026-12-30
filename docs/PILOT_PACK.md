# Pilot pack: worker screen, wire-list jobs, unit records

**Why.** A small shop needs to see what to do at a glance, set a job up from the spreadsheet it already has, and
keep proof of what was built. Picked by the builder on Dec 30, 2026, over building only the screen or waiting for shop calls.

**How it fits.** `Mentor` still decides everything. It now tells one observer what happened (`Mentor._tell`: plan,
check, done, finished). `WorkerScreen` draws from that and `UnitRecords` writes from it. An observer that fails is
logged and never stops a build. The checker is untouched.

**Approaches considered.** A browser app would look richer and run on a tablet, but adds a server and a second
event loop before any shop has asked for it. Drawing in the existing window keeps one program and one key loop, so
that is what this does. The screen's words come from `WorkerScreen.card`, which a browser version could reuse.

**Rules**

- Not sure never looks like a pass: its own word, mark and colour, and the holes it can't read are marked.
- A wire-list row that can't be checked is refused by row number, never dropped or guessed.
- A record says who settled each step (camera, worker or lead) and what Assemvio does not check.
- An earlier unit's record is never overwritten. Records never hold a worker's name.

## A lead settles a "not sure"

`python scripts/leads.py add "Maria"` asks for a PIN (4 to 8 digits). When a check comes back "not sure", `o` opens the
lead's panel: PIN, then `y` (it is right) or `x` (it is wrong, back to the worker). Esc leaves.

- Only the terminals the camera was not sure of are settled. A wrong wire elsewhere in the same look is still wrong.
- It is never shown or stored as a camera pass. The hole gets an L, the step and the unit turn purple, and the unit's
  result is `PASSED WITH LEAD APPROVAL`. The record keeps the lead's name, the time, what the camera said and the
  photo, for "wrong" as well as "right".
- Nothing passes on the key press. A fresh look follows, and the rest of the board is judged on that one.
- The approval holds for the unit's later steps, or the lead would be called again at every one, but only while the
  hole looks as it did when they approved it ([WIRE_MEMORY.md](WIRE_MEMORY.md)). It also ends when both checks agree the
  terminal is wrong or empty, either check names a new part or a new doubt there, the plan changes what belongs there,
  the camera drops out, or the next unit starts. The record keeps the approval, with when and why it ended.
- Not offered when something moved during the check, or when the camera can't find the connector: check again instead.
- Only typed keys reach the panel. Voice must never call `Mentor.approve` or `Mentor.reject`.
- The PIN keeps people honest. It is not security: whoever can open `config/leads.json` can work it out.

![Lead deciding](images/lead_decides.png)
![Finished with a lead's approval](images/lead_finished.png)

**Left out.** Languages, reading printed wire numbers, editing jobs on screen.

![Wrong](images/worker_wrong.png)
![Not sure](images/worker_not_sure.png)
