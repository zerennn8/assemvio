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
- A record says who settled each step (camera or worker) and what Assemvio does not check.
- An earlier unit's record is never overwritten. Records never hold a worker's name.

**Left out.** Supervisor override for "not sure", languages, reading printed wire numbers, editing jobs on screen.

![Wrong](images/worker_wrong.png)
![Not sure](images/worker_not_sure.png)
