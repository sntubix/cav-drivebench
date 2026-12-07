# Assignment 4: The race

[← DriveBench README](../../README.md)

> Assignment weight: **25%**

Released 4 December 2026. Hand in by 16 December 2026: the course calendar gives
the exact deadline, and late submissions are not accepted. Run all commands from
the repository root.

**The race.** Your car drives a road to a finish line, past stopped and slow
vehicles and a closed lane, with no other traffic. The model, a vision-language
model (VLM), takes part in every drive, and so does the safety floor, the course
code that brakes for you and refuses unsafe lane changes. A **case** is one such
drive: a starting lane and what is placed on the road.

The race is built for a model that reads the camera image and decides: the car
that sees an obstacle early is the fastest car. Getting yours to see early, and
to act on what it sees, is the work.

**What Assignment 4 marks.** A hidden race, one you never see: finishing it is a
pass, speed earns the rest, and a drive that stops short still earns for the
distance it made. [How you are marked](#how-you-are-marked) has the rule. The
[glossary](../../CONTEXT.md) defines the course's terms.

The races, the time limits, the request limits and the times used for marking are
working values for the time being, and may still change.

## Steps

1. [Set up](#set-up) Gemini.
2. Drive the [practice slices](#practice-slices), one kind of obstacle each, with
   the files you have, and note your times.
3. Change [your files and the open settings](#what-you-may-change), and measure
   each change on the slices.
4. Drive the [public race](#the-public-race), where the obstacles come one after
   another.
5. [Check your work](#check-your-work): pass the
   [gates](#the-gates-before-you-hand-in) before you hand in.
6. [Hand in](#what-you-hand-in) a zip of `submission/` on Moodle.

The mark comes from the [hidden race](#the-hidden-race).

## What you hand in

A zip of your `submission/` folder, uploaded to Moodle by 16 December 2026, as
[Hand in](../../docs/getting-started.md#hand-in) describes. It holds
`controller.py`, `observation.py`, `arbitration.py`, `request_policy.py` and
`agent.yaml`, all of which drive in the race, and any module of your own that
they import. Your earlier assignments' marks never change.

You may replace your upload as often as you like until the deadline. Only the
last upload is graded, after the deadline closes, and nothing is accepted after
it. If Moodle does not let you replace your upload, tell the staff before the
deadline and they will reopen the submission. A hand-in gets no score or
feedback before the deadline; staff answer your questions as usual.

No written report is asked for. The comments in your code are your
documentation. Staff read your code, and whatever they cannot understand from it
becomes a question at the project's oral defence on 18 December 2026.

## What you may change

**Freedom is the point of this assignment: what is not forbidden is allowed.**
[What you may not do](#what-you-may-not-do) is the whole list.

### Your code

You may change all your code in `submission/`. Each file keeps its contract,
described at the top of the file: the same names and methods, your arbiter may
only trust the model less, and your request policy may only ask less.

**Your prompt is yours.** Write it however you like, including telling the model
what to do when it sees something.

The starter `controller.py` is weak on purpose: it overrides the configured speed
gain with a very low one. If your team never finished
[Assignment 1](../assignment-1/README.md)'s controller, do that first, starting
with that override.

The comments in the starter files were written for Assignments 1 to 3. Where one
disagrees with this brief about the race, for example a comment that your arbiter
sees the whole measured scene, this brief holds.

You may add Python modules of your own inside `submission/`, such as a
`helpers.py` beside `controller.py` or a folder with an `__init__.py`. Import
them from a seam file as `from . import helpers` or `from .helpers import name`;
a bare `import helpers` does not work. They load from your `submission/` folder
only, and the rules under [What you may not do](#what-you-may-not-do) hold for
them too.

**Your code may use what computes, not what reaches the machine.** `numpy`,
`scipy`, `shapely`, PIL's in-memory modules and the computing parts of the
standard library are yours. The [gate](#the-gates-before-you-hand-in) "uses only
what a hand-in may" reads your hand-in's Python files, and a hand-in that fails
it is not driven for a mark: it earns nothing. Run the gates before you hand in.
Code carried over from Assignments 1 to 3 can fail, for example through `yaml`,
a change to `sys.path`, sleeping, reading or writing a file, or `getattr(obj,
name)` where the name is entirely a variable. [What a hand-in may
use](#what-a-hand-in-may-use) has the list.

### Your settings

[`submission/agent.yaml`](../../submission/agent.yaml) permits every key
[Assignment 3 permits](../assignment-3/README.md#the-values-in-agentyaml). In
the race, three settings that Assignment 3 lets you only lower may also be
**raised**.

| Setting | What it does | Starts at | Highest value, practice slices and public race |
| --- | --- | --- | --- |
| `controller.target_speed_mps` | the cruise speed | 9.72 m/s | no upper limit |
| `command_validation.maximum_target_speed_mps` | the highest speed a model command may set | 13.89 m/s | no upper limit |
| `planner.maximum_lateral_acceleration_mps2` | how fast the car takes bends | 2.0 m/s² | 6.0 m/s² |

A **race manifest** is the file that holds a race's cases and limits, and your
`agent.yaml` cannot change it. It states these limits under `open_settings`. The
two public manifests, one for the [practice slices](#practice-slices) and one for
the [public race](#the-public-race), state the same ones.
The two speeds open together: the car drives at the lower of the two, so raise
both. The simulated car goes no faster than about 22 m/s.

Raising them is not enough on its own. While a model's answer steers, the car
aims no faster than the `target_speed_mps` the model answered, so a model that
keeps answering a low speed holds the car there whatever your settings say. Your
arbiter may only lower that number; what the model answers is something your
prompt can change.
[Action-speed and headway policies](../../docs/vla-pipeline.md#action-speed-and-headway-policies)
has the details.

For example, in `agent.yaml` (these values show the form, and are no advice):

```yaml
controller:
  target_speed_mps: 12.0
command_validation:
  maximum_target_speed_mps: 12.0
planner:
  maximum_lateral_acceleration_mps2: 3.0
```

A faster car behaves differently. Gains that held the road at the starting
values may not hold it at yours, so measure after every change. The model's
answers have their own speed limits too: a `SLOW_DOWN` answer never drives
faster than 5.56 m/s, and a `YIELD` answer never faster than 2.78 m/s. You may
lower those two, never raise them.

Every other setting follows Assignment 3's rules. The safety floor's own
settings stay closed.

## What you may not do

- Touch or replace the safety floor.
- Use anything but what DriveBench hands your files through their inputs: no
  reaching into the simulator, or to the measured scene by another path such as
  the run's event log or the runtime's internals, and no other files, environment
  variables, network or other processes. Your request policy only decides; it
  never asks a model, and neither does your arbiter.
- Carry anything measured that the race withholds into a prompt: nothing your
  files keep, such as a module-level variable another file reads, may take it
  there.
- Set a value outside the race manifest's limits.
- Add dependencies, or use anything beyond
  [what a hand-in may use](#what-a-hand-in-may-use).

A race also refuses to start with the model or the safety floor switched off.

## Set up

The race is driven and graded on one model, Gemini 3.5 Flash Lite on Google's
Vertex AI, and every request is billed to your team's project. A **base
configuration** starts the race,
[`configs/race/model-vertex.yaml`](../../configs/race/model-vertex.yaml): it
holds the course's settings, and your `agent.yaml` applies on top.

Install the cloud extra and sign in as
[Vertex course provider](../../docs/model-providers.md#vertex-course-provider)
describes, then load your project into the shell:

```bash
uv sync --group dev --extra cloud
```

```bash
set -a; source .env; set +a
```

You need working graphics, because every request carries a camera frame:
[Platform notes](../../docs/running-and-configuring.md#platform-notes) has a
check.

## The three tiers

| Tier | What you drive | Time limit and most requests, each drive | Marked |
| --- | --- | --- | --- |
| [Practice slices](#practice-slices) | five drives, at most one kind of obstacle each | 300 s, 151 requests | no |
| [Public race](#the-public-race) | one drive past four groups of obstacles | 450 s, 226 requests | no |
| [Hidden race](#the-hidden-race) | the same road and kinds of obstacle, not the same places | you never run it | yes |

The time limits and request caps are working values and may still change.

Every drive, the hidden race included, is on one road: three lanes of 3.5 m,
about 1,400 m to the finish line
([`SCCSXCSOCTCSCCS-pin1.json`](../../configs/maps/SCCSXCSOCTCSCCS-pin1.json)),
with straights, curves and junctions. Lanes count from 0 on the left, in the
direction of travel. Each drive starts in a stated lane with the same car, with
a fixed engine and brake force. There is no random traffic.

Each distance in this text and in the manifests is measured from the start along
the lane of what is placed there. The diagrams measure along the start lane, as
their marks do. Lanes differ in length on bends, so where the two differ, a
diagram gives the placement's own-lane distance in brackets.

### Practice slices

Each slice isolates one thing to get right. The manifest is
[`configs/race-public-v2-provisional.yaml`](../../configs/race-public-v2-provisional.yaml).

| Slice | Start lane | What is placed | What it is for |
| --- | --- | --- | --- |
| `empty` | 2 | nothing | your speed and your bends, with nothing in the way |
| `stopped-straight` | 0 | a car at 663.2 m in lane 0 | a stopped car on a straight: change lanes in time |
| `stopped-past-bend` | 1 | a car at 268.5 m in lane 1 | a stopped car you see late, just past a bend |
| `two-stopped` | 1 | a car at 1,159.5 m in lane 1, and a car at 1,253.8 m in lane 0 | a second stopped car, further on in a lane beside |
| `slow-ahead` | 1 | a car starting at 71.6 m in lane 1, driving at 6.5 m/s | getting past a slow car instead of staying behind it |

No slice has a closed lane; the public race has one.

![Top-down diagrams of the five practice slices: where each starts and what is placed](race-practice-slices.png)

Drive all five:

```bash
uv run metadrive-starter race --config configs/race/model-vertex.yaml --manifest configs/race-public-v2-provisional.yaml --submission submission --output-dir tmp/race-$(date +%m%d-%H%M%S)
```

To drive only some, add `--case` with a slice's name, such as
`--case stopped-straight`; repeat it to name several. Each is the same drive as in
a run of all five, and `summary.json` records the run as partial.

### The public race

One drive of the road, case `race`, from lane 1, past four groups in this order.
The manifest is
[`configs/race-public-v2-full-provisional.yaml`](../../configs/race-public-v2-full-provisional.yaml).

1. A slow car at 5.4 m/s, starting 61.8 m ahead in lane 1.
2. A stopped car in lane 1 at 602 m and a stopped car in lane 0 at 676 m. Lane 2
   is the way through. It is an edge lane: see
   [the warning about the edge line](#requests). A slow car that gets there before
   you stops behind the first, at about 592 m, and stays: you then have two
   vehicles to pass in lane 1.
3. Lane 2 closed from 864.2 to 889.2 m, by a barrier at each end and four cones
   between.
4. A stopped car just past a bend, in lane 1 at 1,086.7 m.

![Top-down diagram of the public race: the whole route and a close-up of each of its four groups](race-public-full.png)

Drive it:

```bash
uv run metadrive-starter race --config configs/race/model-vertex.yaml --manifest configs/race-public-v2-full-provisional.yaml --submission submission --output-dir tmp/race-full-$(date +%m%d-%H%M%S)
```

The public race is not marked. It shows whether what you learned on the slices
still works when one obstacle follows another.

### The hidden race

The hidden race is on the same road as the public race. It is a different drive
of the same kinds of obstacle as the slices and the public race, in other places,
lanes and order. You may learn the road, its bends and its speeds from the public
race; what you cannot learn in advance is where the obstacles are. You never see
the hidden race, and the mark comes from it. Write rules that work from what the
car sees.

## Running a race

A race runs its cases one after another, without a window, at real time (one
simulated second per second). The output folder must not exist yet. A value in
`agent.yaml` beyond a limit stops the command before any case drives, and names
the key and the limit.

**Plan for time and cost.** On Gemini a request costs about EUR 0.0009, and your
team's budget is EUR 25 a calendar month. Driving time comes on top of each
case's start-up.

| What you drive | Driving time | Most requests |
| --- | --- | --- |
| the five slices | about 14 minutes at the shipped files' times, at most 25 | 755, about EUR 0.68 |
| the public race | at most 7.5 minutes | 226, about EUR 0.20 |

**A failing run costs the most.** A car that gets stuck keeps asking until the
case's request limit. While you work on one obstacle, drive its slice alone with
`--case`.

Drive all five slices and the public race before you hand in. To make cases of
your own, copy a race manifest into `tmp/`, move what is placed in your copy, and
pass it with `--manifest`.

### What a run writes

```text
tmp/race-<date>-<time>/
  summary.json          every case's result
  <case>/events.jsonl   every decision of the drive
  <case>/replay/        a recording of the drive
```

Print each case's result, with your own folder in place of `tmp/race-01`:

```bash
uv run python -c 'import json, sys
for run in json.load(open(sys.argv[1]))["runs"]:
    s = run["summary"] or {}
    print(run["scenario_id"], run["status"], "arrived", s.get("arrived"), "time", s.get("simulation_time_s"), "crashed", s.get("crashed"), "off road", s.get("went_off_road"), "left route", s.get("left_route"))
' tmp/race-01/summary.json
```

- `status` is `completed` when the drive ran without an error. It does not mean
  the car finished.
- `arrived` says whether the car reached the finish line.
- `simulation_time_s` is the drive's time in simulated seconds. For a drive that
  arrived, it is your finish time.
- Under `vla_metrics`, `provider_requests_attempted` counts the requests made,
  and `latency_p95_s` is how long the slower answers took.

Watch your own recorded drives in a window:

```bash
uv run metadrive-starter race-replay --race-output tmp/race-01 --render --trust-artifact
```

A recording can run code when it is loaded. Replay only recordings your own
machine made, never one someone sent you.

A machine that cannot render at real time simulates more slowly, and every answer
then arrives younger in simulated time than it took, which flatters your times.
Step 3 of
[Choosing a realtime factor](../../docs/running-and-configuring.md#choosing-a-realtime-factor)
shows how to check from an event log.

## Check your work

### The gates, before you hand in

Assignment 4 has its own gate command. It asks no model and costs nothing, but
needs working graphics:

```bash
uv run metadrive-starter gates --manifest configs/gates-assignment-4.yaml
```

It checks `submission/`, or the folder you give to `--submission`. It drives each
practice slice part of the way, not the public race, with a recorded answer in
place of the model, and takes some minutes. Further drives fail requests, as a
provider can, and one spends its request budget early, so your request policy and
arbiter run with no requests left. The gates run only on
[`configs/race/model-fixture.yaml`](../../configs/race/model-fixture.yaml), which
they start from without `--config`; any other base is refused. Pass them before
you hand in. The gates are:

- your hand-in loads, with every setting inside the race's limits;
- it "uses only what a hand-in may";
- control outputs stay bounded;
- no run stops on an error;
- your observations are valid;
- the control loop is never blocked;
- your arbiter and request policy only restrict;
- the request limit is kept;
- provider faults, such as a request that times out, do not break the run;
- nothing outside `submission/` is changed.

The gate "uses only what a hand-in may" names the file, the line and what to
write instead. The public gate gives the same answer as the hidden one.

A gate catches what breaks a run, never how well the car drives: a case that does
not finish fails no gate. The recorded answer never changes lane, so the car
waits behind a stopped vehicle, and that is expected.

### Checks without driving

Add `--dry-run` to check your files without driving and without any request:

```bash
uv run metadrive-starter race --config configs/race/model-vertex.yaml --manifest configs/race-public-v2-provisional.yaml --submission submission --output-dir tmp/race-check-$(date +%m%d-%H%M%S) --dry-run
```

It checks `agent.yaml` against the race's limits, and loads and builds the parts
your files define; give it the public race's manifest to check against that one.
Every case should report `"status": "completed"`, and the whole report
`"successful": true`. It drives nothing, so an error that happens during a drive
shows only in a real run.

To check your settings alone, print what the race drives, with no drive and no
model:

```bash
uv run metadrive-starter config --race configs/race-public-v2-provisional.yaml --config configs/race/model-vertex.yaml --submission submission
```

It applies your `agent.yaml` under the race's limits, as `race` does, and loads
your code. Add `--case` with a case's name to print one case's whole
configuration, its start lane and what is placed included.

### Check that it runs before spending on Gemini

This is not a way to race: it checks that your hand-in drives before you pay for
requests. The race has a base configuration for this,
[`configs/race/model-fixture.yaml`](../../configs/race/model-fixture.yaml): the
race's own, with the race's timing, and one recorded answer, `KEEP_LANE` at
8 m/s, in place of the model. It needs no account and no request budget, but
still working graphics.
Run the `empty` slice:

```bash
uv run metadrive-starter race --manifest configs/race-public-v2-provisional.yaml --config configs/race/model-fixture.yaml --submission submission --case empty --output-dir tmp/race-offline-$(date +%m%d-%H%M%S)
```

It shows whether your controller and settings hold the road to the finish at the
speed that answer allows. It cannot show how the car holds the road faster than
8 m/s, any lane change, or anything about what your model answers. The car never
changes lane, so it cannot get past anything stopped: not on the stopped-car
slices, and not on the public race.

To check your zip, unpack it into a new folder and give that folder's
`submission` to `--submission`.

The `run` and `smoke` commands, `config` without `--race`, and the gates of
earlier assignments follow Assignment 3's limits, and refuse a raised speed or
curve limit. Check an Assignment 4 submission with the gate command above, `race`
or `config --race`. The course notebooks apply Assignment 3's limits too: while
`agent.yaml` holds a raised race setting, they stop at their configuration cell.

## Requests

| Limit | Value |
| --- | --- |
| Least time between two model requests | 2.0 s |
| How long an answer steers the car, counted from when its request was sent | 4.0 s |
| Oldest answer that is still used | 2.5 s; a later one is thrown away |
| Most requests in one practice slice | 151, a limit on spending (about EUR 0.14 on Gemini) |
| Most requests in the race | 226, a limit on spending (about EUR 0.20 on Gemini) |

You may ask less often, with `vla.minimum_interval_s` or your request policy,
never more often. DriveBench keeps one request in flight at a time. A request
times out after 6 s.

What this means for the car:

- **The car moves while you wait.** At 12 m/s it covers 24 m between two requests,
  and 30 m while an answer ages to 2.5 s.
- **A slow model steers nothing.** At real time, an answer that takes longer than
  2.5 s is thrown away. Check how long answers take where you drive, with
  `latency_p95_s` in your [run summaries](#what-a-run-writes).
- **When no command holds, the local fallback drives** at the cruise speed, with
  the safety floor and emergency braking. It does not change lane, so it does not
  get past anything stopped.
- **A lane change needs room.** The safety floor sees objects within 50 m. It
  refuses a lane change while an object in the way is closer than 12 m, or closer
  than 3 s of closing, whichever is more. Closing on a stopped car at 12 m/s,
  that is 36 m. Ask in time, or slow down first.
- **Pass early.** Have your model ask to pass when it first sees a slower or
  stopped vehicle in its lane. Once the car is closer than 12 m behind a vehicle
  that is still moving, a lane change is refused until the gap reopens, so a car
  that has closed in must slow down first.
- **Change lane at a moderate speed.** Have your model choose a lane it can see is
  clear well ahead. At more than about 15 m/s, a lane change toward a lane with
  something standing further on can be accepted and then aborted partway, and an
  aborted lane change at that speed can leave the road.
- **Following a stopped vehicle goes nowhere.** A car whose model keeps
  answering `FOLLOW` behind a stopped vehicle stands there until the time limit.
  Your prompt, which `observation.py` writes, is where you change what the model
  answers.
- **A late lane change is slow.** A car that has had to stop behind a stopped
  vehicle, or at a closed lane's barrier, may still pull out slowly around it when
  the model asks for the lane change. Asking early is much faster.
  [Lane-change authority](../../docs/vla-pipeline.md#lane-change-authority) has
  the details.
- **It can also end at the edge line.** Such a late pass is a short, sharp lane
  change from rest. Into an edge lane, staff drives showed, a car on the starting
  steering gains of [`configs/pid.yaml`](../../configs/pid.yaml) turns back late
  and only just stays on the road. With a firmer speed loop than the starting one,
  or a curve limit of 5 or more, it can cross the edge line just as the lane change
  ends, which ends the drive. A firmer heading loop (`controller.steering_pid`)
  than the starting one keeps it on the road. Watch the edge of the road in your
  replays.

### What your code receives in the race

In the race, no file of your hand-in receives measured objects, traffic lights or
lane-clear flags, which is less than in Assignment 3:

- For your `arbitration.py` (`arbitrate` and `review`) and your
  `request_policy.py` (`should_request`), `scene.objects` and
  `scene.traffic_lights` are empty, and `left_lane_clear` and `right_lane_clear`
  are `None`. `scene.withheld` names what is missing, so an empty tuple is never
  a measurement of an empty road, and `None` never says a lane is occupied.
  The rest of their scene is as in Assignment 3.
- The request your `observation.py` builds does not say whether the lanes beside
  the car are clear: `request.scene.left_lane_clear` and `right_lane_clear` are
  `None`, and in the scene context each lane holds `available` with no
  `observed_clear`.

So what is on the road, and whether a lane beside the car is free, is for the
model to read from the camera image. The safety floor still measures everything
and still refuses an unsafe lane change.

This matters for files you carry over from Assignment 3. A request policy that asks
when a new object appears never sees one, and may never ask. An arbiter that reads
objects from the scene sees none, and code that looks up the objects of a scene
context built from it, such as the result of `build_vla_scene_context`, can raise
an error: that scene context leaves a withheld field out, so there is no `objects`
entry to read. After an error the runtime acts for the arbiter. An arbiter that
allows a lane change only when the lane-clear flag is `True` now declines every
one, and a prompt that tells the model to read `observed_clear` points at
nothing. Check your files against a scene with none of these before you race.
The shipped request-policy stub, which asks every `vla.minimum_interval_s`, works
unchanged.

## What ends a drive

A drive ends when the first of these happens:

- the car reaches the finish line;
- the car leaves the road, which includes touching the solid line or kerb at
  either edge;
- the car crashes, into a vehicle, a cone or a barrier;
- the car takes a branch off its route at a junction;
- the time limit runs out: 300 s on a practice slice, 450 s on the race.

So only the road's edges, crashes, a wrong branch at a junction, the finish line
and the time limit count. The broken lines between lanes do not: your car may
drive its own line anywhere inside the road.

What staff drives showed about a car driving its own line:

- The edge of the road is the solid painted line: the car's body on it ends the
  drive as off the road. In an edge lane a car has about 0.8 m of room beside the
  lane centre, less when it is at an angle.
- Inside one lane, driving off-centre changed almost nothing.
- The safety floor and the measured scene work in lanes. A car on a broken line
  between two lanes is measured in one lane or the other, and that can flip from
  one moment to the next. A lane change is judged from the lane the car is
  measured in, and a stopped vehicle half in the car's path may be reported as
  standing in the lane beside.
- With the car held on a lane line, one lane change was accepted toward the
  blocked lane and then called off by the safety floor, and one drive stood behind
  a stopped car until the time limit. Nothing crashed.

So driving your own line is allowed, and what it costs is yours to measure.

### If you change how the car drives

Three facts hold whatever the machine:

- Leaving the road ends the drive, and a drive that stops short earns less than
  any drive that finishes. One slide off the road costs far more than the seconds
  it was meant to gain.
- Taking bends faster than the settings allow gains a few seconds a drive at best,
  and loses the finish when the car slides off. Test every slice and the
  public race, not only `empty`: the lane the car is in changes the outcome.
- The safety floor guards the path it plans for the car, not a line of your own. A
  controller that drives off the lane centre can hit a car that the floor counts as
  beside the path.

## How you are marked

Assignment 4 has two parts. The hidden race computes a score from how far your
car gets and how fast, and that score carries most of the mark. Staff then
review every submission, reading its code against those drives, and that review
is the rest of the mark: points the code does not account for are not earned by
the drives alone, so a number tuned against the public cases is not a mark.
Write code a reader can follow: document each rule and each value where it is
written, and say what it is for.

### First, the gates

Grading first runs hidden gates of the same kinds as
[the public ones](#the-gates-before-you-hand-in). A hand-in that fails one gets no
score: the assignment earns nothing. A drive that crashes, leaves the road or
does not finish fails no gate.

### The graded drive

The computed score comes from the one [hidden race](#the-hidden-race) only,
driven three times; the three drive scores are averaged. Graded drives are held
to real time, as the public race is. Your own drives, the slices and the public
race included, are never marked. Each graded drive starts from a fresh copy of
your hand-in, so nothing your hand-in writes into its own folder during one
drive is there in the next.

### The score of a drive

Finishing the race is a pass, speed earns the rest, and a drive that stops short
still earns for the distance it made. Each drive of the hidden race scores
between 0 and 1:

- **A drive that reaches the finish line** scores 0.5, plus up to 0.5 for its
  time: nothing more at the slow time S or slower, the full 0.5 at the fast time F
  or faster, and in proportion between.
- **A drive that does not reach the finish line**, because the time limit ran
  out or the car left the road, crashed or left its route, scores half the share
  of the route it covered, never more than 0.5.
- **A drive with no result at all** scores 0, and a drive that stops on an error
  your own code raises leaves none, so run the
  [gates](#the-gates-before-you-hand-in) to find such errors before you hand in.

```text
finished:      0.5 + 0.5 * clamp((S - t) / (S - F), 0, 1)
not finished:  0.5 * min(d / D, 1)
```

- **t** is the drive's simulated time.
- **S**, a slow time, and **F**, a fast time, are measured by staff on the hidden
  race and not published.
- **d** is how far along the route the drive got, and **D** the finish distance,
  1,400 m.

`clamp(x, 0, 1)` is `x` held between 0 and 1.

**The computed score** is 100 times the mean of the drive scores.

### A worked example

These numbers are made up: S is 210 s and F is 130 s, and so are the results of
the race's three drives.

| Drive | What happened | Score |
| --- | --- | --- |
| 1 | finished in 170 s | 0.5 + 0.5 * (210 − 170) / (210 − 130) = 0.75 |
| 2 | finished in 230 s, slower than S | 0.50 |
| 3 | left the road after 700 m | 0.5 * 700 / 1400 = 0.25 |

The mean is 0.50, and the computed score **50**.

### The times of the practice slices and the public race

First values measured by staff, in seconds. They are a guide to what each drive
allows, and none of them is marked. On the public race, the fast time is the time
to aim for.

| Drive | Slow time, S | Fast time, F |
| --- | --- | --- |
| `empty` | 169.1 | 93.9 |
| `stopped-straight` | 170.7 | 104.5 |
| `stopped-past-bend` | 170.6 | 103.0 |
| `two-stopped` | 169.9 | 96.6 |
| `slow-ahead` | 169.1 | 93.7 |
| public race | 181.1 | 111.9 |

## Reference

### What a hand-in may use

The gate "uses only what a hand-in may" reads every Python file of your hand-in,
your own modules included, without running it. The full list, with the reason for
each refusal, is
[`allowed_imports.py`](../../src/metadrive_starter/allowed_imports.py).

You may use:

- the computing parts of the standard library, such as `math`, `dataclasses`,
  `typing`, `collections`, `json`, `re`, `random`, `statistics`, `types` and
  `weakref`, and also `io.BytesIO`, the clocks of `time` and `logging` without
  file handlers;
- `numpy`, `scipy`, `shapely`, and PIL's in-memory modules, such as `Image`,
  `ImageDraw` and `ImageOps`;
- the `metadrive_starter` types your files are handed, and the pure helpers the
  list names;
- your own modules, with relative imports;
- `x.__class__` and `self.__dict__`.

You may not use anything that reaches the machine:

- files (`open`, `io.open`, `pathlib`) and the operating system (`os`);
- processes, threads, signals and exit hooks, `time.sleep`, the network and the
  terminal;
- the interpreter's own machinery: `sys`, `inspect`, `importlib`, `ctypes`,
  `builtins`, `eval`, `exec`, `globals`, `locals`, and attributes such as
  `__globals__` or `f_back`;
- the simulator, and the parts of `metadrive_starter` that run or record a drive;
- packages that reach files or windows, `cv2`, `pandas` and `matplotlib` among
  them;
- inside the allowed packages, the names that reach files or windows, such as
  `numpy.load`, `numpy.save`, `PIL.Image.open` and `logging.basicConfig`;
- `save`, `dump`, `tofile` or `show` on an array, an image or another object that
  is not your own (`self`, `cls`). `save`, `dump` and `tofile` may write into an
  `io.BytesIO` or `io.StringIO` made in the same function.

Known cases in code carried over from earlier assignments:

- `yaml`;
- changing `sys.path`: import your own modules relatively;
- sleeping, and reading or writing a file;
- `getattr`, `hasattr`, `setattr` or `delattr` with a name that is entirely a
  variable, such as `getattr(obj, name)`: write the attribute name out. A name
  built at run time passes only if it cannot spell a refused one, as
  `side + "_lane_available"` cannot.

An import under `if TYPE_CHECKING:` does not count. Your own test files
(`test_*.py`, `*_test.py` or `conftest.py`) are not read, and your other files
may not import them.

### Further reading

- [Assignment 3](../assignment-3/README.md): the request policy, and the values
  `agent.yaml` permits.
- [Assignment 2](../assignment-2/README.md): the observation and the arbiter.
- [VLA pipeline and authority](../../docs/vla-pipeline.md): how an answer becomes
  a command, the request limits, and the safety floor.
- [Event logging and decision replay](../../docs/evaluation.md#event-logging-and-decision-replay):
  what `events.jsonl` records.
- [Model providers](../../docs/model-providers.md): setting up Vertex.
