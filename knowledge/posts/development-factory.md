# Development Factory

Blog post, published 2026-12-05. Tags: agent engineering, devlog, software factory

## Software Factory
Recently I have been focused on refining my development workflow to align with the ever-changing world of agentic engineering. I have heard of the concept of a "software factory" for some time, and I am admittedly late to the party when it comes to implementing this type of workflow. However, I wanted to test the waters, gauge the effort, maintenance and manual review needed to scaffold such a factory, and examine the quality of the outputs. The first thing I tested was a game factory. Nothing crazy, just simple Godot games, but meaningfully complex enough to stress the factory.

## Build Without Trust 
The most important part of the factory revolves around a single idea: **output quality is measured, not asserted.** When an agent says "done, all good!", it counts for nothing. A number does.

Every game goes through the same pipeline:

- **Design.** A designer agent writes a design doc whose core is numbered acceptance criteria, like `AC-17: if rent is unpaid at 18:00 on a rent day, the player is evicted`. Then it stops. Only a human (me) can flip `Status: APPROVED`, and nothing gets built before that.
- **Build.** A programmer agent writes headless-testable game logic, with one deliberately thin file touching screen and input. An artist agent makes the art. A *separate* test-writer works only from the design doc and never sees the code, so tests check what I asked for, not what got built.
- **Verify.** A QA agent runs the score.

The score is out of 100, and every point is a mechanical check:

- **20:** boots and runs 300 frames headless with zero script errors.
- **10:** a monkey test of 900 frames of random keyboard, mouse and gamepad input.
- **30:** the test suite passes.
- **20:** conformance. The doc is approved and every acceptance criterion has a passing test named after it.
- **20:** mutation testing.

Mutation testing is my favorite because it catches lazy agents. The tool plants small bugs in the game code (flip a `<` to `<=`, change a constant) and re-runs the tests. If they still pass, the tests weren't checking that behavior. I want at least 85% of mutants killed.

## Iterate
After testing the factory on a few throwaway games of incremental complexity, I wanted to try something more complex:

> A cozy skate shop owner sim. You *don't* skate. You run the counter, order stock, build custom set-ups, and sponsor the local kids who do. Stardew-style top-down, warm, funny, a bit wistful.

The town is Calloway. You've just bought its oldest skate shop from a guy named Dutch, who handed over a loan, a leaky roof, and a bucket named Gerald.

(Image: The shop at 6am on day one: deck wall, shoe shelf, counter, a very empty till)

The first build is a vertical slice: one shop, one street, three sponsored riders, one 14-day spring. Rent is due on days 5 and 12, the loan on day 14, and the Spring Open contest is that afternoon. You can lose by eviction or loan default, and win with a triumph or a bittersweet ending where the shop survives but the scene doesn't.

The simulation is deterministic, with one seeded random generator in the game state, so any run replays exactly. That enables **bots** in the design doc. A reference bot must reach the good ending on every tested seed. An idle bot must be evicted on day 12. A spend-everything-on-day-one bot must be evicted on day 5. If the economy doesn't behave that way, the doc is wrong and gets fixed before any game code exists.

## Maximally Minimal
No downloaded packs, no AI-generated images. Every sprite comes from Python code in the factory: palette ramps, dithering, autotiling, buildings assembled from windows, awnings and signs, and a layered character generator.

(Image: A street in Calloway at noon, entirely drawn by code)

It now covers 14 people, each with front, back and side views.

(Image: Calloway's cast, four facing directions each)

It's visibly imperfect. The second kid's orange beanie reads like a hard hat, and side-view walking legs look off. Writing a style guide first and making every art module obey it was the biggest win: shared palettes and outline rules make new assets look like they belong together.

## Baseline 
The game boots, walks you around the shop, opens a ledger for ordering stock, and has a pause menu with orders, prices, team, quests, log and save tabs. The price screen even shows the fair price and when customers will walk away.

(Image: The prices tab: cost, reference price, your price and margin per item)

Not done: the render/input layer is still being wired up, several screens are empty on day one, and I've barely playtested. A green score can't tell me whether the game is *fun*. Tests can say rent is due on day 5, but not whether that feels tense or boring. A human has to act as the meat proxy to determine the definition of done for a recreational experience like a video game.

## Early Industrial Era Learning
- **Meat proxy-approved design is worth more than any review afterwards.** Agents execute a clear spec well and rarely notice the spec is wrong.
- **Separate your concerns.** Even with the same model, a test-writer working from the doc alone catches real disagreements.
- **Make validation empirical and imperative.** You stop reading diffs for vibes and start reading a failing check.
- **Handoff and consistency.** Sessions expire. One file with where things stand, what's next and what's open turns an hour of re-explaining into two minutes.

## Next
I'm not sure what the next steps are for this factory. I will likely sink more time and tokens into building out Shuv-It & Co. to see just how complex a game is possible with such a simple factory, but ultimately the result is insignificant compared to the potential of an automated system for developing software. I am energized and so stoked to keep experimenting and learning how to develop in our ever-changing stack.
