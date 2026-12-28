# Technical committee: questions and answers

**What is this in one sentence?** An experimental platform that compares physical explanations for the measurements of a small motor and says when they do not suffice.

**Is it a product?** No. It is research software, tested in simulation.

**Has it run on a real motor?** No. Mission 08 fitted two parameters to 36 public speed recordings without faults. There is no own bench measurement. This is the main reason for our application.

**What is your strongest result?** With a known fault list, the active method names the exact cause in 586 of 640 simulated episodes with 4 confident errors. From the passive record alone it is 35 of 640.

**And your weakest?** Two unknown faults. One quarter of 672 episodes ends in a confident error. For common-cause sensor errors it is 41 of 48.

**Then why use it, if the older method has fewer errors?** Mission 04 has 17.6 % against 25.0 % because it reports a misfit more often. It cannot name a new fault, and it fails in 83 of 96 cases where two faults hide each other. We therefore run both on the same records and show where they disagree. We do not claim that one replaces the other.

**Does agreement of two methods make a statement safer?** We expected so and wrote the test down before running it. It was not confirmed: 10 of 44 supported statements were wrong, against 43 of 153 others, and the 95 % interval of the difference includes zero. Both methods read the same sensors and share the same physics, so they can share an error.

**Why not train a neural network?** For faults that give the same readings, no network helps. We show an exact case: a common scale error of current and voltage has a twin motor with identical readings. For "voltage sensor low" against "magnet weaker" the best possible decision from a passive record is right in 60.2 % of cases; networks of 1 to 256 units stayed below that. An independent voltage sensor solves it. Where information is present, learned methods may well be useful, but we have no real training data.

**Where is the neuromorphic part?** So far we found no measurable advantage of spikes in our diagnosis. We say this openly. A test makes sense for always-on detection and event-based acquisition, with energy measured on hardware.

**What does a posterior share of 0.95 mean?** Within the listed hypotheses, priors and noise model, this class holds 95 % of the probability. It is not a 95 % chance of being right on a real machine.

**How do you prevent the system from learning a fault as normal?** The reference is read only for the diagnosis. In the memory study a proposal stays provisional until a person confirms it. In the integer runtime of mission 07 all 80 learning requests during a fault were refused.

**Is there a proof of safety?** No. The module has no authority over actuators and certifies nothing. Protective devices must be independent of it.

**Did you choose the demonstrations?** By rules written before the runs. Several of them show failures. Rates come from the evaluation, not from the demonstrations.

**Who checked the results?** We did. Evaluation families and code were separated from the methods, and targets were written down in advance, but all inside the project. An external check has not happened.

**What if the first bench test fails?** Then the four balances or the noise model are wrong, and we learn which. Step 2 of the roadmap is designed as a possible refutation.

**What exactly do you ask for?** Supervised laboratory access, calibrated instruments, about a year, and an academic partner for identification and statistics.

**Which claims did you withdraw?** The early numerical impossibility limits, the idea that closure alone protects memory, and the assumption that a method for one unknown fault degrades gently with two.
