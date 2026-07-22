# Five-Minute Science-Fair Pitch: Teaching a Computer to Imitate a Particle Detector

Imagine throwing a 100-GeV neutron into a detector. You cannot see the neutron directly. Instead, it crashes into atomic nuclei, creates many secondary particles, and leaves a branching pattern of energy across thousands of detector cells. A detailed simulator called Geant4 follows those interactions step by step. It is trusted, but it can be computationally expensive when an experiment needs millions or billions of simulated events.

Our project asks a practical question: can we train a neural network to produce the final detector pattern directly, while preserving the important physics statistics?

The detector is a zero-degree calorimeter, or ZDC. It has two parts. First is an electromagnetic calorimeter made of 400 LYSO crystal cells arranged as a 20-by-20 grid. Behind it is a hadronic calorimeter with 64 layers. Each layer contains roughly 100 readout channels arranged on a hexagonal lattice. Altogether, one simulated neutron produces 6,790 energy values.

The input is simple: the neutron’s four-momentum,

`(energy, momentum-x, momentum-y, momentum-z)`.

The output is the energy measured in every detector channel.

A normal image generator is not ideal because this detector is not one regular rectangular image. The front is a square grid, while the back is a layered hexagonal structure. Our model therefore combines three ideas.

First, it predicts the overall shower profile: how much energy is visible in total and how that energy is divided among the front detector and the 64 rear layers. This acts like an energy budget.

Second, it generates the front detector as a 20-by-20 image.

Third, it moves through the hadronic calorimeter one layer at a time. Each layer is represented as a graph. A detector cell is a node, and neighboring hexagonal cells are connected. The network sees the neutron’s motion, the detector geometry, and the energy pattern from the previous layer.

For every cell, the model answers two separate questions:

1. Is this cell hit at all?
2. If it is hit, how much energy does it receive?

That separation matters because most cells contain exactly zero energy. A single ordinary regression would tend to blur the shower into many tiny nonzero values. Instead, our model first samples a hit probability and then samples a positive energy only for active cells. It finally rescales the cells so that they match the layer’s sampled energy budget.

The word “samples” is important. Two real particle showers with exactly the same incoming neutron are not identical. Quantum and nuclear interactions are random. Therefore, the goal is not to reproduce one Geant4 event cell by cell. The goal is to reproduce the full probability distribution of possible showers.

How do we know whether it works? We compare generated showers against held-out Geant4 showers that the network never saw during training. We check total energy, energy resolution, where the shower begins, how deep it travels, how wide it becomes, how many cells are hit, how energy is divided between the two calorimeters, and correlations between layers. We also train a separate classifier to distinguish generated showers from Geant4 showers. If that classifier performs only slightly better than random guessing, the two sets are difficult to distinguish.

We also measure speed fairly: same hardware, same input-output format, including data transfer. The model is useful only if it passes the physics tests and is much faster than Geant4.

The project has one major scientific limitation. It learns the detector and Geant4 configuration represented in its training data. It does not discover universal nuclear physics, and it should not be trusted outside the validated neutron-energy, angle, geometry, and readout ranges.

The proposal is therefore not “replace physics with AI.” It is “use detailed physics simulation once to train a carefully constrained statistical surrogate, then use that surrogate for large production samples after strict validation.” If successful, it could preserve the detector-level distributions needed for analysis while reducing simulation cost by orders of magnitude.
