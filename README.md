# Reconstructing Auditory Working Memory Circuits with Biologically-Informed Spiking Neural Networks

**From Whisker Detection to Auditory Memory: Porting a Spiking-RNN Reconstruction Pipeline to a Novel GO/NO-GO Dataset**

This repository adapts a biologically-informed recurrent spiking neural network (bioRNN) reconstruction pipeline to a short-term auditory-memory GO/NO-GO task recorded in mice.

-   **Author:** Daniel Carrillos Seguí
-   **Supervisors:** Alessio Quaresima and Brice Bathellier
-   **Institution:** Institut Pasteur -- Institut de l'Audition


## Overview

The project ports a reconstruction pipeline originally designed for a whisker-detection task to a different experimental dataset and task structure. The new dataset contains electrophysiological recordings from two brain areas:

-   **ALM**: Anterior Lateral Motor cortex
-   **AC**: Auditory Cortex

The task tests whether a mouse can retain the identity of an auditory stimulus during a silent delay and use that information to guide its subsequent response.

The work focuses on adapting the data conversion, stimulus encoding, and model configuration, then training the adapted spiking network. Investigating the attractor dynamics that may support memory maintenance is identified as future work and is not part of the results reported here.

## Dataset and task

Each trial lasts approximately **6 seconds** and consists of three phases:
1. Sound stimulus: An auditory cue indicates a GO or NO-GO trial (2s).
2. Delay period: No stimulus is presented; the animal must maintain the sound identity in short-term memory (2s).
3. Response window: The animal can lick or withhold licking to indicate its decision (2s)

Lick activity is tracked continuously and used to classify trial outcomes:
-   Hit (H)
-   Miss (M)
-   Correct Rejection (CR)
-   False Alarm (FA)

The dataset is provided in NWB files. The report describes 6 ALM sessions and 5 AC sessions, with session neuron counts ranging from 811 to 1,084 in ALM and from 417 to 887 in AC.

### Excitatory and inhibitory populations

Neurons are classified using a peak-to-valley waveform-width threshold of **0.275 ms**, following the criterion used in the original pipeline.

The reported excitatory/inhibitory proportions are:
| Area/session | Neurons | Excitatory | Inhibitory |
| :--- | :--- | :--- | :--- |
| ALM 1 | 880 | 758 (86.14%) | 122 (13.86%) |
| ALM 2 | 883 | 796 (90.15%) | 87 (9.85%) |
| ALM 3 | 915 | 815 (89.07%) | 100 (10.93%) |
| ALM 4 | 1,084 | 959 (88.47%) | 125 (11.53%) |
| ALM 5 | 989 | 905 (91.51%) | 84 (8.49%) |
| ALM 6 | 811 | 748 (92.23%) | 63 (7.77%) |
| AC 1 | 757 | 721 (95.24%) | 36 (4.76%) |
| AC 2 | 772 | 724 (93.78%) | 48 (6.22%) |
| AC 3 | 621 | 585 (94.20%) | 36 (5.80%) |
| AC 4 | 417 | 407 (97.60%) | 10 (2.40%) |
| AC 5 | 887 | 808 (91.09%) | 79 (8.91%) |



## Model architecture
The implementation uses the biologically-informed spiking RNN variant of the original repository, based on Leaky Integrate-and-Fire (LIF) neurons. The original repository also provides a simplified sigmoidal RNN, but the spiking model was selected because the prior work reported better reproduction of single-trial dynamics and generalization to unseen perturbations.

The network contains 1,500 recurrently connected neurons, divided into excitatory and inhibitory populations and assigned to brain areas. Its connectivity follows:
-   **Dale's law:** each neuron's outgoing connections are either excitatory or inhibitory.
-   **Local inhibition:** inhibitory neurons connect only within their own area.

At each simulation step, neurons receive recurrent input from the network and external sensory input from the auditory stimulus.

### LIF membrane dynamics

The membrane potential of neuron (j) at time step (t) is described by:

$ v_j^t = \alpha{_j} v_j^{t-1} + (1-\alpha{_j})u_j^t -
v_{thr,j}z_j^{t-1} + \xi{_j}^t $

where:

-   ($\alpha{_j} v_j^{t-1}$) represents passive membrane-potential
    decay.
-   ($u_j^t$) is the total incoming synaptic current.
-   ($v_{thr,j}z_j^{t-1}$) implements a soft reset
    after a spike.
-   ($\xi{_j}^t$) is background Gaussian noise.

The total incoming current combines recurrent and sensory input:
$u_j^t = \sum_{d,i} W_{ij}^{\text{rec},d} \frac{z_i^{t-d}}{\delta t} + \sum_i W_{ij}^{\text{in}} \frac{x_i^t}{\delta t}$

Here, recurrent weights include axonal delays, while input weights connect the sensory channels to network neurons.

## Adaptations to the original pipeline

### 1. NWB data converter

A new converter reads the laboratory's raw NWB sessions and extracts the information required by the training pipeline:

-   Single-unit spike times for recorded neurons in ALM and AC.
-   Sound onset times and trial types.
-   Behavioral outcomes, mapped to Hit, Miss, Correct Rejection, and
    False Alarm.
-   Continuous lick traces.
-   Excitatory/inhibitory neuron classifications.

The converter writes per-trial, per-neuron spike-time files using the folder structure expected by the original dataloader. This allows the existing data pipeline to be reused with limited changes.

### 2. Auditory stimulus encoding

A new class, `InputSpikes_Adapted`, replaces the original two-channel stimulus encoding with three input channels:
- **Channel 0 (Constant)**: This channel acts as a baseline stimulus and is activated in every trial, regardless of whether it is a GO or NO-GO condition.
- **Channel 1 (GO channel)**: This specific block of neurons is only triggered when the trial type is a GO trial.
- **Channel 2 (NO-GO channel)**: On the other hand, this block only fires when the network receives a NO-GO trial.

An exponential decay controlled by `tau_sound_decay` is applied to the GO and NO-GO channels. Their activation probability decreases over the 2-second sound presentation, modeling sensory adaptation.

### 3. Configuration changes

The report records the following changes between the original and adapted setups:

| Parameter | Original | Adapted |
| :--- | :---: | :---: |
| `n_neurons` | 1,500 | 1,500 |
| `n_rnn_in` | 2 | 3 |
| `stim_duration` | 0.01 s | 2.0 s |
| `tau_sound_decay` | Not defined | 0.5 s |
| Areas | wS1, wS2, wM1, wM2, tjM1, ALM | ALM, AC |
| `n_units` | 1,500 | 1,500 |
| `start`, `stop` | −0.2 s to 1.2 s | −0.2 s to 2.2 s |
| `stim_onsets` | `[0, 1]` | `[0.0]` |
| `p_exc` | 0.85 | 0.90 |
| `p_exc_in` | 0.80 | 0.85 |
| `reaction_time_limits` | `[−0.1, 0.3]` | — |   Commented out


## Results

The first training run completed without structural failures: the network did not collapse into silence in either area, and average per-neuron firing rates were reasonably matched. However, trial type discrimination and behavioral feedback learning remained weak.

### Training losses

At the last recorded step (7,614), the training loss was 2.08. The loss decreased rapidly at the beginning and then largely plateaued.

-   **Neuron loss:** improved the most and plateaued early, indicating that average neuronal activity was fitted comparatively well.
-   **Trial loss:** decreased from approximately 2.07 to 0.83, but was still improving slowly at the end of training.
-   **Test loss:** remained stable after convergence.
-   **Firing-rate loss:** disabled in the configuration, so it provided no useful measurement in this run.

The results suggest that the model learned average activity more successfully than the harder trial-by-trial variability.

### Recurrent connectivity

The recurrent weight matrix was sparse, consistent with the training procedure pruning unnecessary connections. A dense vertical band appeared around neuron indices 1,300-1,500, suggesting that this subpopulation became disproportionately important to the model's dynamics.

### Input weights

The learned input weights were strongly imbalanced:

-   Channels 0 (constant) and 1 (GO) had very small weights across most of the network.
-   Channel 2 (NO-GO) developed strong weights, including across much of the ALM excitatory population and parts of AC.

This imbalance is a plausible explanation for the model's poor GO/NO-GO discrimination: GO trials did not receive a sufficiently distinct input drive compared with NO-GO trials.

### Behavioral feedback weights

The matrix connecting the simulated lick signal back into the recurrent network showed a uniform pattern of small positive and negative values, with no clear learned structure. In the report, this was interpreted as
no visible evidence that the behavioral feedback pathway had learned meaningful weights.

### Training performance and runtime

The training run covered 7,615 steps over approximately 60 hours.

| Metric | Reported value |
| :--- | :--- |
| Average time per training step | ~28 s |
| Forward pass | ~2.5 s |
| Backward pass | ~25.6 s |
| Final ALM average firing rate | ~2.5 Hz |
| Final AC average firing rate | ~4.0 Hz |
| Trial-to-trial Pearson ratio at start | 0.14 |
| Best trial-to-trial Pearson ratio | 0.59 |
| Final trial-to-trial Pearson ratio | 0.55 |

Trial-type classification remained close to chance. Across 149 evaluation checkpoints, 104 (about 70%) scored zero under the reported criterion, while the remaining 45 (about 30%) reached only chance performance. No clear improvement trend was observed.

The backward pass was roughly ten times slower than the forward pass and represented the main computational bottleneck identified in the report.

## Conclusion

This project successfully adapted the full biologically-informed spiking network pipeline including
the data conversion, stimulus encoding, and configuration, to a new dataset and task structure,
and trained it end to end without structural failures: the network never collapsed into silence in
either area, and per-neuron average firing rates were matched reasonably well. This confirms that
the pipeline adaptation itself is functionally sound.
The main weaknesses identified in these preliminary results are, firstly, the trial-type discrimination,
which remained close to chance throughout training, plausibly linked to the strong imbalance
between input channels observed in the input weight matrix, so the readout could not predict
correctly the lick trace and returned random numbers with no correlation at all; next, the behavioral
feedback pathway showed no visible evidence of learning; and finally, training throughput was
severely limited by a backward pass roughly ten times slower than the forward pass, meaning the
model likely did not receive enough optimization steps to fully resolve the harder, trial-matching
part of the objective.

The natural next steps are, in order of priority: profiling and addressing the backward-pass
bottleneck, since it caps how much can be learned regardless of any other change; re-balancing or
re-normalizing the input channels so that GO and NO-GO trials receive comparably strong, distinct
drive; confirming the behavioral loss term is engaged as intended; restricting the auditory input
projections to the AC population only, consistent with thebiological expectation that sound-evoked
drive should only enter the network through the AC. Once a satisfactory reconstruction of the
network dynamics is achieved, the planned continuation of this work is to use the fitted model to
investigate the attractor dynamics that may support the maintenance of stimulus identity during
the memory delay period,

## Repository

The adapted code is available at:

<https://github.com/danielcarrilloss/BiologicallyInformed>

For the configuration details described in the report, see
`configs/daniel/opt.json`.
