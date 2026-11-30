# Reconstructing Auditory Working Memory Circuits with Biologically-Informed Spiking Neural Networks

**From Whisker Detection to Auditory Memory: Porting a Spiking-RNN Reconstruction Pipeline to a Novel GO/NO-GO Dataset**

This repository adapts a biologically-informed recurrent spiking neural network (bioRNN) reconstruction pipeline to a short-term auditory-memory GO/NO-GO task recorded in mice.

-   **Author:** Daniel Carrillos Seguí
-   **Supervisors:** Alessio Quaresima and Brice Bathellier
-   **Institution:** Institut Pasteur -- Institut de l'Audition


## Overview

The project ports a reconstruction pipeline originally designed for a whisker-detection task to a different experimental dataset and task structure. The new dataset contains electrophysiological recordings from two brain areas:

-   **ALM** --- Anterior Lateral Motor cortex
-   **AC** --- Auditory Cortex

The task tests whether a mouse can retain the identity of an auditory stimulus during a silent delay and use that information to guide its subsequent response.

The work focuses on adapting the data conversion, stimulus encoding, and model configuration, then training the adapted spiking network.
Investigating the attractor dynamics that may support memory maintenance is identified as future work and is not part of the results reported here.

## Dataset and task

Each trial lasts approximately **6 seconds** and consists of three phases:
1. Sound stimulus: An auditory cue indicates a GO or NO-GO trial (2s).
2. Delay period: No stimulus is presented; the animal must maintain the sound identity in short-term memory (2s).
3. Response window: The animal can lick or withhold licking to indicate its decision (2s)

Lick activity is tracked continuously and used to classify trial outcomes:
-   Hit
-   Miss
-   Correct Rejection
-   False Alarm

The dataset is provided in NWB files. The report describes 6 ALM sessions and 5 AC sessions, with session neuron counts ranging from 811 to 1,084 in ALM and from 417 to 887 in AC.

### Excitatory and inhibitory populations

Neurons are classified using a peak-to-valley waveform-width threshold of **0.275 ms**, following the criterion used in the original pipeline.

The reported excitatory/inhibitory proportions are:

  Area/session     Neurons     Excitatory     Inhibitory
  -------------- --------- -------------- --------------
  ALM 1                880   758 (86.14%)   122 (13.86%)
  ALM 2                883   796 (90.15%)     87 (9.85%)
  ALM 3                915   815 (89.07%)   100 (10.93%)
  ALM 4              1,084   959 (88.47%)   125 (11.53%)
  ALM 5                989   905 (91.51%)     84 (8.49%)
  ALM 6                811   748 (92.23%)     63 (7.77%)
  AC 1                 757   721 (95.24%)     36 (4.76%)
  AC 2                 772   724 (93.78%)     48 (6.22%)
  AC 3                 621   585 (94.20%)     36 (5.80%)
  AC 4                 417   407 (97.60%)     10 (2.40%)
  AC 5                 887   808 (91.09%)     79 (8.91%)


## Model architecture
The implementation uses the biologically-informed spiking RNN variant of the original repository, based on **Leaky Integrate-and-Fire (LIF)** neurons. The original repository also provides a simplified sigmoidal RNN, but the spiking model was selected because the prior work reported better reproduction of single-trial dynamics and generalization to unseen perturbations.

The network contains 1,500 recurrently connected neurons, divided into excitatory and inhibitory populations and assigned to brain areas. Its connectivity follows:
-   **Dale's law:** each neuron's outgoing connections are either excitatory or inhibitory.
-   **Local inhibition:** inhibitory neurons connect only within their own area.

At each simulation step, neurons receive recurrent input from the network and external sensory input from the auditory stimulus.

### LIF membrane dynamics

The membrane potential of neuron (j) at time step (t) is described by:

\[ v_j\^t = `\alpha`{=tex}\_j v_j\^{t-1} + (1-`\alpha`{=tex}*j)u_j\^t -
v*{`\mathrm{thr}`{=tex},j}z_j\^{t-1} + `\xi`{=tex}\_j\^t \]

where:

-   (`\alpha`{=tex}\_j v_j\^{t-1}) represents passive membrane-potential decay.
-   (u_j\^t) is the total incoming synaptic current.
-   (v\_{`\mathrm{thr}`{=tex},j}z_j\^{t-1}) implements a soft reset after a spike.
-   (`\xi`{=tex}\_j\^t) is background Gaussian noise.

The total incoming current combines recurrent and sensory input:

\[ u_j\^t = `\sum`{=tex}*{d,i} W*{ij}\^{`\mathrm{rec}`{=tex},d}
`\frac{z_i^{t-d}}{\delta t}`{=tex} + `\sum`{=tex}*i
W*{ij}\^{`\mathrm{in}`{=tex}} `\frac{x_i^t}{\delta t}`{=tex} \]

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

  Channel   Meaning             Activation
  --------- ------------------- -----------------------------
  0         Constant baseline   Active on every trial
  1         GO                  Active only on GO trials
  2         NO-GO               Active only on NO-GO trials

An exponential decay controlled by `tau_sound_decay` is applied to the GO and NO-GO channels. Their activation probability decreases over the 2-second sound presentation, modeling sensory adaptation.

### 3. Configuration changes

The report records the following changes between the original and adapted setups:

  Parameter                                       Original           Adapted
  ------------------------ ------------------------------- -----------------
  `n_neurons`                                        1,500             1,500
  `n_rnn_in`                                             2                 3
  `stim_duration`                                   0.01 s             2.0 s
  `tau_sound_decay`                            Not defined             0.5 s
  Areas                      wS1, wS2, wM1, wM2, tjM1, ALM           ALM, AC
  `n_units`                                          1,500             1,500
  `start`, `stop`                          −0.2 s to 1.2 s   −0.2 s to 2.2 s
  `stim_onsets`                                   \[0, 1\]           \[0.0\]
  `p_exc`                                             0.85              0.90
  `p_exc_in`                                          0.80              0.85
  `reaction_time_limits`                     \[−0.1, 0.3\]     Commented out

Running the configuration-generation file produces the adapted configuration at ``` text configs/daniel/opt.json ```

## Results

The first training run completed without structural failures: the network did not collapse into silence in either area, and average per-neuron firing rates were reasonably matched. However, trial type discrimination and behavioral feedback learning remained weak.

### Training losses

At the last recorded step (**7,614**), the training loss was **2.08**. The loss decreased rapidly at the beginning and then largely plateaued.

-   **Neuron loss:** improved the most and plateaued early, indicating
    that average neuronal activity was fitted comparatively well.
-   **Trial loss:** decreased from approximately 2.07 to 0.83, but was
    still improving slowly at the end of training.
-   **Test loss:** remained stable after convergence.
-   **Firing-rate loss:** disabled in the configuration, so it provided
    no useful measurement in this run.

The results suggest that the model learned average activity more
successfully than the harder trial-by-trial variability.

### Recurrent connectivity

The recurrent weight matrix was sparse, consistent with the training
procedure pruning unnecessary connections. A dense vertical band
appeared around neuron indices 1,300--1,500, suggesting that this
subpopulation became disproportionately important to the model's
dynamics.

### Input weights

The learned input weights were strongly imbalanced:

-   Channels 0 (constant) and 1 (GO) had very small weights across most
    of the network.
-   Channel 2 (NO-GO) developed strong weights, including across much of
    the ALM excitatory population and parts of AC.

This imbalance is a plausible explanation for the model's poor GO/NO-GO
discrimination: GO trials did not receive a sufficiently distinct input
drive compared with NO-GO trials.

### Behavioral feedback weights

The matrix connecting the simulated lick signal back into the recurrent
network showed a uniform pattern of small positive and negative values,
with no clear learned structure. In the report, this was interpreted as
no visible evidence that the behavioral feedback pathway had learned
meaningful weights.

### Training performance and runtime

The training run covered **7,615 steps over approximately 60 hours**.

  Metric                                    Reported value
  --------------------------------------- ----------------
  Average time per training step                    \~28 s
  Forward pass                                     \~2.5 s
  Backward pass                                   \~25.6 s
  Final ALM average firing rate                   \~2.5 Hz
  Final AC average firing rate                    \~4.0 Hz
  Trial-to-trial Pearson ratio at start               0.14
  Best trial-to-trial Pearson ratio                   0.59
  Final trial-to-trial Pearson ratio                  0.55

Trial-type classification remained close to chance. Across 149
evaluation checkpoints, 104 (about 70%) scored zero under the reported
criterion, while the remaining 45 (about 30%) reached only chance
performance. No clear improvement trend was observed.

The backward pass was roughly ten times slower than the forward pass and
represented the main computational bottleneck identified in the report.

## Conclusions and next steps

The adaptation of the data conversion, stimulus encoding, and
configuration pipeline was successful in the sense that the model
trained end to end without structural failure and reproduced average
firing rates reasonably well.

The preliminary run nevertheless exposed several limitations:

1.  **Trial-type discrimination remained near chance.** The input weight
    matrix suggests a substantial imbalance between GO and NO-GO
    channels.
2.  **Behavioral feedback showed no clear learning.** The lick-feedback
    pathway may not be contributing effectively to the optimization.
3.  **Training was computationally expensive.** The backward pass
    dominated runtime, limiting the number of optimization steps.

The report proposes the following next steps, in priority order:

1.  Profile and address the backward-pass bottleneck.
2.  Rebalance or renormalize input channels so GO and NO-GO trials
    provide comparably strong, distinct drives.
3.  Verify that the behavioral loss term is enabled and operating as
    intended.
4.  Restrict auditory input projections to the AC population, in line
    with the biological expectation that sound-evoked drive should enter
    through AC.

Once a satisfactory reconstruction is obtained, the planned continuation
is to investigate attractor dynamics that may support the maintenance of
stimulus identity during the delay period.

## Repository

The adapted code is available at:

<https://github.com/danielcarrilloss/BiologicallyInformed>

For the configuration details described in the report, see
`configs/daniel/opt.json`.

------------------------------------------------------------------------

*This README summarizes the project report and its preliminary training
results. It does not add installation or execution instructions because
those commands are not specified in the report.*
