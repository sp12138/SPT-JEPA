# The method line: who does what, on which machines

Coordination document, written 2026-12-07 by the design side and revised the
same day after the project lead's third message (the weight beta is a
hyperparameter; a cheaper design than step-by-step conversion; the base
closest to each variant; care with saturated benchmarks), and again after
the fourth (each base made principled, with its failure case as the evidence;
both generative arms on DreamerV3). Status: approved by the project lead on
2026-12-07, with the three plans below.

It comes with three plans, one per working session:

- `2026-12-07-shared-sessions-A-generative-variant.md` (shared session A)
- `2026-12-07-shared-sessions-B-decoder-free-variants.md` (shared session B)
- `2026-12-07-own-cluster-S-simulated-worlds-and-theory-tests.md` (a session
  on the design side's own cluster)

and it stands on four technical documents of 2026-12-06, revised 2026-12-07, in
the same folder: `2026-12-06-arms-00-common-foundation-and-test-bench.md` ("the
common document": the theory to implement, what is fixed and what is free, the
model skeleton, the measurements) and `-01-`, `-02-`, `-03-` (one per variant:
its loss, what the theory predicts for it, what to try when a step fails).

"The design side" is the side that writes these plans, answers design
questions and reviews milestone reports. "The machine owner" is the person who
owns the shared machines and the house rules of the shared workspace. "The
project lead" decides what is listed as needing a decision. "The evaluation
line" is the project's other line of work, a study of released world models on
real robot data, kept since 2026-12-07 in its own repository
(`world-model-resource-scaling`); it shares the sessions and machines
(Sections 6 and 6a).

## 1. Goal, measure, status

**Goal.** A paper with three parts (project lead, 2026-12-06 and 2026-12-07):
(A) the training objective of a JEPA world model, formalised, with a theory of
what it identifies; (B) the variants of the objective, with the kind of data on
which each is right; (C) evidence. The working sessions produce part C: that
the variants work, that each is favoured on a different kind of data, and that
the theory turns working published methods into better ones.

Running example used in all documents: a pusher pushes a block while a dot is
redrawn at a random place in every frame. Pusher and block are the *true
state*. The dot is *frame-specific noise*. The model's *representation* of a
frame should hold the first and nothing of the second, whatever the size of the
representation.

**The objective**, for a representation s_t of frame x_t and a predictor that
forecasts it from the context C_t (past frames' representations and actions):

    J = R - beta * KL( q(s_t | x_t) || p_theta(s_t | C_t) )

In words: an information term R rewards the representation for carrying
information about its frame, and the KL to the predictor's forecast, weighted
by beta, charges whatever the past could not predict. The variants differ in R:

| Variant | R | Carried by |
|---|---|---|
| contrastive | a contrastive estimate of the mutual information between frame and representation, with no pixel decoder | session B |
| variance-based (also called spread-based) | the Gaussian closed form 0.5 logdet(I + Cov / SIGMA^2), with no pixel decoder | session B in the planning family, session A in the Dreamer family |
| generative | the log-likelihood of the frame under a pixel decoder that is shown only the predictor's forecast | session A |
| comparison only | a pixel decoder on the frame's own representation, as reconstruction-based world models use | session A |

The weight beta is a hyperparameter for every variant.

**Measure of distance from the goal.** For every base method that is converted
(common document, Section 5.8): the conversion table of Section 8, that is,
the converted model against the unmodified method on that method's own
benchmark, with the difference and its 95 percent interval. For the theory
tests in simulation: the highest gate passed by each variant (common document,
Section 10).

**Status.** The project lead decided on 2026-12-07 that the collaborator's
shared sessions and five machines carry this work, used as fully as possible
and shared with the evaluation line, which the project lead launched on the
same sessions and machines that day. The two lines agreed the split of Section
6. Nothing has been run. The project lead approved this document and the
three plans on 2026-12-07.

## 2. What the project lead decided (closed; do not reopen)

The full list with dates and the project lead's words is Section 2 of the
common document. What matters most for the working sessions:

1. The theory is the foundation and each variant is one form of it. "Theory is
   only the guideline": nothing in a reported model may conflict with it
   directly, and otherwise "we should be flexible"; "minor empirical
   modifications and tactics should be freely chosen as long as they aid the
   performance". The two conditions that may not be broken, and how any other
   technique is admitted, are Sections 5.6 and 5.7 of the common document. The
   weight beta on the KL is not one of them: "treat it as a hyper-parameter to
   tune", on a grid that spans values below and above 1.
2. Existing methods. "The ideal case is that we can turn related working method
   into our principled method and convert each into our own and show their
   clear performance gains." Several bases may be tried per variant. A base is
   "not mandatory if you find our method from scratch would be superior".
   Allowed: "add our components to existing models and even train from their
   weights as the initial points". Rejected: a small head trained on a frozen
   pretrained encoder. In every reported model the encoder is trained by the
   objective. Details: common document, Section 5.8.
3. "The synthetic data experiments are nice to have, and if they fail, we can
   skip them." Tests on simulated worlds never hold the benchmark work up. The
   benchmarks carry the evidence.
4. "PushT may not be mandatory - other benchmarks may be more favorable for
   method development and presentation to the community." The baseline's own
   code and planning protocol are kept as the design.
5. Words. The *true state* is the ground truth of the scene and is never
   observed. The *representation* is the model's output for one frame (the
   encoder's output plus fixed noise). "Latent" and "state" are not used for
   the model's output. The noise that is redrawn in every frame is
   *frame-specific noise*. Whoever chose the actions in the data is the
   *data-collection policy*. Standard names are used for technical objects (KL,
   mutual information, entropy, posterior, transition prior), and every
   mathematical statement is written as a formula and in words.
6. For the models a session trains from scratch: no EMA or target network, no
   stop-gradient that turns one side of a prediction into a fixed target, no
   pretrained weights, no augmentation, no loss that predicts actions or
   rewards. A converted base keeps its own techniques unless the theory names
   them as its flaw (common document, Section 5.8).
7. Cost. "A step-by-step experiment can be too costly"; the design is to be
   effective and efficient. Section 7.4 is the answer: two full-budget rows per
   base, a screen first, and one small table for what each change contributes.
8. Bases and headline results. The headline results are chosen by "what the
   current readers would care most about". The base of each variant is "the
   most representative base closest to the design": the public JEPA baseline
   "may not be the best baseline for all arms (at least not for the generative
   arms)", "the setup from Ren (we have reproduced) may for instance serve as
   the base for the spread arm", and the public baseline is improved "as one
   arm". On 2026-12-07 the project lead agreed to both pillars and the
   reference table of Section 7, the second pillar driven by a reward, and to
   its bases as written there: DreamerV3 carries both generative arms (the
   generative variant and the comparison), R2-Dreamer the spread-based
   variant.
9. Benchmarks. "We should be careful about these datasets": most tasks of the
   public baseline's suite are saturated, and some variations of these
   benchmarks "may not truly reflect the methods' metrics".
10. A result that goes against a claim is reported as it is. Its cause is looked
   for first in the implementation, the estimate, the data and the setup. Only
   the project lead weakens, narrows or rewords a claim.
11. The argument for every base (2026-12-07): "we make their method principled"
   so that it truly follows the objective formulated and backed by the theory,
   and the empirical benefit is shown accordingly, "for instance how our model
   may overcome their failure cases". Section 7 opens with the failure case of
   each base; parity and a simpler model are checked beside it.

## 3. Still open (only the project lead decides; the default applies meanwhile)

1. (Settled on 2026-12-07: the bases of the second pillar are those of
   Section 7.2; Section 2, item 8.)
2. **Benchmarks and bases beyond Section 7.** Default: none until a session's
   first conversion has its table; then the session proposes the next one in
   its `PROPOSALS.md` and starts it unless the design side objects within a
   day.
3. **The split of machines when the evaluation line's main study starts**
   (Section 6). Default: the split agreed for its pilot stays until the project
   lead decides.
4. **Publication of code and results.** Default: nothing is pushed anywhere;
   records stay on the shared disk.
5. **Portable method grids on the design side's cluster.** Decided
   2026-12-07: package M1 of `2026-12-07-compute-schedule-both-lines.md`
   (the size series rows of the floor alone and the paper's full method, from
   the same tagged reproduction code) runs on the preemptible queue of the
   design side's cluster, run by the design side; session B does not start
   those rows. Everything else of A and B runs on the five machines.

Nothing else is asked of the project lead. Design and theory questions go to
the design side (Section 10).

## 4. Before starting (sessions A and B)

1. Fetch the branch `lingjing/method-variants-20261207` of the shared
   repository and read, in this order: this document; your session's plan; the
   common document (Sections 1, 2, 5, 6, 8 and 10 in full); the document of
   each variant you carry; then the theory, in the paper's order, in
   `docs/lingjing/discussions/2026-12-07-theory-session-full-documentation.md`
   (Sections 1, 2, 3.1 to 3.3, 4 and 5).
2. **The house rules of the machine owner hold.** If a step of a plan
   conflicts with them, skip that step, write in your `STATUS.md` which step
   and which rule, and go on with every other step. Do not stop the whole plan
   for one step. No head is trained on goal-conditioned action labels in these
   plans. In the planning family, planning is a search toward a goal image with
   the model's own predictor. In the Dreamer family, the two base models keep
   the policy they are published with, which is trained on reward inside the
   model's own rollouts. The readers of Section 8 recover physical quantities,
   not actions.
3. **Earlier goals and plans are replaced** for sessions A and B: the standing
   goals of 2026-11-22 and the plans of 2026-11-28 and 2026-12-01. Work under
   them stops, with its receipts and records kept as they are. If one of those
   older plans is delivered to you after this one (messages were held in the
   queues for days), do not start it.
4. **Session C belongs to the evaluation line.** It receives its own plan from
   that line. Sessions A and B do not assign it work and do not wait for it.
5. **Leave untouched** everything the evaluation work of November wrote on the
   shared disk: the result tables and replay records of the policy and probe
   cells on the six archived Meta-World families, the policy heads (seeds 1601
   to 1603), the native LeWM pretraining runs and checkpoints, the scratch and
   fine-tuned runs, the V-JEPA 2.1 head results, the RoboJEPA Reach3D results,
   the milestone and status files, and the sealed Reach cases, which stay
   sealed. Native LeWM checkpoints may be read and copied, never changed.
6. Do not edit the documents on the fetched branch. Your own notes go to your
   campaign root (Section 10).
7. Paths in the technical documents that begin with `.tmp/`, `frontier/` or
   `~/code/` are on the design side's cluster and do not exist on your disk.
   The literature notes they cite are copied to `docs/lingjing/handoff/refs/`
   under the same file names. For the rest, Section 9 says what to use.

## 5. The operating rules you already have (sessions A and B)

`docs/lingjing/goals/README.md` (branch `consolidate/20261121`) stays in force
for how a session works: the session is the worker and operator of its plan;
it keeps a `QUEUE.md` of runs that are ready to launch, each with its question,
arms, decision rule and GPU-hours, and a detached dispatcher that starts the
next entry when a GPU frees up; it checks its jobs once an hour while anything
runs; it never launches a run only to occupy a GPU; it keeps `STATUS.md`,
`DECISIONS.md`, `PROPOSALS.md` and `milestones/`; it restores a machine that
goes down by the machine manual; it never touches a job it did not launch.
Where that README and this document differ, this document holds.

How every GPU is kept in use (jobs that resume, leases, filling free GPUs,
deep queues, packing) is Section 6a.

## 6. Who does what, and the split with the evaluation line

| Session | Line | Carries | Home machines |
|---|---|---|---|
| A (shared) | method | the Dreamer family (Section 7.2): the two generative arms on DreamerV3 (the generative variant and the comparison) and the spread-based variant on R2-Dreamer, on the published benchmark with backgrounds redrawn in every frame | dev13; dev6 while the evaluation line lends it |
| B (shared) | method | the planning family (Sections 7.1 and 7.3): the spread-based and the contrastive variant in the content-and-geometry setup, and the public JEPA baseline improved; the loss modules and the readers that A also uses | dev14, dev15 |
| C (shared) | evaluation | that line's plan; not part of this document | dev3, dev6 |
| S (design side's own cluster) | method | the simulated worlds and the theory tests of all variants on them, on CPUs | none of the five |

Each of the five machines has eight H200 GPUs. The split was agreed between
the two lines on 2026-12-07:

- Method home: dev13, dev14, dev15 (24 GPUs). Evaluation home: dev3, dev6 (16).
- Home machines are where a line has priority, not a wall: any free GPU of
  the five is filled by the rules of Section 6a. During the evaluation line's
  stage A (about a week) dev6 is also lent to session A as a whole; the
  evaluation line reclaims it through `MACHINES.md` when its stage B starts.
- Neither line launches a run only to occupy a GPU. `MACHINES.md` stays the
  authority on names, owners, loans and reclaims.

## 6a. GPU use: every GPU busy, every job long-lived and parallel

The aim: every GPU of the five machines does useful work at all times, and any
job can run for days and survive an interruption. These rules are identical in
the method line's coordination document (Section 6a) and the evaluation line's
plan (Section 4, item 4); a change is made to both.

1. **Every job resumes.** A job writes a checkpoint (weights, optimiser, data
   position, random-number state) at least every 30 minutes and at the end of
   every epoch, to a temporary file that is then renamed. Every launch command
   resumes from the latest checkpoint when one exists, so a crash, a reboot or
   a reclaim loses at most 30 minutes. A third-party trainer without resume gets
   it in a wrapper before its first long run; until then it runs only on its
   owner's home GPUs.
2. **One lease file for all 40 GPUs.** `GPU_LEASES.md`, beside `MACHINES.md`:
   one line per GPU with its machine and index, the line that owns it, and the
   jobs holding it (session, job id, `QUEUE.md` entry, since when). A
   dispatcher writes the lease before it starts a job and clears it when the job
   ends, always under a lock (`flock` on `GPU_LEASES.lock`), so two dispatchers
   never take one GPU. `MACHINES.md` stays the authority on which line owns
   which machine. The first session to start writes the lease file, the lock
   helper and the logger of item 6 under `tools/gpu/` on the shared disk and
   records them in `MACHINES.md`; the other sessions use them. Until they exist,
   the lending rule of `MACHINES.md` applies as before.
3. **Fill order.** Each session's dispatcher looks every 5 minutes. A GPU is
   free when it has no lease, or its leased jobs have ended. On its own home
   GPUs a session starts its next ready entry. On a GPU of another session that
   has been free for 15 minutes, it may start one of its own ready entries
   marked *portable* (resumes as in item 1; one machine, at most 8 GPUs; its data
   already on the shared disk) and writes the lease as borrowed. When the owner
   has a ready entry for a borrowed GPU it writes a reclaim on that lease line;
   the borrowed job checkpoints and exits within 15 minutes and returns to its
   own session's queue, to resume on the next free GPU.
4. **Deep queues.** Each session keeps ready entries for at least twice its home
   GPUs. Below that it promotes entries from a backlog of useful runs written in
   advance (further seeds of reported rows, the next condition or data level,
   rows of a later stage that need no decision), each with its question like any
   entry. No run is started only to occupy a GPU; a session whose backlog is
   empty says so in `STATUS.md` the same day.
5. **Many jobs at once, packed when small.** A grid of settings is launched as
   separate jobs, one per setting and seed, never as one serial loop. In its
   first day each session runs one job of each kind alone and measures GPU busy
   share (`nvidia-smi` utilisation), memory, and seconds per update. Under 50
   percent busy, it first fixes the cause, most often the data loader (the
   public JEPA baseline's faster loader takes its 10 PushT epochs from about 20
   GPU-hours to 4 to 6); then it places 2 to 4 jobs on one GPU while memory
   allows, and keeps the packing only if the jobs finish sooner in total than
   one after another. The lease lists every job on the GPU.
6. **Measured use.** A logger samples every GPU every 5 minutes (busy share,
   memory, lease) into `gpu_use.csv` on the shared disk. Once a day each
   `STATUS.md` reports, per home machine, GPU-hours busy against GPU-hours
   available. A GPU idle for more than 15 minutes while any session had a ready
   portable entry is written as a fault, with its cause, and fixed.
7. **A job that dies** is restarted from its last checkpoint by its dispatcher,
   at most three times; after the third failure it is marked failed in
   `QUEUE.md` with its log, and the GPU goes to the next entry.
8. **Rows start when their inputs exist, in three layers.** A row starts as
   soon as its code has passed its checks, its data is on the disk, the
   checkpoints it reads exist and, for a converted model, its screen has chosen
   its setting; it does not wait for its stage or milestone to begin. Layer 1:
   rows a later row or a decision waits on. Layer 2: rows needed whatever the
   earlier results say (rows of published bases, further seeds of planned rows,
   full tests, rows of the approved plan that no report can remove). Layer 3:
   the backlog. A free GPU takes, in order: its owner's layer 1, any session's
   portable layer 1, its owner's layer 2, any session's portable layer 2,
   layer 3. Each `QUEUE.md` entry names its layer. What runs when, and the
   packages that may run on the design side's own cluster:
   `2026-12-07-compute-schedule-both-lines.md`.

**What each session gives the other, and when.** The plans are written so that
neither waits for the other before it can start.

| From | To | What | When |
|---|---|---|---|
| B | A | `arms/losses/rate.py`, `scale.py`, `init.py` with their unit checks (the KL in closed form, the scale term, the initialisation rule of the common document, Section 6) | within the first day; tag `losses-v0` |
| B | A | `arms/eval/`: the readers, the two scores, usage | within two days; tag `kit-v1` |
| A, B | design side | the conversion tables, in the format of Section 8 | at each milestone |

Until `kit-v1` exists, A works with its benchmark's own measures (return, and
the probe of NoisyShape). Until `losses-v0` exists, A writes the few lines it needs itself
and replaces them later. Session S works on another cluster and shares no code
with A and B; it implements the same formulas from the same documents.

**One code base on the shared disk.** All new code of A and B goes under one
top-level folder `arms/` in the shared repository, on one integration branch
`method/arms`, with one working branch per session (`method/A`, `method/B`).
Ownership, so that two sessions never edit one file:

| Path | Owner |
|---|---|
| `arms/losses/rate.py`, `scale.py`, `init.py`, `info_nce.py`, `info_logdet.py`, `info_cat.py`; `arms/eval/`; `arms/bench/<base>/` for the bases of the planning family; `third_party/content-geometry-setup/` | B |
| `arms/losses/info_fdec.py`; `arms/bench/<base>/` for the bases of the Dreamer family, and the copies of their code trees | A |

A session merges its working branch into `method/arms` when a piece listed
above is ready, with its tests passing, and tags it. Existing code of the
repository is extended by adding files or registry entries; no existing
behaviour changes.

## 7. What is shown, on which benchmarks, and how it is run

Design of 2026-12-07 after the project lead's third message and a reading of
the literature (`refs/2026-12-07-N-headline-results-and-benchmark-trust.md`,
"note N"). What that reading found, in three sentences. The method papers of
this area that readers and reviewers rewarded in 2026 lead with a heuristic
removed at equal scores, or with a known failure explained and repaired; a few
points gained on a small suite are called "within noise". Most of the public
JEPA baseline's suite is saturated or unstable (its PushT row is reported
from 82 to 98 by different papers, its TwoRoom number moves from 87 to 96 by
planner tuning alone, Reacher from 69 to 96). Noise that the authors build
themselves is discounted; one accepted benchmark redraws the distraction in
every frame, and it has published failures of two well-known models.

So the benchmark work has two pillars and one reference table. Each uses the
base that is most representative and closest to the variant's design, on that
base's own benchmark and protocol.

**The argument, the same for every base** (the project lead, 2026-12-07). The
base is made principled: its training loss becomes the objective that the
theory derives, so that it follows the JEPA objective and the theory says what
its representation keeps and drops. The theory then says in advance where the
published method fails and why. The evidence for each base is that failure
case, overcome by the converted model. Two further results come with it and
are checked, not led with: parity where the base already works, and the parts
the base added to patch its failure becoming unnecessary.

| Base | Its failure case | Test |
|---|---|---|
| Content-and-geometry model (variance floor) | without two added parts it loses slowly changing content such as the pushed block's pose: 75.0 against 87.3 percent on PushT (published) | the variants without those parts (7.1) |
| Content-and-geometry model; the public JEPA baseline | predicted, not yet seen: a rule that asks for spread in every direction must fill a representation of 1,024 numbers with something, although the scene has a few | the size series (7.1, 7.3) |
| DreamerV3 (decoder on the frame's own representation) | backgrounds redrawn in every frame: 954 on clean frames, 517 (published) | the decoder shown only the forecast; the comparison over the weight on the KL (7.2) |
| R2-Dreamer (no decoder; a spread term) | backgrounds redrawn in every frame: 936 under a video in order, 158 (published) | the spread-based variant (7.2) |

For the contrastive variant no published failure has an explanation from the
theory yet: published contrastive world models are weak (62.5 against 93.2
percent on PushT for one replacement of the public baseline's regulariser),
and the variant is a row in each setup.

### 7.1 Pillar 1 (session B): the content-and-geometry model made principled, and its two failure cases

- **Base.** The content-and-geometry model of Ren et al. (arXiv 2611.35007) in
  its own setup: a squared forecast error, a one-sided floor on the variance
  along random directions, and, in its full method, a slowness term on one
  eighth of the dimensions and a gated residual predictor. It is the published
  method closest to the spread-based variant. No code is released; the
  project's reproduction of it is shipped under
  `third_party/content-geometry-setup/` on the fetched branch. Reproduced so
  far on PushT, two training seeds of 150 episodes each: 66.0 percent for the
  variance floor alone and 83.7 for the full method, against the paper's 75.0
  +/- 8.6 and 87.3 +/- 3.8.
- **Tasks, in that paper's protocol.** PushT (replanned at every frame), Cube
  (all goals, and the goals that move the cube at least 4 cm), and the hard
  goals of the medium maze. Its rows differ by 10 to 40 points there. Its
  Reacher and U-maze are saturated (99.6 and 98.7) and are used only for cheap
  screening.
- **Rows.** The variance floor alone; the paper's full method; the spread-based
  variant; the contrastive variant in the same code.
- **Failure case 1, published.** The paper reports that the variance floor
  "can discard slowly changing, hard-to-predict factors, such as the pose of a
  manipulated object", and adds two parts to repair it: a slowness term and a
  gated predictor. The theory's reading (the design side's, not a theorem): in
  that loss nothing pays for the pose once the floor is met, while the
  squared forecast error charges every unexplained change of it; in the
  objective the information term pays for the pose in every frame, and the KL
  charges only the part of its change that the past could not predict. Test:
  the two variants without the two added parts, against the floor alone (a
  gain is expected) and against the full method (parity is expected), with the
  readouts of the block's pose and of the cube's height.
- **Failure case 2, predicted and not yet seen** (the project lead's idea).
  The floor asks for spread along every direction. When the representation
  grows from 128 to 1,024 numbers for a scene of a few numbers, it must fill
  about a thousand directions, with content that is not the true state or with
  the true state folded through all of them, which distorts the distances the
  planner uses. The objective's information term has diminishing returns, so
  directions it does not need stay at the level of the noise. Test: the size
  series, in which the floor-based rows are predicted to lose success or
  readouts as the size grows and the variants to stay level. Nothing published
  says how the paper's method moves with size, so its rows are measured, not
  assumed.
- **Not tested here.** The claim about noise: these frames are rendered and
  carry no frame-specific noise.

### 7.2 Pillar 2 (session A): the Dreamer family made principled, and its failure under noise redrawn in every frame

- **Benchmark.** Control from pixels (DeepMind Control) in three conditions, as
  published by StarWM (arXiv 2609.30667, NeurIPS 2026, code at
  `zeqiang-zhang/StarWM`): clean frames; a background video played in order;
  and a background in which every step shows a random frame of the episode's
  video. The second is predictable from the past and is the control; the third
  is redrawn in every frame. The same paper has a small test with no reward,
  NoisyShape: a shape whose form and colour follow the actions, with its
  position and the background redrawn at every step.
- **Published rows, Walker Walk, return out of 1,000.** Video played in order:
  R2-Dreamer 936, StarWM 905, DreamerV3 327. Random frames: StarWM 851,
  DreamerV3 517, R2-Dreamer 158.
- **Bases.** DreamerV3 carries both generative arms. As published it is a
  reconstruction model: its decoder is shown the frame's own representation.
  It is converted twice, with the same changes (a posterior computed from the
  frame alone; one KL with one tuned weight), once with its decoder kept on the
  frame's own representation (the comparison, made principled) and once with
  the decoder shown only a sample of the forecast (the generative variant).
  The two then differ only in what the decoder sees. R2-Dreamer, which is
  DreamerV3 with the decoder removed and replaced by a term that asks every
  number of the state to carry a different direction of the frame's embedding
  (Barlow Twins), is the closest published relative of the spread-based
  variant and is converted into it. It cannot carry a generative arm: with a
  decoder put back it becomes DreamerV3 again. Both bases are driven by a
  reward; as bases they keep their reward head, actor and critic. The
  contrastive variant follows through the contrastive option of the same code.
- **What is tested.** The failure case of each base under random frames
  (DreamerV3: 954 on clean frames, 517; R2-Dreamer: 936 under the video in
  order, 158), overcome by its converted model with no attention module and no
  augmentation. The theory says why each fails and makes one sharper
  prediction, which shows the data regimes of the two generative arms on an
  accepted benchmark: for the comparison no weight on the KL repairs the
  failure, because a background that covers most of the frame is expected to
  earn a pixel decoder more per nat than the walker does (Proposition 4.3 of
  the theory documentation; the ordering is the design side's expectation and
  is measured in milestone A1), so a weight large enough to drop the
  background drops the walker first; the generative variant needs no
  particular weight, because a decoder that sees only the forecast cannot be
  helped by what no forecast can know (Proposition 4.4). With the video played in order the
  theory predicts no gain, because the objective keeps what the past predicts;
  saying so in advance and showing it is part of the result. On clean frames:
  parity with the base, where the comparison's regime (little noise) is.
- **Cautions.** StarWM holds the best published row under random frames, so
  the claim is "the change of loss alone repairs it", and a converted model far
  below StarWM weakens it. Within an episode all random frames come from one
  video, so part of the background stays predictable.

### 7.3 Reference table (session B): the public JEPA baseline, improved

The public JEPA baseline (LeWorldModel) is the row most readers know. It is
converted with each of the two decoder-free information terms and compared on
the tasks of its suite that still separate methods: OGBench Scene and Cube
(published for the baseline and for a contrastive action loss in the same
pipeline: Scene 58.0 against 80.0, Cube 66.2 against 78.8). PushT on clean
frames is one row, to show nothing is lost. TwoRoom and Reacher are not used.
Its predicted failure case is the size of the representation: its Gaussian
regulariser asks every one of its numbers (192 as published) to look
Gaussian, so a larger representation must be filled with something. A size
series on Cube (192, 512 and 1,024 numbers) tests it; the baseline's own test
went only downward in size, where planning falls below about 184 numbers.
The pipeline with these five tasks is the MIT-licensed fork
`jackboyla/action-contrastive-jepa` of the baseline's code.

### 7.4 How every conversion is run

As the common document, Section 5.8, "How a conversion is run": two rows carry
the result (the base as published, the converted model); settings, beta first,
are chosen by a screen on the cheapest task in rounds that drop candidates;
what each change contributes is measured afterwards in one two-by-two table at
the screening budget, and only for a base on which the converted row holds;
the base's row is not retrained where its released checkpoint or published
number is reproduced.

**Seeds and episodes.** Headline rows of 7.1: six training seeds, each scored
on three planning seeds of 50 episodes, as in the paper; settings are chosen
on a separate planning seed. 7.3: five training seeds, 150 episodes each. 7.2:
three seeds, as in the published table; five where a cell's spread is wide.
The base and the converted model are always scored on the same episodes with
the same planner seeds.

**What counts.** Every difference is reported with its 95 percent interval
from a paired test on those episodes. *Parity*: the interval excludes a loss of
more than 5 points (50 of 1,000 in return). *A clear gain*: the interval
excludes zero. A table on which a row moves by 10 points between papers is
quoted only beside a row run here.

### 7.5 Supporting only: noise drawn onto planning frames

Reviewers discount noise the authors build. So the noise conditions of the
technical documents are not headline material in the planning family. One
supporting test remains, on PushT in the setup of 7.1 at the screening budget:
a patch that shows a different small natural image in every frame (drawn from
CIFAR-10), beside the control in which the patch shows one image that stays
fixed within a recording, and clean frames. The dot and the flicker stay in
the simulated worlds of session S.

### 7.6 Rough compute

Estimates from other hardware and from step counts; the first timings on these
machines replace them. Pillar 1: about 180 runs and 500 GPU-hours (one run at
size 128 was measured at 2.4 GPU-hours with its planning; larger sizes cost
more). Pillar 2,
first on three tasks: about 150 runs and 1,700 GPU-hours, of which about 450
are the comparison arm on DreamerV3 and its sweep of the weight on the KL; all
six tasks about 3,300. Reference table with its size series: about 400
GPU-hours. Together about 2,600 to 4,200 GPU-hours, which is five to seven
days of the method line's 24 GPUs. Whatever is
free beyond that goes to the backlog of each plan (more seeds, the remaining
tasks), never to idle GPUs.

## 8. Measurements common to sessions A and B

Defined in the common document, Sections 8.2 and 8.3, and built once by session
B (`arms/eval/`). Session S implements the same definitions on its cluster.

- **Each base's own measures first:** planning success under its protocol, or
  return; and its own readouts where it has them (in the content-and-geometry
  setup: the readout of the block's pose and of the cube's height, by that
  paper's protocol).
- **The readers.** Small networks trained to recover a quantity from the
  representation: a linear one (ridge regression) and one with two hidden
  layers of 256 units. They read the representation as the theory defines it,
  the encoder's output plus the fixed noise, with a fresh draw for every
  frame. Their size is fixed as stated. Each result records the reader's
  training set and seeds. The evaluation line reuses these readers, so they
  must not drift.
- **The noise score** (code name LEAK): the best reader's score for anything
  that is redrawn in every frame (which random frame is in the background; the
  position of the shape in NoisyShape; the image in the patch of 7.5). At most
  0.1 counts as "not held".
- **The true-state score** (code name COVER): the worst reader's score among
  the quantities of the true state that the simulator provides. Reported
  beside the base's score.
- **Usage**: for each dimension of the representation, the standard deviation
  of the encoder's output over the fixed noise.

**The conversion table.** One per base and task, kept in the milestone report:

| Row | Condition | Reported |
|---|---|---|
| the base as published (and, in 7.1, the variance floor alone) | each condition of its pillar | the benchmark's measure per seed; the readouts and scores above |
| the converted model | the same | the same, and the paired difference with its 95 percent interval |
| the two extra cells of the two-by-two table, where it is run | the screening task and budget | the same |

## 9. What changes against the four technical documents (sessions A and B)

Those documents were written for one session that builds a shared setup first
and three sessions that follow it, on the design side's cluster. On the shared
machines:

1. **Order.** Benchmark work starts on the first day. Sessions A and B do not
   run the simulated parts of their variants' documents (their Parts B to D);
   session S does, on the design side's cluster.
2. **Unit checks stay required.** No training run uses a loss whose unit
   checks (Part A of the variant's document) have not passed.
3. **Mechanics.** Where the technical documents name a scheduler launcher,
   `arms/LIMITS.yaml`, the frontier helper, worktrees under `.tmp/`, or a
   cold-read step, use your own dispatcher and `QUEUE.md`, your records of
   Section 10, and your own worktrees on the shared disk. A "card" of the
   technical documents is a `QUEUE.md` entry with its question, its single
   change, its predicted numbers written before launch, and its decision rule.
4. **Things that exist only on the design side's cluster**, and what to use:

   | Named in the technical documents | Use instead |
   |---|---|
   | `.tmp/own-cluster/`, the branch `runs/own-cluster-20261121` (the public baseline's trainer and planner as they run there) | the native LeWM training and planning harness you already run on the shared disk, or the public code (`lucas-maes/le-wm`, with the library stable-worldmodel; both under the MIT licence) |
   | `as_jepa_lewm/`, `as_jepa_tools/` | the same packages in your copy of the repository; if a named file is missing, write what the step needs |
   | `experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md` | the campaign records under your own run folders; session B's own closeout of 2026-11-26 covers the same ground |
   | `~/code/sparse-update` (the project's reproduction of the content-and-geometry setup) | its copy under `third_party/content-geometry-setup/` on the fetched branch |
   | `frontier/records/literature/...` | `docs/lingjing/handoff/refs/...` |

5. **Limits.** There is no number of GPU-hours. The limit is the machines of
   Section 6 and the rule that no run is launched only to occupy a GPU.
6. **Bases and benchmarks.** Section 7 of this document replaces the PushT,
   TwoRoom and Cube parts of the three variant documents (their Parts E to G,
   or D to F): the bases are those of Section 7, each on its own benchmark,
   and the noise conditions of the technical documents are supporting tests
   only (Section 7.5).
7. **Gates.** The gates on simulated worlds (U apart) belong to session S. For
   A and B the milestones of their plans stand in the place of Gates B1 to B3.

## 10. Records and reporting (sessions A and B)

Campaign roots on the shared disk: `runs/lingjing_goals/method/A/` and
`.../B/`. Each holds `STATUS.md`, `QUEUE.md`, `DECISIONS.md`, `PROPOSALS.md` and
`milestones/`, as the goals README describes. The older folders
`runs/lingjing_goals/A/`, `B/` and `C/` stay as they are.

- **`STATUS.md`, top 15 lines, in English:** what is established (with counts,
  for example "reached the goal in 131 of 150 episodes"), what is running and
  when it ends, what is next, and "Questions for the design side". Update it
  after every batch and at least every six hours while anything runs.
- **At each milestone:** a report in `milestones/<id>.md` with the question,
  the conversion table with file paths, what is and is not matched in each
  comparison, the conclusion in two sentences, and what it changes. Then one
  short message in the session's chat, at most 150 words: the result first, as
  counts, in plain words; what is next; any question.
- **A result that contradicts the theory:** report it as it is, with the run;
  look for the cause in the implementation and the estimate first; put it
  under "Questions for the design side". Do not reword a statement of the
  theory and do not tune a test until it agrees.
- **Between sessions:** a session does not tune against the other session's
  results. The comparison of the variants is assembled by the design side from
  the common measurements.
- The design side reads `STATUS.md` through the session chats, since the
  machines cannot push to the status branch. If pushing becomes possible, mirror
  the compact files as the goals README says.

Session S records in the project records of the design side's cluster, as the
common document's Section 12 says.

## 11. Limits, and what needs agreement first (sessions A and B)

Free without asking: every run inside your machines that a `QUEUE.md` entry
justifies; downloading the public code and the released weights of a base
method, and public data of at most 200 GB, recorded in `DECISIONS.md` with
source and licence; any technique admitted by the common document, Section
5.7, with its entry in `PROPOSALS.md`.

Write the question to the design side first, and go on with other work
meanwhile: a base whose licence forbids research use or whose repository has
no licence; a download above 200 GB; a sixth machine or any machine outside
the five; presenting as a result a model that breaks one of the two conditions
(common document, Section 5.6) or that keeps a frozen pretrained encoder;
deleting anything you did not write.

## 12. Risks and responses

- *The two sessions drift apart in how they measure.* Only session B changes
  `arms/eval/`; A uses tagged versions and records the tag
  with every result.
- *A base does not reproduce.* A base is used as a comparison only after its
  published number is reproduced within 5 points, or the gap is investigated
  for at most three days and then reported beside the published number. A base
  that does not train at all is dropped, with a note.
- *The converted model matches the base everywhere.* That is a finding. Report
  the two side by side with the readers' scores; the design side decides what
  it means for the claim.
- *A session's messages are held in its queue again.* Each plan is complete in
  the fetched branch; a session that has received its starter prompt needs no
  further message to continue to its last milestone and then its backlog.
- *The evaluation line reclaims dev6 or a borrowed GPU.* The borrowed job
  checkpoints and exits within 15 minutes (Section 6a, item 3) and resumes on
  the next free GPU.
- *GPUs sit idle.* The daily line of Section 6a, item 6 shows it; the fault is
  written with its cause and fixed the same day.
