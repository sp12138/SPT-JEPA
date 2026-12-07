Date 2026-12-07. Produced for the method-design session (direction `complete-state-redesign`) after the project lead named this paper as a possible base ("maybe related to contrastive and discretization"). The facts below were read by one fetch agent from the arXiv abstract page and the HTML of version 1, in four windows that cover the whole paper; the fetch tool caps quoted passages, so the abstract is paraphrased. Nothing was checked against the PDF, and the main session did not read the paper itself. The section "Reading against the project's objective" is the main session's and is not a statement of the paper.

# K. arXiv 2610.10013, "Scalable Patch-Level Self-Supervised Learning" (JEM), and how its loss reads in the project's notation

## The paper, as read

- Authors: Seitzer, Trivigno, Vobecký, Yi, Oquab, Vo, Siméoni, Bojanowski (Meta FAIR). Submitted 7 October 2026, version 1 only.
- What it is: a self-supervised method for images. Student and teacher vision transformers (the teacher an EMA copy of the student), no pixel decoder, no reconstruction loss, no contrastive term. Sizes from 303 million to 6.7 billion parameters.
- Premise stated in the abstract: task-relevant content is the information common to different views of an image. The loss is derived from an information-theoretic objective with interpretable terms.
- Representation used in the loss: for every patch, a categorical distribution over K = 4,096 categories, produced by a projection head, with student and teacher temperatures both 0.1. No codebook or hard assignment is described; the paper calls the discrete targets "an architectural bottleneck".
- Loss (its Eq. 11): L = w_vis L_align(visible) + w_msk L_align(masked) + w_global R_global + w_struct R_struct.
  - L_align: the KL between the teacher's and the student's categorical distributions of the patch at the same location in two views, per supervised depth. Weights 0.2 (visible patches) and 0.8 (masked patches).
  - R_global: minus an estimate of a per-patch mutual information, computed as the entropy of the batch-mean categorical distribution minus the mean entropy of each sample's distribution. Weight 1.0, lowered linearly to 0.1 over the first 12,500 steps.
  - R_struct: squared error between cosine similarities of pairs of patches of the student and of the teacher. Weight raised from 0 to 1.0.
- Views: two sets of crops of one image, with masking of the student's views and independent photometric augmentation per crop.
- Ablations (its Table 1; ViT-L, ImageNet-22k, 250,000 steps; ImageNet-1k accuracy and ADE20k segmentation score): full model 82.8 and 48.1; without L_align 63.1 and 22.4; without R_global 10.3 and 0.5; without R_struct 82.3 and 48.0; without the EMA teacher 83.0 and 47.0 (that run also changes the weighting of R_global); without independent photometric augmentation 74.8 and 31.4.
- Evaluation: image tasks only (classification, segmentation, depth, detection), with frozen backbones and light probes, against DINOv2 retrained in the same setup and against released DINOv3. No robotics, control, video or world-model experiment.
- Release: no code or weights link found in the paper text; it builds on the open implementation of DINOv3.
- Nothing in the paper treats noise in the observations or visual distractors. It attributes the drop without photometric augmentation to the invariance to pixel-level details that the augmentations induce.
- Its one reference with first author Ren is DeepMIM (Ren, Wei, Albanie, Zhang, Hu, WACV 2025), cited once for losses on intermediate layers. The "reference paper from Ren et al." of the project lead's message is the project's reference paper, "The Content-Geometry Tradeoff in World Models" (Ren, Wang, Hoang, Kuang, LeCun, arXiv 2611.35007), not this one.

## Reading against the project's objective (main session; not checked by the theory session)

The project's objective for a world model is J = R - beta KL( q(s_t | x_t) || p_theta(s_t | C_t) ), with R an information term between a frame and its representation.

- The paper's alignment term has the place of the KL: the teacher's distribution for a patch plays the posterior, and the student's distribution computed from another view plays the transition prior. Its R_global has the place of R. With final weights 1.0 on the alignment (0.2 + 0.8) and 0.1 on R_global, the loss has the form of J with beta = 10, and its schedule of R_global from 1.0 to 0.1 is a schedule of beta from 1 to 10.
- For a categorical posterior Cat(pi(x)) both terms are exact sums: I(x; s) = H(mean of pi(x)) - mean of H(pi(x)), and the rate is a KL between two categorical distributions. This is a third way to compute the information term, beside the contrastive estimate (capped at ln N) and the Gaussian closed form (an upper bound that assumes a shape): it is capped at ln K per code, a size the designer chooses, and assumes no shape. With several codes per frame the sum of their terms counts shared content more than once.
- In a world model the second view is the next frame, so augmentation is not needed, and the predictor is given the action. The EMA teacher is excluded by the project's rules; the paper's own ablation suggests it is not what keeps the method from collapsing (the term R_global is: without it accuracy falls to 10.3).
- Evidence it offers for the project: an objective of this form with the KL weighted well above the information term trains stably at large scale. The published world models nearest to the project weight the corresponding term at 0.01 to 0.1 and report collapse above; this is the first evidence on the other side, from images and with categorical codes.
- A point put to the theory session: for one categorical code per frame, the class of encoders is closed under mixtures, so it contains the noise-redrawn encoder q° of each member, and the removal statement would hold in the class actually used. This is not so for a Gaussian of fixed variance around a learned mean, nor for several codes with a factorised posterior.
- Limits of this reading: views of one image are not consecutive frames of a video; the paper's "task-relevant content is shared between views" depends on the augmentations, while the project's "the target representation is what the past and the future share" depends on the world; and nothing in the paper tests noise that is redrawn in every frame.

## Where it is used

`docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`, Section 5.8, and `docs/lingjing/handoff/2026-12-06-arms-01-decoder-free-contrastive.md`, Section 4.5 and step 6a (an optional CPU test of the categorical form on the vector world).
