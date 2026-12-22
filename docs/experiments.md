# What Dhad learned, and where it failed

**Can the model tell who likes tennis when we swap the sports?** The starting chat model got every variation right in two of 32 unfamiliar scenarios. A small round of focused training raised that to 16. On a broader test it lost 31 previously correct answers and gained 24.

Run these commands from the repository root to see both sides of that result. They read the recorded answers on a CPU using the Python standard library.

```bash
PYTHONPATH=src python -m dhad90.benchmark --show n03
PYTHONPATH=src python -m dhad90.benchmark --show n27
```

The [data guide](../data/README.md) explains the JSONL files and how to score new replies. The [scorer](../src/dhad90/benchmark.py) recomputes the one-attribute results. The other studies below are historical summaries. Their larger corpora and review packets are outside this repository.

## A success you can inspect

> الرياضة المفضلة لدى أنس هي التنس، أما سمير فرياضته المفضلة هي الجري.
>
> ما الرياضة التي يفضلها أنس؟ اكتب اسمها في كلمة واحدة.

The first four rows of scenario `n03` show what happens when either the question or ownership changes.

| Anas prefers | Samir prefers | Asked about | Expected | Chat parent | CE |
|---|---|---|---|---|---|
| التنس | الجري | أنس | التنس | كرة | التنس |
| التنس | الجري | سمير | الجري | سمير | الجري |
| الجري | التنس | أنس | الجري | كرة | الجري |
| الجري | التنس | سمير | التنس | سمير | التنس |

![One situation, eight questions: the sports passage as written, with the sports exchanged, with the people in reverse order and with both changes, each asked about Anas and about Samir.](../assets/eight-questions.svg)

Reverse the order of the two people and repeat those four questions. CE passed all eight, while the parent missed all eight. An answer rule that always picks the first sport can score 4/8. This is why we count a scenario as solved only at **8/8**.

### A failure with the same structure

> أضافت دعاء إلى الشاي بعض النعناع وأما ريم فأضافت إليه بعض الهيل.
>
> ماذا أضافت دعاء إلى الشاي؟ أجب بكلمة واحدة.

The correct reply here is النعناع. CE returned الشاي in **every** variation of `n27`, including the questions about Reem. Across all 79 CE errors on fresh prompts, six were exactly the other person’s value, 48 were another word from the passage, 13 included one of the values in a longer reply and 12 fell outside those categories. The strict one-word score can reject a meaningful paraphrase.

## The experiment behind those replies

Base D is a 90M-class Arabic decoder initialized from scratch. The **parent** is its instruction-tuned Chat descendant. We trained two separate copies on the same [2,560 synthetic examples](../data/train.jsonl). Each example describes two people and one attribute. We changed only the training objective between the copies.

| Method | What the optimizer saw |
|---|---|
| CE | Cross-entropy on the assistant's answer tokens and the end-of-sequence token (EOS). All prompt tokens were excluded from the loss. |
| Align | The same loss plus 0.35 times the mean negative log attention from the final prompt token to the first token of the correct value in the context. This extra training signal comes from the answer label. |

We selected one head in each of the final four layers using only the first 16 training examples. For each layer, we chose the head with the largest mean attention to the target position. We used the same initialization and head selection for both runs. Generation used only the prompt and the resulting model weights.

<details>
<summary>Training and scoring settings</summary>

- We updated the query and key projection weights in layers 6 through 19, counting from zero. This trains 6,193,152 of 89,234,496 parameters. Embeddings, output head, value projections, feed-forward blocks and normalization weights stayed fixed.
- The published row order records the original shuffle with seed 93617. Read eight rows per batch for 320 updates, one pass in CPU FP32. We used 69,160 prompt tokens and 6,620 assistant targets including EOS.
- AdamW used betas (0.9, 0.95), weight decay 0.01 and gradient norm clipping at 1. The learning rate rose linearly to 0.00018 over ten steps, then followed a cosine schedule ending at 0.000018.
- Each one-word test ran separately from training. Both panels used greedy decoding on CPU in FP32 with a maximum of 16 new tokens including EOS. Each question was a fresh chat turn. An answer had to finish naturally and match the entire normalized reference.
- A separate test of 700 earlier questions used the original histories and a 256-token cap. The original Chat run reproduced all archived baseline replies on that test.

</details>

### Results on the two published panels

The fresh panel uses independently written Arabic situations. The matched panel reuses the training templates with different names and value combinations. Each contains 32 scenarios. A panel has 256 replies but only 32 distinct situations.

| Panel | Model | Exact /256 | All eight /32 | Change person /128 | Swap facts /128 | Reverse order /128 |
|---|---|---:|---:|---:|---:|---:|
| Fresh | Parent | 77 | 2 | 18 | 21 | 27 |
| Fresh | CE | **177** | **16** | **77** | 81 | **80** |
| Fresh | Align | 176 | 15 | 74 | **82** | 75 |
| Matched | Parent | 85 | 3 | 23 | 27 | 29 |
| Matched | CE | **230** | **22** | **102** | 105 | **109** |
| Matched | Align | 229 | **22** | **102** | **106** | 107 |

![Every recorded answer on the fresh panel, one circle per question and a dot where the reply matched. Chat matched 77 of 256 and completed 2 of 32 situations, CE 177 and 16, Align 176 and 15.](../assets/results.svg)

The final three columns count pairs where **both** answers are correct. Changing the person or swapping facts should change the answer. Reversing the order of presentation should preserve it. Each pair differs in only one of these dimensions.

CE improved exact counts on 25 fresh scenarios, tied on six and lost on one. The one-answer gap between CE and Align gives little reason to prefer the more complex objective. In a follow-up check, the four selected heads favored the correct value over its rival on 233/256 fresh prompts for Align. It still missed 57 of those 233 answers. An internal attention measure alone cannot establish understanding.

### Did earlier abilities survive?

| Model | Earlier correct /700 | Previously correct lost | Newly correct | Net reading change |
|---|---:|---:|---:|---:|
| Parent | 400 | — | — | — |
| CE | 393 | 31 | 24 | −7 |
| Align | 391 | 35 | 26 | −10 |

Before training we required 231/256 individual answers and 26/32 complete scenarios on **each** panel. We also required no net loss on the 700 questions, at most seven lost successes and no task declining by more than two. **Both experiments fell short.** Neither qualified for adding a second attribute. These thresholds are project decisions for the next trial. They do not establish a general standard for Arabic language models.

## How earlier failures shaped the test

### 1. More training did not fix the continuations

During pretraining the held-out loss fell from 3.9241 at roughly 250 million targets to 3.2442 at 3,000,041,472. Two separate continuations then gave the same starting base 250,019,840 more targets each. A random control reached 3.3061 and the more aggressively filtered mix reached 3.3017. Both were worse than the starting base. All three versions failed all 64 writing rubrics under greedy decoding. We kept the original base.

![Held-out loss of Base D at twelve checkpoints, from 3.9241 to 3.2442, with the two continuations ending at 3.3061 and 3.3017.](../assets/training.svg)

**Lesson.** Compare each new training recipe with the untouched checkpoint. Beating another continuation can still mean losing ground.

### 2. Fewer repeated phrases did not mean better writing

On 64 raw Arabic prefixes, we counted whether a normalized six-word span appeared twice in the same response. Each method had a 96-token budget. For the sampled runs in this table we used seed 731.

| Base D decoder | Repeated /64 | Passed writing review /64 |
|---|---:|---:|
| Greedy | 63 | 0 |
| Block repeated four-token sequences | 4 | 0 |
| Top-p 0.90, temperature 0.85 | 3 | 2 |
| Full distribution, temperature 1 | 0 | 0 |

Recomputing all positions without an attention cache or padding reproduced all 6,055 greedy token choices. That made a cache bug unlikely for these outputs. Changing the decoder often removed exact repetitions while the topic still drifted.

We also tried changing the training objective. Two small trials penalized repeated tokens, one with unlikelihood loss and one with a penalty that aimed to halve the probability of each successive copy. Each used the same 24 updates as a cross-entropy control, with two different training orders. Both penalties made artificial loops less likely to continue. They also made **every one of 24 intentional repetitions** less likely in both runs. On a separate set of 32 writing prompts, each run still repeated phrases in at least 31 replies and passed zero writing reviews.

### 3. Chat tuning changed the failure mode

In the Chat training mix, 42,259 of 45,663 replies had fewer than ten normalized words. On 32 requests for two or three sentences, the raw base repeated six-word spans in 30 replies and Chat in only one. Yet Chat gave fewer than ten words 18 times. Neither passed a full writing task. In a diagnostic run that prevented Chat from ending naturally, 26 of its 32 replies repeated within 96 tokens. Forcing the model to continue changes the task, but the result suggests that short answers hid some loops.

A trial adding 96 new multi-sentence responses increased the mean reply length from 19.1 to 25.6 words on another 32 prompts. Earlier short-answer accuracy stayed at 400/700. Both masked reviewers gave zero full writing passes. Asking for a longer answer still left us unsure whether Dhad had selected the right details.

### 4. Two details hid several distinct failures

A previous two-attribute trial improved single facts from 46 to 69 out of 192. Only one of 96 combined requests produced both words in order. In eight cases the model produced each answer correctly when asked separately, but in none of those eight did it combine them correctly. This prompted the smaller one-attribute task above. The training volume, trainable layers and retention strategy changed too, so this comparison cannot isolate the effect of task simplification.

## What to test next

Change only the names in one passage. In the fresh panel CE scored 153/200 when the requested name was one token and 24/56 when it spanned multiple tokens. Different topics and sentence structures could explain the gap. Build matched variants with names of both lengths before attributing the result to the tokenizer.

All writing reviews summarized here used AI reviewers. No human ratings support these figures. Each one-attribute trial used one training order, and the development panels are small. Use these results to design a new test. A claim about general Arabic ability needs fresh tasks and independent review.
