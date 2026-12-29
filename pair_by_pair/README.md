# Pair-by-Pair Video Scene Graph Generation

We generate video scene graphs with a single Qwen2.5-VL-3B model fine-tuned with LoRA. Given a video and its object mask tracks, a small network proposes up to 90 object pairs, and the model predicts the relation and its time span for each pair in one pass.

## Results

We compare with [TraSeR](https://arxiv.org/abs/2602.23543) (Synthetic Visual Genome 2) on three benchmarks: SVG2test (100 videos), PVSG-val (62) and VidOR-val (835). Both models receive the same ground-truth object masks. The TraSeR rows are its released weights, scored by us with the same code and judge as our model. All values are percentages, and the best value is in bold.

### Exact match

| | SVG2test | | | PVSG-val | | | VidOR-val | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Relation** | P | R | F1 | P | R | F1 | P | R | F1 |
| TraSeR | 11.96 | **17.76** | 14.29 | 4.71 | 8.15 | 5.97 | 31.83 | 28.38 | 30.01 |
| **Ours** | **32.19** | 16.88 | **22.15** | **9.53** | **8.88** | **9.19** | **45.82** | **31.84** | **37.57** |

F1 gain over TraSeR with 95% confidence interval: +7.86 [4.88, 10.96] on SVG2test, +3.22 [1.12, 5.29] on PVSG-val and +7.56 [6.45, 8.64] on VidOR-val.

### LLM-judged match

**Judge: Gemini 4** (model ID `gemini-4-hydrogen-low`, low reasoning effort). The judge compares each predicted word with the ground-truth word and assigns one of the five categories defined in the TraSeR paper: *identical*, *synonym*, *hypernym/hyponym*, *semantic overlap* or *mismatch*. Every category except *mismatch* counts as correct. The judge sees only the two words, not the video or the name of the model.

**Triplet recall, relation recall and object accuracy** (the metrics used in the TraSeR paper)

| | Triplet recall | | | Relation recall | | | Object accuracy | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | SVG2test | PVSG | VidOR | SVG2test | PVSG | VidOR | SVG2test | PVSG | VidOR |
| TraSeR | **20.93** | 8.36 | 29.24 | **25.95** | 13.52 | 30.94 | **59.52** | 59.28 | 93.38 |
| **Ours** | 16.25 | **11.25** | **32.55** | 21.87 | **14.34** | **34.35** | 57.25 | **60.14** | **94.91** |

**Triplet precision, recall and F1**

| | SVG2test | | | PVSG-val | | | VidOR-val | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | P | R | F1 | P | R | F1 | P | R | F1 |
| TraSeR | 14.75 | **20.93** | 17.30 | 6.50 | 8.36 | 7.31 | 33.16 | 29.24 | 31.07 |
| **Ours** | **30.57** | 16.25 | **21.22** | **12.64** | **11.25** | **11.90** | **47.33** | **32.55** | **38.57** |

**Relation precision, recall and F1**

| | SVG2test | | | PVSG-val | | | VidOR-val | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | P | R | F1 | P | R | F1 | P | R | F1 |
| TraSeR | 18.12 | **25.95** | 21.34 | 10.01 | 13.52 | 11.50 | 35.29 | 30.94 | 32.98 |
| **Ours** | **40.61** | 21.87 | **28.43** | **16.19** | **14.34** | **15.21** | **50.08** | **34.35** | **40.75** |

### Metrics

- **Relation:** correct if the ordered object pair and the predicate are correct and the predicted time span overlaps the ground truth with IoU ≥ 0.5.
- **Triplet:** correct if the relation is correct and both object names are correct.
- **Object accuracy:** share of ground-truth objects that are named correctly.

## Method

1. **Mark** up to 40 objects in the video.
2. **Propose** up to 90 object pairs with a small neural network.
3. **Predict** the relation and its time span for each pair, or an empty list if there is no relation.
4. **Filter** the predictions: keep a relation if P(relation exists) × P(first predicate token) ≥ 0.20. In clips longer than 32 s, a relation spans the time in which both objects are visible.

### Object marks (Omni-RGPT tokens)

We re-implement the token marks of [Omni-RGPT](https://arxiv.org/abs/2501.08326) on Qwen2.5-VL-3B.

- There are 40 learned vectors, `<|mark_1|>` to `<|mark_40|>`, one per object (at most 40 objects per video).
- Mark *k* is added to every visual token that object *k*'s mask covers by at least 30%. A small object still gets its best-covered token.
- The same vector is used for `<|mark_k|>` in the text, so "object 3" in a question points to the pixels of object 3.
- During training, the marks are shuffled between objects in each video, so that no mark becomes tied to a particular kind of object.

### Pair proposer network

A small MLP (37K parameters) scores every ordered object pair, and the 90 highest-scoring pairs are passed to the model. It uses only mask geometry, without pixels or object names.

`24 features → linear (128) → 2 residual blocks → linear → score`

It is trained on 24,000 SVG2 videos to predict whether a pair has a labelled relation (binary cross-entropy). It uses 24 features; the 12 most important ones in our feature analysis are:

| # | Feature | Meaning |
|---:|---|---|
| 1 | Both visible | share of frames where both objects are visible |
| 2 | Visibility, smaller object | share of frames where it is visible |
| 3 | Size ratio | log of area A / area B |
| 4 | Horizontal distance | mean distance between the centres |
| 5 | Object count | number of objects in the video |
| 6 | Size, larger object | mean mask area |
| 7 | Visibility, larger object | share of frames where it is visible |
| 8 | Overlap | box intersection / smaller box |
| 9 | Size, smaller object | mean mask area |
| 10 | Motion, smaller object | how much its centre moves |
| 11 | Last touch | when the two objects last touch |
| 12 | Motion, larger object | how much its centre moves |

## Fine-tuning

The base model is [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). We fine-tune its language model with LoRA and learn the object marks. All original weights stay frozen.

| Component | Status | Trained parameters |
|---|---|---:|
| Language model, all 36 layers: LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | **Trained** | 119.7M |
| 40 object mark vectors | **Trained** | 0.08M |
| Pair proposer network | **Trained separately** | 0.04M |
| Vision encoder and visual projector | Frozen | – |
| Original language model weights, token embeddings, output head | Frozen | – |

| Setting (final stage) | Value |
|---|---|
| LoRA rank / alpha | 64 / 128 |
| Learning rate | 5e-5 for LoRA, 1e-3 for the object marks |
| Optimizer | AdamW, no weight decay, gradient clipping at 1.0 |
| Schedule | 5% linear warm-up, then cosine decay to 10% |
| Batch size | 8 videos (gradient accumulation) |
| Epochs | 1 |
| Video input | up to 32 frames, up to 336 × 588 pixels each |
| Loss | cross-entropy on the pair answers + 0.5 × cross-entropy on the object names |

## Dataset split

All training videos come from the SVG2 training splits that TraSeR also uses. The model is trained in three stages, one pass over each list:

| Training stage | PVD | SA-V | VidOR | VidVRD | VIPSeg | Total |
|---|---:|---:|---:|---:|---:|---:|
| 1. Object marks, full graph as output | 34,322 | 17,870 | 1,118 | – | – | 53,310 |
| 2. Pair-wise prediction | 12,000 | 12,000 | – | – | 2,138 | 26,138 |
| 3. Final stage | 3,446 | 3,529 | 6,607 | 760 | 639 | 16,381 ¹ |

¹ Includes 1,400 VidOR and VidVRD videos used a second time, with the stage 2 model's own answers as targets. Stage 3 also repeats some stage 2 videos. In total we use about 86K different videos; TraSeR's released recipe uses about 604K.

| Test set | Videos |
|---|---:|
| SVG2test | 100 (67 VIPSeg, 33 SA-V) |
| PVSG-val | 62 |
| VidOR-val | 835 |

Settings were chosen on separate development videos, not on these test sets. The 0.20 threshold and the 32 s rule were also chosen on development videos, after test scores of an earlier version were known.

## Code

| Folder | What it does |
|---|---|
| `core/` | `train_run.py` trains, `decode_run.py` runs inference; the model is in `kt_D.py` |
| `pair_picker/` | mask geometry features, and the network that picks the pairs |
| `scoring/` | `score.py` reproduces the exact-match table, `judged.py` the LLM-judged tables |
| `experiments/M1.json` | settings of the final model |

```bash
pip install torch transformers==4.54.1 "tokenizers<0.22" pycocotools pyarrow pillow numpy
export SVG2_ROOT=/path/to/data

python core/train_run.py  --config experiments/M1.json --out runs/M1
python core/decode_run.py --config experiments/M1.json --weights runs/M1 --out runs/M1 --which bench
python scoring/score.py   --rows runs/M1/bench.jsonl   # exact match
python scoring/judged.py  --rows runs/M1/bench.jsonl   # LLM-judged match
```
