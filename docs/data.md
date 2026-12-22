# Where Dhad’s data came from

Start with the [Arabic scenarios](../data/README.md) and the [classroom corpus](../examples/corpus.txt). You can run the classroom exercises without downloading a third-party corpus. The original educational examples are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](../NOTICE) for credit and scope.

The historical experiments used additional material. [`sources.json`](../data/sources.json) records the source links, file hashes, mixtures and known gaps. The third-party text, token shards and teacher drafts stay with their respective sources. Each source keeps its own terms. The repository’s software and teaching licenses exclude the learned tokenizer and model weights, which are published separately on Hugging Face under [their own terms](models.md).

## Follow the training sequence

### 1. Learn the tokenizer

The 32,000-entry byte-level BPE tokenizer used a sample of **377,607 training documents**. The sampler recorded 202,921 FineWeb2-HQ documents, 151,380 Shamela pages, 22,807 Arabic Wikipedia articles and 499 Hindawi books. Document counts differ from token shares because document lengths vary. The ledger separates held-out counts. These early streams lack pinned revisions.

During fitting, CAMeL Tools inserted Arabic morphological boundaries with `d3tok` to constrain which symbols could merge. The [CAMeL Lab code](https://github.com/CAMeL-Lab/camel_tools/blob/master/LICENSE) carries MIT terms. The [resource catalog](https://camel-tools.readthedocs.io/en/stable/reference/packages.html) lists GPL v2 for `disambig-mle-calima-msa-r13` and `morphology-db-msa-r13`. Neither resource ships here. Inference uses the fitted tokenizer without the analyzer.

### 2. Pretrain Base D

After filtering and deduplication, the pool held 3,390,523,663 tokens. The packer shuffled documents with seed 30977, drew 4,325,208 documents and clipped the final one to fill the training budget. These are the **actual tokens used**. Reserved evaluation inputs contribute zero.

| Input pack | Tokens | Contents |
|---|---:|---|
| `web5` + `web11` | 1,122,936,181 | Two Arabic FineWeb2 files |
| `legacy_ar` | 902,038,786 | Seven earlier shards drawn from FineWeb2-HQ, monthly Wikipedia, Shamela, Hindawi and Tashkeel |
| `edu1` | 573,324,149 | Arabic translations of FineWeb-Edu |
| `curated` | 382,343,163 | Earlier selection of Arabic Wikipedia, FineWeb2, translated FineWeb-Edu and Hindawi books |
| `hq50` | 11,624,536 | One further Arabic FineWeb2-HQ file |
| `prose` | 7,774,657 | Filtered HPLT pages and selected Open Arabic Books chapters |
| **Total** | **3,000,041,472** | |

![What Base D read: 3,000,041,472 tokens in six packs, with the license label each source shows. Shamela and Tashkeel, inside legacy_ar, have unresolved rights.](../assets/data-sources.svg)

The composite packs retained totals at the pack level. An exact final share for each book, website or component dataset cannot be recovered from these counts. The ledger preserves available input hashes even where the upstream revision is missing. The historical replay is incomplete.

### 3. Teach Chat to answer

Chat started from Base D. Its **45,663 turns** contain 2,092,688 tokens including prompts. Only the final reply and end marker contributed to the supervised loss, for **499,737 target tokens**. In particular, a long passage followed by a one-word answer gives very little training in writing paragraphs.

| Training material | Turns | What changed |
|---|---:|---|
| Paired contrasts | 12,600 | 6,300 pairs changing a role, operation, order or other detail |
| Earlier QA packs | 26,595 | Screened subsets covering arithmetic, short questions, relationships and conversation |
| Arabic dialogue written for this run | 756 | Short conversations across registers |
| [TyDi QA GoldP](https://huggingface.co/datasets/google-research-datasets/tydiqa) | 2,700 | Arabic training passages with extracted spans. Validation examples helped exclude overlaps |
| [Aya Dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 1,721 | Selected original Arabic annotations, including 72 longer answers |
| [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | 4 | Selected Arabic exchanges |
| [AEConvs](https://huggingface.co/datasets/afnankhth/AEConvs) | 21 | Ten reviewed groups reformatted into conversational turns |
| Other writing examples | 1,266 | 947 Arabic Wikipedia leads paired with synthetic requests and 319 scene or personal examples |

The source tags in the ledger let you check this regrouping. The earlier QA packs include **992** question–reply pairs matched to historical Kimi teacher drafts and **448** matching geography rows from a pack that used [GeoNames](https://www.geonames.org/export/) country records with Arabic labels added. These are subsets of the 26,595 turns. The teacher was Moonshot AI’s Kimi. The original provider agreement and rights to reuse those outputs were not verified.

### 4. Isolate one skill

CE and Align each started from Chat. Both used the same 320 groups of eight synthetic prompts, with 2,560 examples in total. Each group varied person order, value assignment and the person asked about. The 256 matched and 256 fresh prompts were held out. See [the experiment notes](experiments.md) for how to evaluate all eight answers together. The separate historical 700-question retention check is outside these files.

## Credits and reuse conditions

These notes summarize the publishers’ labels and identify issues to check before reusing material. A database license may cover a collection while the underlying works have separate rights. No single grant covers the historical mixture.

- **Web collections.** Dhad used information from [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) by Hugging Face, [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) by EPFL and [FineWeb-Edu Arabic](https://huggingface.co/datasets/nizarun/FineWeb-Edu-Arabic-24M) by nizarun, made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The translation derives from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Preserve its [upstream notice](https://huggingface.co/datasets/nizarun/FineWeb-Edu-Arabic-24M/blob/f53906e9cd10cab261f44a89a59c8496b5c99ce8/NOTICE.md) and review [Common Crawl terms](https://commoncrawl.org/terms-of-use). [HPLT v3](https://hplt-project.org/datasets/v3.0) applies CC0 to the packaging only. Check page-level rights separately.
- **Arabic Wikipedia contributors.** The [monthly collection](https://huggingface.co/datasets/omarkamali/wikipedia-monthly) labels its release CC BY-SA 4.0. The [Wikimedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia) lists CC BY-SA 3.0 and discusses GFDL exceptions. Keep article URLs, revision history and attribution, check [Wikimedia’s terms](https://dumps.wikimedia.org/legal.html) and identify modifications. This also matters for article leads and passages inside other datasets. The complete historical article mapping is unavailable.
- **Books.** [The Arabic E-Book Corpus on Hugging Face](https://huggingface.co/datasets/mohres/The_Arabic_E-Book_Corpus) and [Bayanat Labs’ Open Arabic Books](https://huggingface.co/datasets/Bayanat-Labs/open-arabic-books) carry CC BY 4.0 labels. The latter credits [Andreas Hallberg, University of Gothenburg, 2024](https://doi.org/10.5878/7rbh-gy93), the Hindawi Foundation and each book’s contributors. The prose selection used chapters from untranslated originals. Consult [book-level license notes](https://huggingface.co/datasets/Bayanat-Labs/open-arabic-books/blob/39876c0e7f28c2d16887c7c139800e0df9f87263/LICENSE-sources.md) and the 55 candidate book URLs in the ledger. Retain author, translator, edition and design credits where applicable.
- **Unresolved rights.** [Shamela4](https://huggingface.co/datasets/AuthenticIlm/Shamela4_Full_DB#license) shows MIT metadata, while the card specifies research and personal use and identifies rights held by editors and publishers. This affects both tokenizer and base ancestry. [Arabic Tashkeel](https://huggingface.co/datasets/Abdou/arabic-tashkeel-dataset) shows MIT metadata and mixes several sources, including Shamela and Wikipedia with machine-added diacritics. Check the constituent works and generated material separately. If permission is unclear, omit the source from a new run.
- **Instructions and facts.** Google Research’s TyDi QA, Cohere for AI’s Aya Dataset and OpenAssistant’s OASST1 cards above list [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Preserve applicable notices and document changes. [Afnan Alkhathlan and Abdulrahman A. Mirza’s AEConvs](https://doi.org/10.3390/data11040085) uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). GeoNames requests attribution under [CC BY](https://www.geonames.org/export/). Check privacy and third-party content before sharing excerpts.

## Verify one source yourself

Open the dataset card first. After reviewing its terms, use the revision URL in the ledger for the selected file. For example, this checks a local copy of the original AEConvs CSV from the repository root. It makes no network request.

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path
import json

ledger = json.loads(Path("data/sources.json").read_text(encoding="utf-8"))
files = ledger["broad90_chat"]["upstream_inputs"]
entry = next(row for row in files if row["source"] == "aeconvs")
print(entry["url"])
path = Path("AEConvs.csv")
if path.exists():
    actual = sha256(path.read_bytes()).hexdigest()
    print("Matches recorded input" if actual == entry["sha256"] else "Different bytes")
PY
```

The URLs identify recorded inputs. Availability can change. A matching hash establishes byte identity only. In `one90`, compare the checked-in files against `published_jsonl_sha256`. The separate historical hashes cover the original in-memory objects serialized with Python’s `json.dumps` using sorted keys and unescaped Unicode. Keep your own records of revisions, exclusions, attribution and split membership when you build a new mixture.
