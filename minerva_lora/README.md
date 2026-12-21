Training script can be launched in colab by executing this following block of code:
fine-tune `sapienzanlp/Minerva-1B-base-v1.0` with LoRA, and compare it against `LorenzoDeMattei/GePpeTto` on held-out cantos.

* **Fine-tuned LoRA adapter:** [LorenzoMontin/minerva-1b-dante-lora](https://huggingface.co/LorenzoMontin/minerva-1b-dante-lora)
* **Data pipeline:** `minerva_lora/splitter.py` generates deterministic 90/5/5 train/val/test splits (`data/train.txt`, `data/val.txt`, `data/test.txt`).

---

## Reproducing in Google Colab

Both scripts read `HF_TOKEN` from **Colab Secrets** and clone the `fine-tuning` branch directly (no Google Drive required).

### 1. Training (`minerva_lora/training.py`)

```python
import os
from google.colab import userdata
from huggingface_hub import login

login(token=userdata.get("HF_TOKEN"))

repo_dir = "/content/Dante-LM"
if not os.path.exists(repo_dir):
    !git clone -b fine-tuning [https://github.com/lorenzomontin/Dante-LM.git](https://github.com/lorenzomontin/Dante-LM.git) {repo_dir}
else:
    !git -C {repo_dir} switch fine-tuning && git -C {repo_dir} pull

!pip install -q -r {repo_dir}/requirements.txt

os.environ["HF_HUB_REPO"] = "LorenzoMontin/minerva-1b-dante-lora"
os.environ["PUSH_TO_HUB"] = "1"

%cd {repo_dir}
!python minerva_lora/training.py
```

### 2. Evaluation(`minerva_lora/eval.py)

```python
import os
from google.colab import userdata
from huggingface_hub import login

login(token=userdata.get("HF_TOKEN"))

repo_dir = "/content/Dante-LM"
if not os.path.exists(repo_dir):
    !git clone -b fine-tuning [https://github.com/lorenzomontin/Dante-LM.git](https://github.com/lorenzomontin/Dante-LM.git) {repo_dir}
else:
    !git -C {repo_dir} switch fine-tuning && git -C {repo_dir} pull

!pip install -q -r {repo_dir}/requirements.txt

os.environ["HF_HUB_REPO"] = "LorenzoMontin/minerva-1b-dante-lora"
os.environ["GEPPETTO_ADAPTER"] = f"{repo_dir}/geppetto-dante-lora"

%cd {repo_dir}
!python minerva_lora/eval.py | tee eval_results.txt
```


## Evaluation Results

Evaluated on `data/test.txt` using non-overlapping 128-token windows (`minerva_lora/eval.py`). Lower scores indicate better performance.

| Model | Bits / char (BPC) | Per-token loss (NLL, ref only) | Qualitative notes |
| :--- | :---: | :---: | :--- |
| **GePpeTto + LoRA** | 1.957 | 4.228 | Strongest immediate *terzina* rhythm and cadence; occasional garbled tokens (`Vistor`, `sى`). |
| **Minerva-1B zero-shot** | 2.022 | 4.173 | Modern Italian prose; drifts into romance/blog metadata on famous incipits. |
| **Minerva-1B + LoRA** | **1.783** | **3.679** | Best compression and loss; adopts archaic phrasing, though web-corpus priors still surface on prompt 3. |

### Understanding the Metrics

**Negative Log-Likelihood (NLL / per-token loss)** measures how surprised the model is by each next token in the test text. A lower NLL means the model assigns higher probability to the actual words Dante wrote. However, because different models split text into tokens differently (different vocabularies), raw per-token loss is not directly comparable across architectures like GePpeTto and Minerva.

**Bits per Character (BPC)** solves that comparison problem by dividing the total NLL by the number of *characters* in the text rather than tokens. Think of it as a compression score: it tells you how many bits of information the model needs, on average, to predict the next character of the *Divine Comedy*. Lower BPC means the model predicts Dante's text more accurately regardless of its tokenizer.

---

## Sample Generations

Decoding settings: `max_new_tokens=150`, `temperature=0.8`, `top_k=50`.

### Prompt: *"Nel mezzo del cammin di nostra vita"*

**GePpeTto + LoRA**
> Nel mezzo del cammin di nostra vita, / mi fermai col sol de la stella. / Or mi volsi il maestro per la veduta / che da ogni lato 'l sol sù mi volsi...

**Minerva zero-shot**
> Nel mezzo del cammin di nostra vita mi ritrovai in un luogo a me noto: un giardino, che i miei occhi han potuto scorgere. Ed ecco una donna bellissima, in bianche vesti, i lunghi capelli, profumati di vaniglia...

**Minerva + LoRA**
> Nel mezzo del cammin di nostra vita mi ritrovai per una della campagna. / Ed elli e io ci dirigemmo a l'uom d'ogn'ambo, / perché 'l più non andar per me era superfluo. / E come un uccello che scappa dal nido...

### Prompt: *"Ahi serva Italia, di dolore ostello"*

**GePpeTto + LoRA**
> Ahi serva Italia, di dolore ostello / che 'l suo sangue è in gran parte e non è in esso? / Io non sono tu se', ma tu, non posso; ché non è questa / ch'è sua natura...

**Minerva zero-shot**
> Ahi serva Italia, di dolore ostello, di fame, di peste e di pardu. Di dolore diuto e di fame: l’Italietta...

**Minerva + LoRA**
> Ahi serva Italia, di dolore ostello, di dolore ostello. Nemmeno un pianto si può fare a tanta pena. E' stata la più cara di tutti i tempi! / Se a un uomo è lasciato di piangere una parte / del suo corpo...

### Prompt: *"L'amor che move il sole e l'altre stelle"*

**GePpeTto + LoRA**
> L'amor che move il sole e l'altre stelle: / non so se tu m'avresti dato o seco, / sì che la tua luce tu vuo' pur ch'io viva...

**Minerva zero-shot**
> L'amor che move il sole e l'altre stelle /3 – Sognando Leggendo / Sara_M (SognandoLeggendo) 28 Maggio 2011 28 Agosto 2013 Amicizia, Amore...

**Minerva + LoRA**
> L'amor che move il sole e l'altre stelle » 2013 » Marzo / La guerra che sconvolge il mondo / Pubblicato il 3 Marzo 2013 | Nessun commento...

---

## Key Takeaways & Next Steps

LoRA fine-tuning improved compression cleanly: after 3 epochs, Minerva-1B dropped from **2.022 to 1.783 BPC** on held-out cantos, outperforming GePpeTto + LoRA (1.957 BPC) on the quantitative metric.

Qualitatively, however, optimizing NLL alone does not enforce *terza rima*. Standard next-token prediction rewards archaic vocabulary and punctuation, not *ABA BCB CDC* rhyme chains or hendecasyllable meter. Strong pretraining priors also persist: famous incipits like *"L'amor che move il sole e l'altre stelle"* can still pull the model into web-quote or blog-post patterns under unconstrained sampling.

For future runs, the most promising adjustments are adding explicit stanza and line-break markers to the training data, pairing BPC with a dedicated rhyme or meter metric during evaluation, testing few-shot tercet prompts at lower temperatures, and experimenting with a higher LoRA rank or MLP target layers.


