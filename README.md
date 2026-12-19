- Language: kn, en
- base_model: sarvamai/sarvam-1
- library_name: peft
- tags: translation, kannada, lora, bengaluru, colloquial
- license_name: sarvam-ai-research-license
- license_link: https://huggingface.co/sarvamai/sarvam-1/blob/main/LICENSE.md

# Bengaluru Nudi (English → spoken Kannada), LoRA adapter

**Bengaluru Nudi** translates short, everyday English sentences into **colloquial spoken Kannada** as people actually say it in Bengaluru. It is aimed at newcomers who don't speak Kannada and need to talk to auto drivers, vendors, landlords, doctors and delivery people.

This repository contains a **LoRA adapter** for [`sarvamai/sarvam-1`](https://huggingface.co/sarvamai/sarvam-1). It is a proof of concept built for the Adaptive Intelligence Challenge.

## Intended use
- Short, practical sentences in situations such as autos/cabs/buses/metro, groceries and bargaining, renting a house, doctor and pharmacy visits, directions, food ordering and delivery, shopping, phone and banking, and small talk.
- Output is Kannada script only, in a spoken style. English loanwords that Bengaluru speakers use (bus, meter, doctor, discount, AC, time etc.) are written in Kannada script.

## Not for
- Medical, legal or safety-critical communication. Symptom and medicine sentences are included for everyday help only, so verify anything important with a person.
- Formal or written Kannada, long texts, or general-purpose translation.

## How to use
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "sarvamai/sarvam-1"
adapter = "learningbeetle/bengaluru-nudi-en-kn-sarvam1-lora"

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
model.eval()

def translate(en):
    prompt = f"Translate English to spoken Bengaluru Kannada.\nEnglish: {en}\nKannada:"
    x = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=100, do_sample=False)
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]

print(translate("How much is the monthly rent?"))
```
Use exactly the prompt format above, because the model was trained on it.

## Training
- **Base model:** `sarvamai/sarvam-1` (2B, built for Indian languages)
- **Method:** LoRA (r=16, alpha=32) on 4-bit quantised weights, trained on Google Colab (T4 GPU)
- **Data:** 843 English–Kannada sentence pairs from the Bengaluru Nudi dataset (https://www.kaggle.com/datasets/rekhasundar/bengaluru-nudi-english-kannada-everyday-phrases/data), with 20 sentences held out for testing. The loss was computed on the Kannada answer only.
- **Settings:** 3 epochs, learning rate 2e-4, effective batch size 16

## Data
The dataset was drafted with AI assistance and **reviewed and corrected line by line by a native Bengaluru Kannada speaker**. About half of the rows come from sentence templates filled with verified word lists (places, symptoms, groceries, dishes, appliances, areas, days, numbers). The rest are hand-reviewed natural sentences. Style rules followed throughout: spoken endings (ಕೊಡ್ತಿರಾ, ಬರ್ತಿರಾ, ಇದಿಯಾ, ಮಾಡ್ಬೋದಾ), no formal "ದಯವಿಟ್ಟು", and loanwords kept as people say them.

## Evaluation (informal, 20 held-out sentences, read by a native speaker)
| Run | Base model | Training rows | Acceptable meaning | Exact |
|---|---|---|---|---|
| 1 (baseline) | Qwen3-4B-Base | 254 | about 6 / 20 | 2 / 20 |
| 2 (this model) | Sarvam-1 | 823 | 18 / 20 | 9 / 20 |

On the same 20 held-out sentences, the Sarvam-1 model produced the correct meaning for **18 of 20** and matched the reference for **9 of 20**, up from about 6 and 2 for the first Qwen baseline. Vocabulary improved the most: "Can I take a bath?" came out as a sentence about taking a banana in the baseline and is now correct. The remaining errors are on sentences that combine ideas in new ways, and one output contained a Hindi-script word, so it still needs checking by a Kannada reader. Two of the "acceptable" outputs used more formal wording than a native speaker would choose.

*Exact* = same as the reference, ignoring spacing and the ೀ/ಿ spelling of -ತಿರಾ endings. *Acceptable* = correct meaning in understandable Kannada, which includes the exact matches. Both the base model and the amount of data changed between the two runs, so the gain can't be credited to one of them alone.

| English | Model output | Verdict |
|---|---|---|
| Can I take a bath? | ಸ್ನಾನ ಮಾಡ್ಬೋದಾ? | Exact (the baseline said something about a banana) |
| Can you use less oil? | ಸ್ವಲ್ಪ ಎಣ್ಣೆ ಕಡಿಮೆ ಮಾಡ್ತಿರಾ? | Correct meaning, wording differs |
| My order is late. | ನನ್ನ ಆರ್ಡರ್ लेट ಆಗಿದೆ. | **Failure:** right meaning, but a Hindi-script word instead of ಲೇಟ್ |
| Is the owner flexible with dates? | ಓನರ್ ಡೇಟ್ಸ್‌ಗೆ ಹೊಂದ್ಕೊಳ್ಳೋಕೆ ಫ್ರೆಂಡ್ಲಿ ಇರ್ತಾರಾ? | **Failure:** unnatural, garbled phrasing |

This is a small manual check, not a benchmark. The test sentences resemble training patterns, so real-world performance on unfamiliar sentences will be lower.

## License and attribution
This adapter is a fine-tuned **derivative of Sarvam-1** and is released under the terms of the [Sarvam AI Research License](https://huggingface.co/sarvamai/sarvam-1/blob/main/LICENSE.md): **non-commercial and research use only**. This model was modified (fine-tuned) by Rekha Nuggehalli Sundrakrishna and is **not an official Sarvam AI product** and has not been endorsed by Sarvam AI. Licensed by Sarvam AI under the Sarvam AI Research License. For commercial use, contact Sarvam AI.

## Limitations
- Small dataset, so unfamiliar words and sentence shapes can produce wrong or invented Kannada.
- Covers common Bengaluru situations only.
- Spoken Kannada varies by region and speaker, and this reflects one reviewer's Bengaluru usage.

## Next steps
Add more situations and speakers' feedback, then pair the model with speech recognition and text-to-speech for voice translation and perform transliteration for text-to-speech accuracy.
