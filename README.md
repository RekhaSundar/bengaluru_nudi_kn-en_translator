# Bengaluru Nudi: English → spoken Kannada

A small fine-tuned translator for the everyday situations newcomers face in Bengaluru, written in colloquial Kannada instead of formal, bookish Kannada.

- **Model (Hugging Face):** https://huggingface.co/learningbeetle/bengaluru-nudi-en-kn-sarvam1-lora
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/rekhasundar/bengaluru-nudi-english-kannada-everyday-phrases/data
- **Challenge:** Adaptive Intelligence Challenge (HackCulture × Adaption)

## What's here
| File | Purpose |
|---|---|
| `bengaluru_nudi_train_colab.ipynb` | Fine-tunes Sarvam-1 with LoRA on Google Colab (T4) |
| `data/bengaluru_nudi_dataset_full_plain.csv` | The dataset (`english`, `kannada`) |
| `data/test.csv` | 20 held-out sentences used to compare runs |

## Run it
1. Open the notebook in Google Colab and set the runtime to **T4 GPU**.
2. Upload the dataset CSV and `test.csv` when asked.
3. Run all cells. The last cell pushes the adapter to your Hugging Face account.

## Approach
1. **Idea:** an English → Kannada translator for newcomers, covering autos, groceries, housing, health, directions and food ordering.
2. **Data:** 843 sentence pairs drafted with AI assistance and corrected by a native Bengaluru speaker. Word-list templates add vocabulary coverage. Natural sentences add variety.
3. **Training:** LoRA on `sarvamai/sarvam-1`, with loss on the Kannada answer only.
4. **Evaluation:** 20 held-out sentences read by a native speaker. The baseline (Qwen3-4B-Base, 254 rows) got about 6/20 acceptable. Sarvam-1 (823 rows) got 18/20 acceptable and 9/20 exact.

## Style rules used for the data
Spoken endings (ಕೊಡ್ತಿರಾ, ಬರ್ತಿರಾ, ಇದಿಯಾ, ಮಾಡ್ಬೋದಾ), no ದಯವಿಟ್ಟು, loanwords in Kannada script, ಹೊತ್ತು for durations and ಟೈಮ್ when "time" is the word, first-person endings -ದಿನಿ / -ತಿನಿ.

## Limitations and next steps
Small data, so unfamiliar words can fail. Voice translation (speech recognition + text-to-speech around this model) is the next step.

## License
- Code: MIT License. 
- Dataset: CC BY-SA 4.0. 
- The fine-tuned model is a derivative of Sarvam-1 and follows the [Sarvam AI Research License](https://huggingface.co/sarvamai/sarvam-1/blob/main/LICENSE.md) (non-commercial and research use only).

## Credits
Data reviewed and corrected by Rekha Nuggehalli Sundrakrishna. Built with Hugging Face Transformers, PEFT, bitsandbytes and Google Colab. Base model: Sarvam-1 by Sarvam AI.

