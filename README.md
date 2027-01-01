# LLMs Can Be Judgy Too

**A language model, fine-tuned on one designer's feedback, acts as the judge that trains an agent to draw a character's facial expressions.**

**Status: finished.** This is the final paper project of Philip Bui for CS 138 Reinforcement Learning at Tufts University. The work ran from February to May 2025.

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE) ![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)

| Human feedback only | Hybrid | Language model only |
|---|---|---|
| <img src="face/data/hf_generated/face_7.png" width="200" alt="Line drawing of a face by the model trained on human feedback only"> | <img src="face/data/hf+llm_generated/face_7.png" width="200" alt="Line drawing of a face by the hybrid model"> | <img src="face/data/llm_generated/face_7.png" width="200" alt="Line drawing of a face by the model trained on the language model's rewards only"> |

Each trained model drew its own face for situation 7, "Discussing strategy with a trusted ally during a high-stakes moment".

## Why

Reinforcement learning from human feedback needs many human judgments. A character designer has time for only some of them. This project asks whether a large language model (LLM), fine-tuned on the designer's first judgments, can give the rest of the rewards.

## How it works

1. The state is a vector of 777 numbers. It joins a text embedding of the situation with sentiment and emotion scores (paper, pages 5 and 6).
2. A policy trained with Proximal Policy Optimization (PPO) sets 20 facial action units, each at one of four levels (page 6). Action units are the muscle movements of the Facial Action Coding System.
3. The policy proposes five faces per situation, and [py-feat](https://py-feat.org) draws them.
4. A judge marks each face as valid or invalid and ranks the valid ones. The judge is the designer or the fine-tuned language model.
5. A valid face earns `(1 - rank / valid) * 3`, and an invalid face earns `-0.2` (page 7).

The paper compares three ways to spend ten epochs of human feedback (pages 7 and 8). One epoch is one pass through the 30 situations.

| Setup | Training of the policy |
|---|---|
| Human feedback only | 10 epochs with human rewards |
| Language model only | 20 epochs with rewards from the fine-tuned model |
| Hybrid | 10 epochs with human rewards, then 10 with rewards from the fine-tuned model |

All three setups train for one fictional character, Kaelen Emberthorn.

## Results

Twelve survey participants rated the faces of the three models for 30 situations from 1 (very inaccurate) to 5 (very accurate).

| Model | Mean rating | Standard deviation |
|---|---|---|
| Human feedback only | 2.85 | 0.68 |
| Hybrid | 3.07 | 0.46 |
| Language model only | 3.12 | 0.64 |

The means and standard deviations are in Table 1 on page 10 of [the paper](docs/llms-can-be-judgy-too.pdf). Each mean is taken over the average ratings of the situations, and each standard deviation is the spread of those averages. No significance test was run.

The ratings themselves are not distributed. This table is the summary that the project shares.

## Limits

- The human feedback stops at ten epochs (page 11).
- The models run in 4-bit form with small batches because of the graphics memory (page 11).
- The participants are a small convenience sample (pages 11 and 12).
- The study covers one character, with one policy per setup.

## Requirements

- Linux and Python 3.11
- An NVIDIA GPU with at least 16 GB of memory. The paper used a GeForce RTX 4090 Laptop GPU with 16 GB and 64 GB of main memory (page 5)
- A [Hugging Face](https://huggingface.co) account with access to [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct), which Meta grants on request

## Install

```
git clone https://github.com/phbui/persona.git
cd persona
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install flash_attn==2.7.4.post1 --no-build-isolation
echo "hf_key=YOUR_HUGGING_FACE_TOKEN" > .env
```

`flash_attn` builds against the installed PyTorch, so it comes second. When no prebuilt file fits your system, the build also needs the NVIDIA CUDA toolkit.

## Run

```
cd face
python app.py
```

The wizard asks for a character, a policy, a language model and a mode.

- **Human Feedback Mode** shows five faces per situation for you to mark and rank.
- **Auto Training Mode** lets the fine-tuned language model give the rewards.
- **Novel Generation** draws one face per situation and saves the files in `face/data/generated/`.

## Train the models

The adapter checkpoints of the language model and the trained policies are not distributed. The same command makes new ones:

```
cd face
python app.py
```

1. Choose "Train New RL Model" and "Finetune New LLM Model", and name both.
2. Choose "Human Feedback Mode" with 10 epochs. The policy goes to `face/models/rl/`. After the last epoch the language model is fine-tuned on your judgments, and its adapter goes to `face/models/llm/`.
3. Start the program again with the fine-tuned model and choose "Auto Training Mode". A new policy with 20 epochs gives the language model only setup. The policy of step 2 with 10 more epochs gives the hybrid setup.

`set_auto` in `face/ai/manager_policy.py` holds the exploration settings of both automated setups. The language model only values are active, and the hybrid values stand below them as comments.

The base model is Meta Llama 3 8B Instruct, under the [Meta Llama 3 Community License](https://github.com/meta-llama/llama3/blob/main/LICENSE). That licence also governs adapters that you train and share.

## Evaluate

`face/data_analysis.py` computes the results table from a Qualtrics dashboard export. Put your own export in `face/data/responses/`.

```
cd face
python data_analysis.py
```

The average reward per epoch of each setup is in `face/data/hf_rewards.csv`, `face/data/hf+llm_rewards.csv` and `face/data/llm_rewards.csv`.

## Repository layout

| Path | Content |
|---|---|
| `docs/` | The paper |
| `face/` | The code of the paper: the wizard, the policy, the reward model and the survey analysis |
| `face/data/` | The character, the 30 situations, the reward curves and the 90 drawings of the three models |
| `speech/` | Unfinished dialogue system, outside the paper |
| `requirements.txt` | Pinned Python packages |

## Speech module

`speech/` is unfinished work outside the paper. It explores dialogue for a game character with a memory graph and reinforcement learning. It needs a Neo4j database and reads `NEO4J_URI`, `NEO4J_USERNAME` and `NEO4J_PASSWORD` from `.env`. Its tests in `speech/test/` need that database or the downloaded language models.

## Paper

Phi Bui, [LLMs Can Be Judgy Too: Fine-Tuning Language Models for Reinforcement Learning with Human Feedback](docs/llms-can-be-judgy-too.pdf), course paper, Tufts University, 2025. It is also on [Are.na](https://www.are.na/block/36403350).

## Credits

- Philip Bui: sole author of the paper and the code, for CS 138 Reinforcement Learning at Tufts University.
- Twelve anonymous participants rated the faces.
- Models: [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct), [flan-t5-base](https://huggingface.co/google/flan-t5-base), [sentiment-roberta-large-english](https://huggingface.co/siebert/sentiment-roberta-large-english) and [emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base). The code downloads them, and the repository holds none of them.
- Software: [py-feat](https://py-feat.org), [PyTorch](https://pytorch.org), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [PyQt6](https://pypi.org/project/PyQt6/).

## How to cite

[CITATION.cff](CITATION.cff) holds the citation data.

```bibtex
@techreport{bui2025judgy,
  author      = {Bui, Philip},
  title       = {{LLMs} Can Be Judgy Too: Fine-Tuning Language Models for Reinforcement Learning with Human Feedback},
  institution = {Tufts University},
  year        = {2025},
  url         = {https://github.com/phbui/persona}
}
```

## Licence

The code is under the [MIT licence](LICENSE). The paper in `docs/` and the drawings in `face/data/` are under the [Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/) (CC-BY-4.0). Copyright 2025 Philip Bui. PyQt6 has its own terms, the GNU General Public License version 3 or a commercial licence.

## Help

Ask questions and report problems on the [issues page](https://github.com/phbui/persona/issues). [CONTRIBUTING.md](CONTRIBUTING.md) has the set-up steps.
