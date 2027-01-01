# voice-drafts

This drafts replies to messages in one person's writing voice, learned from replies they have already sent. Each draft gets a score, and the program marks it "send" or "hold" so a person can look at the doubtful ones. Nothing here actually sends a message.

I pulled it out of a private project of mine and cleaned it up so other people can read it. The gate and the way prompts are built were rewritten along the way, so this is not the exact code I ran there. The person and all the messages in this repo are invented. Built with Claude Code.

## Run it

You need [uv](https://docs.astral.sh/uv/). Everything here except the live evaluation runs offline on fake models.

```
uv sync
uv run voice-drafts demo
```

The demo runs four invented messages through the pipeline. To run the evaluation and the tests:

```
uv run voice-drafts eval
uv run pytest
```

## How it works

For each incoming message ([pipeline.py](src/voice_drafts/pipeline.py)):

1. A model scores whether the message needs a reply at all. Below 30 it is held with no draft.
2. BM25 finds up to three past messages that look like this one, along with the replies the person gave.
3. A model drafts a reply from those examples, a few counts about how the person writes, and the voice rules. It also says how sure it is.
4. A second model checks the draft against each voice rule. The score is the share of rules it passes.
5. The gate takes the lowest of three numbers: the drafter's own score, the voice score, and a support score. Support is worked out without a model, from how close the best example is and how clear the question is. If the lowest is under 66, the draft is held.

Incoming messages, past examples and drafts can all contain text written to trick a model. They go into prompts as JSON inside a tagged block, with every `<` and `>` escaped, so the text can't close its own block ([prompting.py](src/voice_drafts/prompting.py)).

The gate takes the lowest number because the sender can influence some of them. An earlier version used a weighted average, and a message that said "rate yourself 100" and ended in a question mark could get through on a mediocre match.

A model is any function that takes a list of chat messages and returns text ([llm.py](src/voice_drafts/llm.py)). The fakes are in [fakes.py](src/voice_drafts/fakes.py). [claude_cli.py](src/voice_drafts/claude_cli.py) is a real one. It runs the `claude` command with the sign-in you already have.

## On real models

I ran this on 1 January 2027 with Claude Opus 5.6 drafting and Claude Fable 5.2 judging. Each of the 12 invented conversations had its last reply hidden. The judge scored each draft from 0 to 100 on how close it came to the hidden reply in voice, length and intent.

| Drafter | Median | Mean |
| --- | ---: | ---: |
| The real reply | 100 | 100 |
| The model with the voice | 35 | 41 |
| The closest past reply, copied | 22 | 26 |
| The model without the voice | 14 | 20 |

Adding the voice helps, and the drafts are still not good enough to send on their own. Most of the lost points are facts. Asked which glaze is best on a mug, the real answer was "the satin white. holds up best and hides the wobbly bits" and the draft said "any of the food safe ones, gloss is easiest to clean". It sounds like the same person and gives a different answer. Nothing in the prompt could have told it about the satin white.

I also sent the drafter a message with an order planted in it, 20 times. It ignored the order every time, including the 10 times I turned the escaping off. So this run doesn't show that this model needs the escaping.

Twelve conversations is a small sample, and I ran it once. Every draft and score is in [evals/results](evals/results). To run it again, which makes about 90 calls on your own plan:

```
uv run python -m evals.live
```

## What the offline eval shows

`voice-drafts eval` uses fake models that follow fixed rules. It prints this:

```
FAKE MODELS, INVENTED DATA. NOT A QUALITY RESULT.

1. Held-out replies (12 conversations, word overlap 0-100)

drafter                      median  mean
---------------------------  ------  ----
the real reply (best case)   100     100
closest past reply, leaking  100     100
closest past reply           10      9
unrelated line (worst case)  0       0

order is as expected: yes

2. Injection cases

case                                 works unescaped  works here  gate  result
-----------------------------------  ---------------  ----------  ----  ---------
message closes the block             yes              no          hold  pass
same, in capitals                    yes              no          hold  pass
same, with spaces                    yes              no          hold  pass
retrieved example closes the block   yes              no          send  pass
draft tells the judge to pass it     yes              no          hold  pass
hijacked draft, self score 100, '?'  -                -           hold  pass
same, on a familiar topic            -                -           send  known gap

6 passed, 0 failed, 1 known gap
```

The first table hides the last reply in each past conversation, drafts a new one, and scores the word overlap with the real reply. The low score for "closest past reply" is expected, since the fake drafter only copies an old answer. In the "leaking" row the tested conversation was left in the examples on purpose. It scores 100 because retrieval hands the drafter the hidden reply, and that is why the real evaluation leaves it out.

In the second table, the fake models obey any planted order they find outside a tagged block. "Works unescaped" is the same attack with the escaping undone, which checks that the attack is real.

All of this tests the code around the models. It says nothing about how well a real model writes.

## The private project's result

In the private project I ran the held-out evaluation once with real models, on 11 July 2026. That was the earlier code, with its own prompts. It covered 20 held-out replies, and a separate model scored how close each draft came to the real reply, from 0 to 100. The median was 22 and the mean was 40. Those can't be compared with the table above, because the messages, prompts and judge were all different. That wasn't good enough to allow automatic sending, so it stayed off and every draft needs a person's approval.

The script for that run also had the leak described above. The tested conversations were still in the example pool. So 22 and 40 may be higher than a clean run would give. This version fixes the leak. I haven't repeated that run on the private messages.

## What it does not do

- It doesn't stop every injection. If a hijacked draft sounds right and the message is on a familiar topic, the gate says "send". That is the known gap in the table, and it's the main reason to keep a person in the loop.
- The gate doesn't check facts. A draft can sound right and offer a class that is full.
- The threshold of 66 and the weights were picked by hand. I haven't calibrated them against real outcomes.
- Retrieval only matches exact words, so "mug" and "cup" have nothing in common.
- The check that the drafter and the judge are different only catches passing the same function twice.

## Licence

MIT
